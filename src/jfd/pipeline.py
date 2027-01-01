"""会話内は順番に、会話間は最大限並列に翻訳する。"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from jfd import checks, prompts, units
from jfd.backends import BackendOOM, Generation
from jfd.store import Store

CONFIDENCE = {"end": "high", "sentence": "high", "split": "high", "clause": "medium", "phrase": "low"}


@dataclass(frozen=True)
class RunConfig:
    model_id: str
    model_revision: str
    adapter: str
    max_context: int
    params: dict = field(default_factory=dict)
    retry_params: dict = field(default_factory=dict)
    max_history: int = 8
    max_attempts: int = 3
    max_active: int = 4096
    precision: str = "bf16"
    reply_prefix: str = ""
    fixes_hash: str = ""

    def replace(self, **kw) -> RunConfig:
        return dataclasses.replace(self, **kw)

    def identity(self) -> dict:
        """訳文に影響する設定だけ。並列度は含めない。"""
        return {"model_id": self.model_id, "model_revision": self.model_revision, "adapter": self.adapter,
                "max_context": self.max_context, "params": self.params, "retry_params": self.retry_params,
                "max_history": self.max_history, "max_attempts": self.max_attempts, "precision": self.precision,
                "prompt_hash": prompts.PROMPT_HASH, "checks_version": checks.VERSION,
                **{k: v for k in ("reply_prefix", "fixes_hash") if (v := getattr(self, k))}}

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.identity(), sort_keys=True).encode()).hexdigest()


@dataclass
class Result:
    done: dict[str, dict] = field(default_factory=dict)
    quarantined: dict[str, dict] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class _Job:
    def __init__(self, conv: dict, us: list[units.Unit]):
        self.conv, self.units, self.i = conv, us, 0
        self.history: list[tuple[str, str, str]] = []
        self.out: dict[str, tuple[str, dict]] = {}

    def apply(self, text: str, info: dict) -> None:
        u = self.units[self.i]
        self.out[u.unit_id] = (text, info)
        if u.kind == "turn":
            self.history.append((u.speaker, u.src, text))
        self.i += 1


class _Batches:
    """generate だけを持つバックエンドを、逐次投入の形で使う。OOM のたびに上限を半分にする。"""

    def __init__(self, backend):
        self.backend, self.waiting, self.limit = backend, {}, None

    def submit(self, key: str, prompt, params: dict) -> None:
        self.waiting[key] = (prompt, params)

    def poll(self) -> list[tuple[str, Generation]]:
        params = next(iter(self.waiting.values()))[1]
        keys = [k for k, w in self.waiting.items() if w[1] == params][: self.limit]
        try:
            gens = self.backend.generate([self.waiting[k][0] for k in keys], params)
        except BackendOOM:
            if len(keys) == 1:
                raise
            self.limit = len(keys) // 2
            return []
        for k in keys:
            del self.waiting[k]
        return list(zip(keys, gens, strict=True))


def schedule(convs: list[dict]) -> list[dict]:
    """長い会話から始める。最後に長い会話だけが残り、GPU が空くのを防ぐ。"""
    return sorted(convs, key=lambda c: (-sum(len(t["text_en"]) for t in c["turns"]), c["conversation_id"]))


def translate(convs: list[dict], backend, store: Store, cfg: RunConfig, *, retry_failed: bool = False,
              fixes: dict[str, str] | None = None, carry_from: str = "",
              should_stop: Callable[[], bool] = lambda: False,
              progress: Callable[[dict], None] = lambda d: None, flush_sec: float = 1.0) -> Result:
    """終わった単位から順に、その会話の次の単位を投入する。他の会話の終了は待たない。

    fixes: 注意書きを足して訳し直す単位（unit_id → 誤りの種類）。
    carry_from: 前の設定の config_hash。入力文が同じ単位は、その訳を検査し直して引き継ぐ。
    """
    tok, res = backend.tokenizer, Result()
    engine = backend if hasattr(backend, "submit") else _Batches(backend)
    stats = {"generated_tokens": 0, "prompt_tokens": 0, "units": 0, "cached": 0, "first_pass_flagged": 0,
             "retried_units": 0, "failed_units": 0, "carried": 0, "fixed": 0, "generate_sec": 0.0}
    fixes = dict(fixes or {})
    for f in fixes.values():
        prompts.FIXES[f.partition(":")[0]]  # 種類の書き間違いは、生成を始める前に止める
    src_limit = cfg.max_context // 5

    def fits(s: str) -> bool:
        return tok.count(s) <= src_limit

    def plan(c: dict) -> _Job:
        us = units.plan_units(c, fits)
        return _Job(c, [dataclasses.replace(u, fix=fixes[u.unit_id]) if u.unit_id in fixes else u for u in us])

    if fixes and (unknown := fixes.keys() - {u.unit_id for c in convs for u in units.plan_units(c, fits)}):
        raise ValueError(f"対象の会話にない単位が {len(unknown)} 件あります: {sorted(unknown)[:3]}")

    queue = deque(convs)
    active: dict[str, _Job] = {}
    rows: list[tuple] = []
    t0 = last = time.monotonic()

    def advance(job: _Job) -> None:
        """次に生成が必要な単位を投入する。会話が終わっていれば結果に移す。"""
        cid = job.conv["conversation_id"]
        todo = _advance(job, tok, store, cfg, retry_failed, stats, carry_from, rows)
        if todo == "failed":
            u = job.units[job.i]
            res.quarantined[cid] = {"unit_id": u.unit_id, "flags": store_info(store, job, tok, cfg)["flags"]}
        elif todo is None:
            res.done[cid] = assemble(job.conv, job.units, job.out, cfg)
        else:
            job.task = _Task(*todo)
            engine.submit(cid, job.task.prompt, _params(cfg, int(job.units[job.i].fix.partition(":")[2] or 0)))
            active[cid] = job
            return
        active.pop(cid, None)

    def finish(job: _Job, g: Generation) -> None:
        cid, t = job.conv["conversation_id"], job.task
        stats["generated_tokens"] += g.n_tokens
        stats["prompt_tokens"] += t.prompt.n_tokens
        t.add(g)
        n, retry = t.attempts, t.best.retry
        stats["units"] += n == 1
        stats["fixed"] += n == 1 and bool(t.prompt.unit.fix)
        stats["first_pass_flagged"] += n == 1 and retry
        if retry and n < cfg.max_attempts and (again := _next(t, tok, cfg)):
            stats["retried_units"] += n == 1
            t.prompt, params = again
            engine.submit(cid, t.prompt, params)
            return
        text, info, uid = prompts.restore(t.text, t.best_prompt.saved), t.info(), job.units[job.i].unit_id
        rows.append((t.key, cid, uid, "failed" if t.best.hard else "done", text, info))
        if t.best.hard:
            stats["failed_units"] += 1
            res.quarantined[cid] = {"unit_id": uid, "flags": info["flags"]}
            del active[cid]
        else:
            job.apply(text, info)
            advance(job)

    def flush() -> None:
        store.put_many(rows)
        rows.clear()
        stats["generate_sec"] = time.monotonic() - t0
        progress({"done": len(res.done), "quarantined": len(res.quarantined), "active": len(active),
                  "queued": len(queue), "total": len(convs), **stats})

    try:
        while not should_stop():
            while queue and len(active) < cfg.max_active:
                c = queue.popleft()
                advance(plan(c))
            if not active:
                break
            for cid, g in engine.poll():
                finish(active[cid], g)
            if time.monotonic() - last >= flush_sec:
                flush()
                last = time.monotonic()
    finally:
        flush()
    res.pending = [*active, *(c["conversation_id"] for c in queue)]
    res.stats = {**stats, "batch_limit": getattr(engine, "limit", None)}
    return res


def _params(cfg: RunConfig, attempt: int) -> dict:
    if not attempt:
        return dict(cfg.params)
    p = cfg.params | cfg.retry_params
    return p | {"seed": attempt} if p.get("temperature") else p


def _next(t: _Task, tok, cfg: RunConfig):
    """次の再生成の (入力, 設定)。文脈の対訳をまねて書き続けることがあるので、まず文脈なしで訳し直す。"""
    n, p = t.attempts, t.prompt
    if p.n_history:
        return prompts.build(p.unit, [], tok, adapter=cfg.adapter, max_context=cfg.max_context,
                             max_history=cfg.max_history), _params(cfg, 0)
    # 同じ設定で再試行しても同じ出力になるだけなので、設定が変わるときだけ再生成する。
    last = _params(cfg, 0 if t.dropped_history and n == 2 else n - 1)
    return (p, _params(cfg, n)) if _params(cfg, n) != last else None


class _Task:
    """1 つの翻訳単位の生成と再生成。最も良い訳を残す。"""

    def __init__(self, prompt, key: str):
        self.prompt, self.key, self.attempts = prompt, key, 0
        self.best = self.first = self.best_prompt = None
        self.dropped_history = prompt.n_history > 0
        self.text = ""

    def add(self, g: Generation) -> None:
        p = self.prompt
        text = checks.clean(p.masked_src, g.text)
        r = checks.check(p.masked_src, text, kind=p.unit.kind, finish_reason=g.finish_reason,
                         was_cut=p.unit.was_cut)
        self.attempts += 1
        self.first = self.first or r
        if self.best is None or r.score < self.best.score:
            self.best, self.text, self.best_prompt = r, text, p

    def info(self) -> dict:
        return {"flags": self.best.flags, "first_pass_flags": self.first.flags, "attempts": self.attempts,
                "n_history": self.best_prompt.n_history, "prompt_tokens": self.best_prompt.n_tokens}


def _prompt_and_key(job: _Job, tok, cfg: RunConfig):
    u = job.units[job.i]
    p = prompts.build(u, job.history, tok, adapter=cfg.adapter, max_context=cfg.max_context,
                      max_history=cfg.max_history)
    return p, _key(job, u, cfg.config_hash, p)


def _key(job: _Job, u: units.Unit, config_hash: str, p) -> str:
    h = hashlib.sha256()
    for part in (job.conv["source_revision"], u.unit_id, config_hash, p.text, *([u.fix] if u.fix else [])):
        h.update(part.encode() + b"\0")
    return h.hexdigest()


def store_info(store: Store, job: _Job, tok, cfg: RunConfig) -> dict:
    return store.get(_prompt_and_key(job, tok, cfg)[1])[2]


def _advance(job: _Job, tok, store: Store, cfg: RunConfig, retry_failed: bool, stats: dict,
             carry_from: str, rows: list[tuple]):
    """保存済みの単位を進め、次に生成が必要な (prompt, key) を返す。"""
    while job.i < len(job.units):
        p, key = _prompt_and_key(job, tok, cfg)
        hit, u = store.get(key), job.units[job.i]
        if hit is None and carry_from and not u.fix:
            old = store.get(_key(job, u, carry_from, p))
            if old and old[0] == "done":
                flags = checks.check(u.src, old[1], kind=u.kind, was_cut=u.was_cut).flags
                hit = (old[0], old[1], old[2] | {"flags": flags})
                rows.append((key, job.conv["conversation_id"], u.unit_id, *hit))
                stats["carried"] += 1
        if hit is None or (hit[0] == "failed" and retry_failed):
            return p, key
        if hit[0] == "failed":
            return "failed"
        stats["cached"] += 1
        job.apply(hit[1], hit[2])
    return None


def assemble(conv: dict, us: list[units.Unit], out: dict[str, tuple[str, dict]], cfg: RunConfig) -> dict:
    """訳文を元の ID と参照に戻す。構造はモデルに書かせない。"""
    c = copy.deepcopy(conv)
    turns = {t["turn_id"]: t for t in c["turns"]}
    events = {e["event_id"]: e for e in c["events"]}
    for t in c["turns"]:
        t |= {"text_ja": "", "quality_flags": [], "provenance": None}
    for e in c["events"]:
        e |= {"text_ja": None, "tool_task_ja": None, "anchor_end_char_ja": None, "anchor_prefix_ja": None,
              "anchor_confidence": None, "quality_flags": [], "provenance": None}
    boundary: dict[str, str] = {}
    for u in us:
        text, info = out[u.unit_id]
        prov = {k: info[k] for k in ("attempts", "first_pass_flags", "n_history", "prompt_tokens")}
        if u.kind == "turn":
            t = turns[u.anchor_turn_id]
            sep = " " if t["text_ja"] and t["text_ja"][-1].isascii() and text[:1].isascii() else ""
            t["text_ja"] += sep + text
            t["quality_flags"] = sorted({*t["quality_flags"], *info["flags"]})
            old = t["provenance"]
            t["provenance"] = prov if old is None else {
                "attempts": max(old["attempts"], prov["attempts"]),
                "first_pass_flags": sorted({*old["first_pass_flags"], *prov["first_pass_flags"]}),
                "n_history": max(old["n_history"], prov["n_history"]),
                "prompt_tokens": old["prompt_tokens"] + prov["prompt_tokens"]}
            boundary[u.anchor_turn_id] = u.boundary
        elif u.kind == "backchannel":
            e, prefix = events[u.event_id], turns[u.anchor_turn_id]["text_ja"]
            conf = CONFIDENCE[boundary[u.anchor_turn_id]]
            flags = set(info["flags"]) | ({"anchor_needs_review"} if conf == "low" else set())
            e |= {"text_ja": text, "anchor_end_char_ja": len(prefix), "anchor_prefix_ja": prefix,
                  "anchor_confidence": conf, "quality_flags": sorted(flags), "provenance": prov}
        else:
            e = events[u.event_id]
            e |= {"tool_task_ja": text, "quality_flags": sorted(info["flags"]), "provenance": prov}
    c["translation"] = {**cfg.identity(), "config_hash": cfg.config_hash}
    return c
