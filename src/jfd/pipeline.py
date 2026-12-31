"""会話内は順番に、会話間は最大限並列に翻訳する。"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import time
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

    def replace(self, **kw) -> RunConfig:
        return dataclasses.replace(self, **kw)

    def identity(self) -> dict:
        """訳文に影響する設定だけ。並列度は含めない。"""
        return {"model_id": self.model_id, "model_revision": self.model_revision, "adapter": self.adapter,
                "max_context": self.max_context, "params": self.params, "retry_params": self.retry_params,
                "max_history": self.max_history, "max_attempts": self.max_attempts,
                "prompt_hash": prompts.PROMPT_HASH, "checks_version": checks.VERSION}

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


def _generate(backend, ps: list, params: dict, limit: list[int]) -> list[Generation]:
    """OOM のたびに上限を半分にし、以後のバッチにも適用する。"""
    out: list[Generation] = []
    while len(out) < len(ps):
        chunk = ps[len(out):len(out) + limit[0]]
        try:
            out += backend.generate(chunk, params)
        except BackendOOM:
            if len(chunk) == 1:
                raise
            limit[0] = len(chunk) // 2
    return out


def translate(convs: list[dict], backend, store: Store, cfg: RunConfig, *, retry_failed: bool = False,
              should_stop: Callable[[], bool] = lambda: False,
              progress: Callable[[dict], None] = lambda d: None) -> Result:
    tok, res = backend.tokenizer, Result()
    limit = [10**9]
    stats = {"generated_tokens": 0, "prompt_tokens": 0, "units": 0, "cached": 0, "first_pass_flagged": 0,
             "retried_units": 0, "failed_units": 0, "generate_sec": 0.0}
    src_limit = cfg.max_context // 5

    def fits(s: str) -> bool:
        return tok.count(s) <= src_limit

    queue = list(convs)
    active: list[_Job] = []
    while queue or active:
        if should_stop():
            break
        while queue and len(active) < cfg.max_active:
            c = queue.pop(0)
            active.append(_Job(c, units.plan_units(c, fits)))
        batch, still = [], []
        for job in active:
            todo = _advance(job, tok, store, cfg, retry_failed, stats)
            if todo == "failed":
                u = job.units[job.i]
                info = store_info(store, job, tok, cfg)
                res.quarantined[u.conversation_id] = {"unit_id": u.unit_id, "flags": info["flags"]}
            elif todo is None:
                res.done[job.conv["conversation_id"]] = assemble(job.conv, job.units, job.out, cfg)
            else:
                still.append(job)
                batch.append((job, *todo))
        active = still
        if not batch:
            continue
        for job, ok, text, info, key in _run_batch(batch, backend, cfg, limit, stats):
            job.pending_row = (key, job.conv["conversation_id"], job.units[job.i].unit_id,
                               "done" if ok else "failed", text, info)
        store.put_many([job.pending_row for job, *_ in batch])
        next_active = []
        for job, *_ in batch:
            _, cid, uid, status, text, info = job.pending_row
            if status == "done":
                job.apply(text, info)
                next_active.append(job)
            else:
                stats["failed_units"] += 1
                res.quarantined[cid] = {"unit_id": uid, "flags": info["flags"]}
        active = next_active
        progress({"done": len(res.done), "quarantined": len(res.quarantined), "active": len(active),
                  "queued": len(queue), "total": len(convs), **stats})
    res.pending = [j.conv["conversation_id"] for j in active] + [c["conversation_id"] for c in queue]
    res.stats = {**stats, "batch_limit": limit[0] if limit[0] < 10**9 else None}
    return res


def _prompt_and_key(job: _Job, tok, cfg: RunConfig):
    u = job.units[job.i]
    p = prompts.build(u, job.history, tok, adapter=cfg.adapter, max_context=cfg.max_context,
                      max_history=cfg.max_history)
    h = hashlib.sha256()
    for part in (job.conv["source_revision"], u.unit_id, cfg.config_hash, p.text):
        h.update(part.encode() + b"\0")
    return p, h.hexdigest()


def store_info(store: Store, job: _Job, tok, cfg: RunConfig) -> dict:
    return store.get(_prompt_and_key(job, tok, cfg)[1])[2]


def _advance(job: _Job, tok, store: Store, cfg: RunConfig, retry_failed: bool, stats: dict):
    """保存済みの単位を進め、次に生成が必要な (prompt, key) を返す。"""
    while job.i < len(job.units):
        p, key = _prompt_and_key(job, tok, cfg)
        hit = store.get(key)
        if hit is None or (hit[0] == "failed" and retry_failed):
            return p, key
        if hit[0] == "failed":
            return "failed"
        stats["cached"] += 1
        job.apply(hit[1], hit[2])
    return None


def _run_batch(batch, backend, cfg: RunConfig, limit, stats):
    best: dict[int, tuple] = {}
    first: dict[int, list[str]] = {}
    attempts = dict.fromkeys(range(len(batch)), 0)
    todo = list(range(len(batch)))
    previous = None
    for attempt in range(cfg.max_attempts):
        params = dict(cfg.params)
        if attempt:
            params |= cfg.retry_params
            if params.get("temperature"):
                params["seed"] = attempt
        if not todo or params == previous:
            break  # 同じ設定で再試行しても同じ出力になるだけ
        previous = params
        if attempt == 1:
            stats["retried_units"] += len(todo)
        t0 = time.monotonic()
        gens = _generate(backend, [batch[i][1] for i in todo], params, limit)
        stats["generate_sec"] += time.monotonic() - t0
        again = []
        for i, g in zip(todo, gens, strict=True):
            p = batch[i][1]
            text = checks.clean(p.masked_src, g.text)
            r = checks.check(p.masked_src, text, kind=p.unit.kind, finish_reason=g.finish_reason)
            attempts[i] += 1
            stats["generated_tokens"] += g.n_tokens
            stats["prompt_tokens"] += p.n_tokens
            first.setdefault(i, r.flags)
            if i not in best or r.score < best[i][0].score:
                best[i] = (r, text)
            if best[i][0].retry:
                again.append(i)
        if attempt == 0:
            stats["units"] += len(todo)
            stats["first_pass_flagged"] += len(again)
        todo = again
    for i, (job, p, key) in enumerate(batch):
        r, text = best[i]
        yield job, not r.hard, prompts.restore(text, p.saved), {
            "flags": r.flags, "first_pass_flags": first[i], "attempts": attempts[i], "n_history": p.n_history,
            "prompt_tokens": p.n_tokens}, key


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
