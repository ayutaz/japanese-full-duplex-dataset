"""jfd コマンド。Claude Code や特定クラウドに依存せず、通常の Linux GPU でも動く。"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from jfd import evaluate, export, hub, pipeline, prepare, prompts, registry, release, units
from jfd.backends import MockBackend, VllmBackend
from jfd.store import Store

REPO = "josie-labs/JOSIE-Live-0-Duplex-422H"
REVISION = "39f5397514e284a3a6198fe41d0ebc5f520ad0da"


def show(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def cmd_download(a) -> int:
    show(hub.download_text(REPO, a.revision, a.raw))
    return 0


def cmd_prepare(a) -> int:
    show(prepare.prepare(a.raw, a.work, a.revision, a.seed, a.workers))
    return 0


def cmd_fetch(a) -> int:
    m = registry.load(a.model)
    print(registry.fetch(m, weights=not a.tokenizer_only))
    if not a.tokenizer_only:
        registry.fetch_drafter(m)
    return 0


@lru_cache(maxsize=1)
def _load_tokenizer(model: str, path: str):
    m = registry.load(model)
    tok = prompts.ChatTokenizer.load(Path(path), m.get("chat_kwargs"), m.get("reply_prefix", ""))
    return tok, registry.run_config(m)


def _tokens_one(job) -> dict:
    model, tok_path, path = job
    tok, cfg = _load_tokenizer(model, tok_path)
    lens, per_turn = [], []
    fits = lambda s: tok.count(s) <= cfg.max_context // 5  # noqa: E731
    splits = 0
    for c in prepare.read_jsonl(Path(path)):
        us = units.plan_units(c, fits)
        splits += sum(u.boundary == "split" for u in us)
        for u in us:
            lens.append(tok.count(u.src))
            per_turn.append(tok.overhead(cfg.adapter, prompts.guidelines(u)) + lens[-1])
    return {"src": lens, "prompt": per_turn, "splits": splits}


def cmd_tokens(a) -> int:
    from concurrent.futures import ProcessPoolExecutor

    out = {}
    paths = sorted((Path(a.work) / "normalized").glob("*.jsonl"))
    with ProcessPoolExecutor(a.workers) as ex:
        for m in a.models:
            tok_path = str(registry.fetch(registry.load(m), weights=False))
            parts = list(ex.map(_tokens_one, [(m, tok_path, str(p)) for p in paths]))
            out[m] = {"source_tokens": prepare.quantiles([x for p in parts for x in p["src"]]),
                      "prompt_tokens_without_history": prepare.quantiles([x for p in parts for x in p["prompt"]]),
                      "extra_splits_for_length": sum(p["splits"] for p in parts)}
    prepare.write_json(Path(a.work) / "tokens.json", out)
    show(out)
    return 0


# 速度とメモリだけに関わる設定。ここにないものは訳文が変わりうるとみなし、保存済みの訳を再利用しない。
NEUTRAL = {"max_num_seqs", "gpu_memory_utilization", "max_num_batched_tokens", "limit_mm_per_prompt",
           "language_model_only", "compilation_config"}


def engine_config(m: dict, max_context: int | None, max_history: int | None, override: str | None):
    """モデル設定に実行時の指定を重ねる。同時に進める会話は、GPU の枠が空かない程度に少しだけ多くする。"""
    engine = {**m.get("engine", {}), **json.loads(override or "{}")}
    seqs = engine.get("max_num_seqs", 256)
    active = engine.pop("max_active", m.get("max_active") or seqs + max(8, seqs // 16))
    cfg = registry.run_config(m, max_context, max_history)
    extra = {k: v for k, v in engine.items() if k not in NEUTRAL}
    precision = json.dumps(extra, sort_keys=True) if extra else "bf16"
    return cfg.replace(max_active=active, precision=precision), engine


def _backend(name: str, max_context: int | None, max_history: int | None, override: str | None = None):
    if name == "mock":
        cfg = pipeline.RunConfig("mock", "0", "lumen", max_context or 4096)
        return MockBackend(), cfg if max_history is None else cfg.replace(max_history=max_history)
    m = registry.load(name)
    cfg, engine = engine_config(m, max_context, max_history, override)
    path = registry.fetch(m, weights=True)
    registry.fetch_drafter(m)
    tok = prompts.ChatTokenizer.load(path, m.get("chat_kwargs"), m.get("reply_prefix", ""))
    return VllmBackend(str(path), tok, cfg.max_context, engine), cfg


class Budget:
    """時間・金額の上限と SIGTERM を、バッチの区切りで確認する。"""

    def __init__(self, max_hours: float | None, usd_per_hour: float | None, max_usd: float | None):
        limits = [max_hours] if max_hours else []
        if max_usd and usd_per_hour:
            limits.append(max_usd / usd_per_hour)
        self.deadline = time.monotonic() + min(limits) * 3600 if limits else None
        self.signalled = False
        signal.signal(signal.SIGTERM, self._on_signal)

    def _on_signal(self, *_):
        self.signalled = True

    def stop(self) -> bool:
        return self.signalled or (self.deadline is not None and time.monotonic() >= self.deadline)


def cmd_translate(a) -> int:
    if a.model != "mock":
        if registry.load(a.model).get("judge_only"):
            raise SystemExit(f"{a.model} は評価専用です")
        if not a.max_hours and not (a.max_usd and a.usd_per_hour):
            raise SystemExit("実モデルの実行には --max-hours か、--max-usd と --usd-per-hour の指定が必要です")
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    lock = open(run / ".lock", "w")  # noqa: SIM115  プロセス終了まで保持する
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{run} は別のプロセスが実行中です") from None
    ids = None
    if a.split != "all":
        s = json.loads((Path(a.work) / "split.json").read_text())["assignments"]
        ids = {k for k, v in s.items() if v == a.split}
    convs = sorted(prepare.load(a.work, ids), key=lambda c: c["conversation_id"])
    convs = pipeline.schedule(convs[: a.limit] if a.limit else convs)
    budget = Budget(a.max_hours, a.usd_per_hour, a.max_usd)
    t0 = time.monotonic()
    backend, cfg = _backend(a.model, a.max_context, a.max_history, a.engine)
    load_sec = time.monotonic() - t0

    def progress(d: dict) -> None:
        prepare.write_json(run / "progress.json", {**d, "elapsed_sec": time.monotonic() - t0, "time": time.time()})

    fixes = json.loads(Path(a.fixes).read_text()) if a.fixes else {}
    if fixes:
        cfg = cfg.replace(fixes_hash=prompts.FIXES_HASH)
    with Store(run / "state.sqlite") as st:
        r = pipeline.translate(convs, backend, st, cfg, retry_failed=a.retry_failed, fixes=fixes,
                               carry_from=a.carry_from, should_stop=budget.stop, progress=progress)
    prepare.write_jsonl(run / "results.jsonl", (r.done[k] for k in sorted(r.done)))
    prepare.write_json(run / "quarantine.json", r.quarantined)
    flags = Counter(f for c in r.done.values() for x in (*c["turns"], *c["events"]) for f in x["quality_flags"])
    out = {"model": a.model, "config": cfg.identity(), "config_hash": cfg.config_hash, "split": a.split,
           "conversations": len(convs), "done": len(r.done), "quarantined": len(r.quarantined),
           "pending": len(r.pending), "remaining_flags": dict(flags), "load_sec": load_sec,
           "total_sec": time.monotonic() - t0, "stats": r.stats,
           "engine": a.engine, "engine_metrics": backend.metrics() if hasattr(backend, "metrics") else {}}
    prepare.write_json(run / "summary.json", out)
    show(out)
    return 3 if r.pending else 0


def cmd_export(a) -> int:
    split = json.loads((Path(a.work) / "split.json").read_text())["assignments"]
    q = json.loads((Path(a.run) / "quarantine.json").read_text())
    export.write_release(export.read_results(a.run), split, q, a.out)
    if a.jsonl:
        export.to_jsonl(Path(a.out) / "data", a.jsonl)
    return 0


def cmd_verify(a) -> int:
    texts = {c["conversation_id"]: [t["text_en"] for t in c["turns"]] for c in prepare.load(a.work)}
    r = export.verify_release(a.release, set(texts), texts)
    show({**r, "errors": r["errors"][:50], "n_errors": len(r["errors"])})
    return 1 if r["errors"] else 0


def cmd_release(a) -> int:
    """検証・権利・秘密情報を確認し、公開対象を一覧する。--confirm が無ければ何も送信しない。"""
    import pyarrow.parquet as pq

    rel = Path(a.release)
    texts = {c["conversation_id"]: [t["text_en"] for t in c["turns"]] for c in prepare.load(a.work)}
    v = export.verify_release(rel, set(texts), texts)
    if v["errors"]:
        raise release.NotApproved(f"検証エラーが {len(v['errors'])} 件あります: {v['errors'][:3]}")
    rows = [r for p in sorted((rel / "data").glob("*.parquet")) for r in pq.read_table(p).to_pylist()]
    used = Counter((r["translation"]["model_id"], r["translation"]["model_revision"]) for r in rows)
    release.check_rights(m for m, _ in used)
    lic = {m["repo"]: m["license"] for n in registry.names() if not (m := registry.read(n)).get("hold")}
    info = {"published": v["published"], "quarantined": v["quarantined"], "code_version": release.__version__,
            "models": [{"id": m, "revision": r, "license": lic.get(m, "?"), "conversations": n}
                       for (m, r), n in sorted(used.items())]}
    stats = json.loads((Path(a.work) / "stats.json").read_text())
    (rel / "README.md").write_text(release.card(stats, info, "en"), encoding="utf-8")
    (rel / "README_ja.md").write_text(release.card(stats, info, "ja"), encoding="utf-8")
    secrets = release.scan_secrets(p for p in rel.rglob("*") if p.is_file() and p.suffix != ".parquet")
    for r in rows:
        secrets += release.scan_text(json.dumps(r, ensure_ascii=False), r["conversation_id"])
    if secrets:
        raise release.NotApproved(f"秘密情報の疑い: {secrets[:5]}")
    out = {"repo": a.repo, "uploaded": False, "secrets": secrets, "verify": v, "files": release.plan(rel)}
    if a.confirm:
        from huggingface_hub import HfApi

        out["revision"] = (release.update(rel, a.repo, a.confirm, HfApi(), a.update_from, a.old_tag, a.tag)
                           if a.update_from else release.upload(rel, a.repo, a.confirm, HfApi()))
        out["uploaded"] = True
    show(out)
    return 0


def cmd_judge(a) -> int:
    """先頭の実行結果を基準に、残りをそれぞれ匿名で比べる。評価器の読み込みは 1 回だけ。"""
    runs = {r["config"]["model_id"] + "@" + r["config_hash"][:8]: export.read_results(p)
            for p in a.runs for r in [json.loads((Path(p) / "summary.json").read_text())]}
    if len(runs) != len(a.runs) or len(runs) < 2:
        raise SystemExit("設定の異なる 2 つ以上の実行結果を指定してください")
    base, *others = runs
    ids = sorted(set.intersection(*(set(v) for v in runs.values())))
    backend, cfg = _backend(a.judge, a.max_context, 0)
    budget = 512 if a.judge == "mock" or a.judge not in registry.names() else registry.read(a.judge).get(
        "judge_max_tokens", 512)
    pairs, ps, skipped = [], [], Counter()
    for other in others:
        for cid in ids:
            src = evaluate.render(runs[base][cid], "en")
            two = [(p, backend.tokenizer.render(evaluate.judge_text(p, src))) for p in
                   evaluate.blind_pairs(cid, {k: evaluate.render(runs[k][cid], "ja") for k in (base, other)})]
            tid = [backend.tokenizer.encode(t) for _, t in two]
            if max(map(len, tid)) + budget > cfg.max_context:
                skipped[other] += 1
                continue
            for (p, t), i in zip(two, tid, strict=True):
                pairs.append((other, p))
                ps.append(prompts.Prompt(None, t, i, budget, 0, "", []))
    gens = backend.generate(ps, {"temperature": 0.0})
    rows = [{"candidate": o, "conversation_id": p["conversation_id"], "key": p["key"],
             "finish_reason": g.finish_reason, "scores": evaluate.parse_judgement(g.text)}
            for (o, p), g in zip(pairs, gens, strict=True)]
    out = {"judge": cfg.model_id, "judge_revision": cfg.model_revision, "human_evaluation": False,
           "conversations": len(ids), "comparisons": []}
    for other in others:
        mine = [r for r in rows if r["candidate"] == other]
        scores = evaluate.collect(mine)
        pick = lambda m, k, s=scores: {c: v[k] for c, v in s.get(m, {}).items() if v[k] is not None}  # noqa: E731
        items = [*evaluate.WEIGHTS, "total"]
        out["comparisons"].append({
            "baseline": base, "candidate": other, "skipped_too_long": skipped[other],
            "judge_is_candidate": any(k.startswith(cfg.model_id + "@") for k in (base, other)),
            "invalid_judgements": sum(r["scores"] is None for r in mine),
            "mean_total": {m: (lambda v: sum(v) / len(v) if v else None)(list(pick(m, "total").values()))
                           for m in (base, other)},
            "candidate_minus_baseline": {k: evaluate.paired_bootstrap(pick(other, k), pick(base, k), seed=0)
                                         for k in items}})
    prepare.write_jsonl(Path(a.out) / "judgements.jsonl", rows)
    prepare.write_json(Path(a.out) / "comparison.json", out)
    show(out)
    return 0


def cmd_estimate(a) -> int:
    s = json.loads((Path(a.run) / "summary.json").read_text())
    n = json.loads((Path(a.work) / "stats.json").read_text())["translation_units"]
    show(evaluate.estimate(s["stats"], n, a.usd_per_hour, s["load_sec"]))
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jfd", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    cpu = min(8, os.cpu_count() or 1)

    def add(name, fn, help_):
        c = sub.add_parser(name, help=help_)
        c.set_defaults(fn=fn)
        return c

    c = add("download", cmd_download, "原典のテキストだけを検証付きで取得")
    c.add_argument("--raw", default=f"data/raw/{REVISION}")
    c.add_argument("--revision", default=REVISION)
    c = add("prepare", cmd_prepare, "正規化・再集計・分割")
    c.add_argument("--raw", default=f"data/raw/{REVISION}")
    c.add_argument("--work", default="data/work")
    c.add_argument("--revision", default=REVISION)
    c.add_argument("--seed", type=int, default=20261231)
    c.add_argument("--workers", type=int, default=cpu)
    c = add("fetch", cmd_fetch, "固定 revision のモデルを取得")
    c.add_argument("--model", required=True)
    c.add_argument("--tokenizer-only", action="store_true")
    c = add("tokens", cmd_tokens, "実 tokenizer で入力長を集計")
    c.add_argument("--work", default="data/work")
    c.add_argument("--models", nargs="+", default=["qwen-mt-lumen", "gemma-4-31b-it", "qingqiu-mt-9b"])
    c.add_argument("--workers", type=int, default=cpu)
    c = add("translate", cmd_translate, "翻訳（中断・再開可能）")
    c.add_argument("--work", default="data/work")
    c.add_argument("--run", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--split", choices=["all", "train", "validation", "test"], default="all")
    c.add_argument("--limit", type=int)
    c.add_argument("--retry-failed", action="store_true")
    c.add_argument("--fixes", help="訳し直す単位の JSON（{unit_id: 誤りの種類}、種類は data/fixes.toml）")
    c.add_argument("--carry-from", default="", help="訳を引き継ぐ前の設定の config_hash（summary.json にある）")
    c.add_argument("--max-context", type=int)
    c.add_argument("--max-history", type=int)
    c.add_argument("--engine", help='vLLM の設定を上書きする JSON（例: {"max_num_seqs": 512}）')
    c.add_argument("--max-hours", type=float)
    c.add_argument("--usd-per-hour", type=float)
    c.add_argument("--max-usd", type=float)
    c = add("judge", cmd_judge, "実行結果を匿名比較")
    c.add_argument("--runs", nargs="+", required=True, help="先頭が基準")
    c.add_argument("--judge", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-context", type=int, default=32768)
    c = add("estimate", cmd_estimate, "試走から全件の時間と費用を見積もる")
    c.add_argument("--work", default="data/work")
    c.add_argument("--run", required=True)
    c.add_argument("--usd-per-hour", type=float, required=True)
    c = add("export", cmd_export, "公開用 Parquet を書き出す")
    c.add_argument("--work", default="data/work")
    c.add_argument("--run", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--jsonl")
    c = add("verify", cmd_verify, "公開用データを再読込して検証")
    c.add_argument("--work", default="data/work")
    c.add_argument("--release", required=True)
    c = add("release", cmd_release, "公開前検査（既定は dry-run）")
    c.add_argument("--work", default="data/work")
    c.add_argument("--release", required=True)
    c.add_argument("--repo", default=release.REPO)
    c.add_argument("--confirm", default="", help="公開先と同じ名前を書いたときだけ送信し、手動承認つきで公開する")
    c.add_argument("--update-from", default="", help="公開中の版を更新するとき: 今の revision（違えば止まる）")
    c.add_argument("--old-tag", default="", help="今の版に付けるタグ")
    c.add_argument("--tag", default="", help="新しい版に付けるタグ")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
