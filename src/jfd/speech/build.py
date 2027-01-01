"""対象の会話を選んで読み上げ計画を作り、できた音声を会話に組み立てる（CPU だけで動く）。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from jfd.prepare import quantiles, write_json, write_jsonl
from jfd.speech import mix, plan, reading, record, timeline
from jfd.speech.store import RATE, Work


def make_plan(release: Path, split: str, limit: int | None, work: Path) -> dict:
    w = Work(work)
    if (w.root / "plan.jsonl").exists():
        raise SystemExit("読み上げ計画がすでにあります。別の作業フォルダを使ってください")
    names = json.loads((w.root / "voices.json").read_text())["mapping"]
    files = sorted((Path(release) / "data").glob(f"{split}-*.parquet"))
    convs = [r for p in files for r in pq.read_table(p).to_pylist()][:limit]
    utts = [u for c in convs for u in plan.utterances(c, names)]
    write_jsonl(w.root / "convs.jsonl", convs)
    write_jsonl(w.root / "plan.jsonl", utts)
    return {"conversations": len(convs), "utterances": len(utts), "chars": sum(len(u["text"]) for u in utts)}


def _one(job: tuple[dict, list[dict], dict, dict], root: Path) -> dict:
    conv, utts, best, spans = job
    w = Work(root)
    audio = {u["utt_id"]: mix.fade(mix.level(w.load(best[u["utt_id"]]["attempt"], u["utt_id"]), RATE), RATE)
             for u in utts}
    dur = {k: len(a) / RATE for k, a in audio.items()}
    words = {k: v["words"] for k, v in spans.items()}
    placed = timeline.place(conv, utts, dur, timeline.anchors(conv, utts, words))
    r = record.row(conv, utts, placed, words, {k: reading.flags(b) for k, b in best.items() if not b["ok"]})
    cid = conv["conversation_id"]
    x = mix.render(placed["items"], audio.__getitem__, placed["duration"], RATE)
    w.save(w.root / "out" / f"{cid}.flac", x)
    write_json(w.root / "out" / f"{cid}.json", record.alignments(r))
    return {**r, "peak": float(np.abs(x).max()), "unaligned": sum(not v["ok"] for v in spans.values())}


def assemble(work: Path, workers: int) -> dict:
    w = Work(work)
    best, spans = w.chosen(), {r["utt_id"]: r for r in w.rows("spans.jsonl")}
    by: dict[str, list[dict]] = {}
    for u in w.rows("plan.jsonl"):
        by.setdefault(u["conversation_id"], []).append(u)
    jobs = [(c, us, {u["utt_id"]: best[u["utt_id"]] for u in us}, {u["utt_id"]: spans[u["utt_id"]] for u in us})
            for c in w.rows("convs.jsonl") for us in [by[c["conversation_id"]]]]
    shutil.rmtree(w.root / "out", ignore_errors=True)
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(partial(_one, root=w.root), jobs))
    write_jsonl(w.root / "rows.jsonl", rows)
    flags = Counter(f for r in rows for x in (r, *r["turns"], *r["events"]) for f in x["quality_flags"])
    rep = {"conversations": len(rows), "hours": round(sum(r["duration_sec"] for r in rows) / 3600, 2),
           "utterances": len(best), "attempts": dict(Counter(b["attempt"] for b in best.values())),
           "failed": sum(not b["ok"] for b in best.values()), "unaligned": sum(r["unaligned"] for r in rows),
           "error_rate": round(sum(b["err"] for b in best.values()) / max(1, sum(b["n"] for b in best.values())), 4),
           "flags": dict(flags), "duration_sec": quantiles([r["duration_sec"] for r in rows]),
           "max_peak": round(max(r["peak"] for r in rows), 3)}
    write_json(w.root / "report.json", rep)
    return rep


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("release", type=Path)
    a.add_argument("work", type=Path)
    a.add_argument("--split", default="validation")
    a.add_argument("--limit", type=int)
    b = sub.add_parser("assemble")
    b.add_argument("work", type=Path)
    b.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = p.parse_args()
    out = make_plan(args.release, args.split, args.limit, args.work) if args.cmd == "plan" \
        else assemble(args.work, args.workers)
    print(json.dumps(out, ensure_ascii=False, indent=1))
