"""原典の正規化・再集計・重複検出・分割。"""

from __future__ import annotations

import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from jfd import source, split, units

CARD = {"conversations": 3064, "backchannel": 11478, "barge_in": 4746, "tool_call": 1379, "tool_error": 166,
        "quiet": 308, "small_talk": 163}


def write_json(path: Path, obj) -> None:
    """途中で落ちても壊れたファイルを残さない。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def quantiles(xs: list) -> dict:
    s = sorted(xs)
    if not s:
        return {}
    at = lambda q: s[round(q * (len(s) - 1))]  # noqa: E731
    return {"n": len(s), "sum": sum(s), "p50": at(0.5), "p90": at(0.9), "p99": at(0.99), "max": s[-1]}


def _folder(args: tuple[str, str, str]) -> dict:
    folder, out, revision = args
    convs = list(source.iter_folder(Path(folder), revision))
    write_jsonl(Path(out), convs)
    c: Counter = Counter()
    kinds: Counter = Counter()
    bounds: Counter = Counter()
    lens = {"user": [], "assistant": []}
    for v in convs:
        for t in v["turns"]:
            lens[t["speaker"]].append(len(t["text_en"]))
            c["cut_turns"] += t["was_cut"]
        for e in v["events"]:
            c[e["type"]] += 1
            c["tool_error"] += e["is_error"]
            kinds[f"{e['type']}/{e['kind']}"] += 1
            if e["type"] == "backchannel":
                bounds[units.boundary_kind(e["heard_text_en"])] += 1
        c["units"] += len(units.plan_units(v))
    return {"metas": [source.summary(v) for v in convs], "counts": c, "kinds": kinds, "bounds": bounds,
            "lens": lens, "texts": {v["conversation_id"]: " ".join(t["text_en"] for t in v["turns"]) for v in convs}}


def prepare(raw: Path, work: Path, revision: str, seed: int, workers: int) -> dict:
    folders = sorted((Path(raw) / "recordings").iterdir())
    jobs = [(str(f), str(Path(work) / "normalized" / f"{f.name}.jsonl"), revision) for f in folders]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_folder, jobs))
    else:
        parts = [_folder(j) for j in jobs]
    metas = [m for p in parts for m in p["metas"]]
    texts = {k: v for p in parts for k, v in p["texts"].items()}
    if len(texts) != len(metas):
        raise source.SourceError("会話 ID が重複しています")
    counts = sum((p["counts"] for p in parts), Counter())
    groups = split.duplicate_groups(texts)
    sizes = Counter(groups.values())
    s = split.make_split(metas, groups, seed)
    events = {k: counts[k] for k in ("backchannel", "barge_in", "tool_call", "tool_error", "quiet", "small_talk")}
    stats = {
        "source_revision": revision, "conversations": len(metas),
        "hours": round(sum(m["duration_sec"] for m in metas) / 3600, 2), "events": events,
        "difference_from_card": {k: v - CARD[k] for k, v in {"conversations": len(metas), **events}.items()},
        "kinds": dict(sorted(sum((p["kinds"] for p in parts), Counter()).items())),
        "backchannel_boundary": dict(sum((p["bounds"] for p in parts), Counter())),
        "cut_turns": counts["cut_turns"], "translation_units": counts["units"],
        "chars": {k: quantiles([x for p in parts for x in p["lens"][k]]) for k in ("user", "assistant")},
        "turns_per_conversation": quantiles([m["n_turns"] for m in metas]),
        "duration_sec": quantiles([m["duration_sec"] for m in metas]),
        "duplicate_groups": sum(n > 1 for n in sizes.values()),
        "conversations_in_duplicate_groups": sum(n for n in sizes.values() if n > 1),
        "split": dict(Counter(s["assignments"].values())),
        "split_composition": s["composition"], "split_shortage": s["shortage"],
    }
    write_json(Path(work) / "split.json", {**s, "groups": {k: v for k, v in groups.items() if sizes[v] > 1}})
    write_json(Path(work) / "stats.json", stats)
    return stats


def load(work: Path, ids: set[str] | None = None) -> list[dict]:
    return [c for p in sorted((Path(work) / "normalized").glob("*.jsonl")) for c in read_jsonl(p)
            if ids is None or c["conversation_id"] in ids]
