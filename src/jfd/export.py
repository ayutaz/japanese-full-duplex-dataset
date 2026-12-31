"""公開用 Parquet / JSONL の書き出しと再読込検証。スキーマにない項目は公開物に出ない。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from jfd.prepare import read_jsonl, write_json, write_jsonl

S, F, N, B = pa.string(), pa.float64(), pa.int32(), pa.bool_()
WORDS = pa.list_(pa.struct([("text", S), ("start_sec", F), ("end_sec", F)]))
PROV = pa.struct([("attempts", N), ("first_pass_flags", pa.list_(S))])
TURN = pa.struct([
    ("turn_id", S), ("index", N), ("speaker", S), ("text_en", S), ("text_ja", S), ("planned_text_en", S),
    ("was_cut", B), ("cut_mid_word", B), ("source_start_sec", F), ("source_end_sec", F), ("words", WORDS),
    ("quality_flags", pa.list_(S)), ("provenance", PROV)])
EVENT = pa.struct([
    ("event_id", S), ("type", S), ("kind", S), ("text_en", S), ("text_ja", S), ("anchor_turn_id", S),
    ("related_turn_ids", pa.list_(S)), ("heard_text_en", S), ("anchor_end_char_en", N), ("anchor_end_char_ja", N),
    ("anchor_prefix_ja", S), ("anchor_confidence", S), ("source_start_sec", F), ("source_end_sec", F),
    ("words", WORDS), ("is_error", B), ("requested_seconds", F), ("tool_task_en", S), ("tool_task_ja", S),
    ("quality_flags", pa.list_(S)), ("provenance", PROV)])
TRANSLATION = pa.struct([("model_id", S), ("model_revision", S), ("adapter", S), ("prompt_hash", S),
                         ("config_hash", S), ("checks_version", S)])
SCHEMA = pa.schema([
    ("conversation_id", S), ("source_id", S), ("source_revision", S), ("scenario", S), ("duration_sec", F),
    ("voice_user", S), ("voice_assistant", S), ("turns", pa.list_(TURN)), ("events", pa.list_(EVENT)),
    ("translation", TRANSLATION), ("quality_flags", pa.list_(S))])
SPLITS = ("train", "validation", "test")


def _row(c: dict) -> dict:
    flags = {f for x in (*c["turns"], *c["events"]) for f in x["quality_flags"]}
    return {**c, "quality_flags": sorted(flags)}


def write_release(done: dict[str, dict], split: dict[str, str], quarantined: dict[str, dict], out: Path,
                  shard_rows: int = 500) -> None:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"既存の出力は上書きしません: {out}")
    tmp = out.with_name(f".{out.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "data").mkdir(parents=True)
    for name in SPLITS:
        rows = [_row(done[i]) for i in sorted(done) if split[i] == name]
        shards = [rows[i:i + shard_rows] for i in range(0, len(rows), shard_rows)]
        for i, s in enumerate(shards):
            pq.write_table(pa.Table.from_pylist(s, schema=SCHEMA),
                           tmp / "data" / f"{name}-{i:05d}-of-{len(shards):05d}.parquet", compression="zstd")
    write_json(tmp / "quarantine.json",
               {k: {"unit_id": v["unit_id"], "flags": v["flags"]} for k, v in sorted(quarantined.items())})
    os.replace(tmp, out)


def to_jsonl(data: Path, out: Path) -> None:
    for p in sorted(Path(data).glob("*.parquet")):
        write_jsonl(Path(out) / f"{p.stem}.jsonl", pq.read_table(p).to_pylist())


def _check_row(r: dict, errors: list[str]) -> None:
    cid = r["conversation_id"]
    turns = {t["turn_id"]: t for t in r["turns"]}
    if len(turns) != len(r["turns"]) or len({e["event_id"] for e in r["events"]}) != len(r["events"]):
        errors.append(f"{cid}: ID が重複")
    if [t["index"] for t in r["turns"]] != list(range(len(r["turns"]))):
        errors.append(f"{cid}: 発話の順序が不正")
    for t in r["turns"]:
        if not (t["text_en"] or "").strip() or not (t["text_ja"] or "").strip():
            errors.append(f"{t['turn_id']}: 空訳または空の英語")
    for e in r["events"]:
        for ref in (e["anchor_turn_id"], *e["related_turn_ids"]):
            if ref not in turns:
                errors.append(f"{e['event_id']}: 参照切れ {ref}")
        if e["type"] != "backchannel" or e["anchor_turn_id"] not in turns:
            continue
        t = turns[e["anchor_turn_id"]]
        if not (e["text_ja"] or "").strip():
            errors.append(f"{e['event_id']}: 相づちが空訳")
        if t["text_ja"][: e["anchor_end_char_ja"]] != e["anchor_prefix_ja"] \
                or not 0 < e["anchor_end_char_ja"] <= len(t["text_ja"]):
            errors.append(f"{e['event_id']}: 日本語接頭辞と位置が不一致")
        if t["text_en"][: e["anchor_end_char_en"]] != e["heard_text_en"]:
            errors.append(f"{e['event_id']}: 英語接頭辞と位置が不一致")


def verify_release(out: Path, expected_ids: set[str], source_texts: dict[str, list[str]] | None = None) -> dict:
    out, errors, seen = Path(out), [], {}
    quarantined = {k for f in out.glob("quarantine.json") for k in json.loads(f.read_text())}
    for p in sorted((out / "data").glob("*.parquet")):
        table = pq.read_table(p)
        if table.schema.names != SCHEMA.names:
            errors.append(f"{p.name}: スキーマが不一致")
            continue
        for r in table.to_pylist():
            cid = r["conversation_id"]
            if cid in seen:
                errors.append(f"{cid}: 会話が重複（{seen[cid]} / {p.name}）")
            seen[cid] = p.name
            _check_row(r, errors)
            if source_texts is not None and [t["text_en"] for t in r["turns"]] != source_texts.get(cid):
                errors.append(f"{cid}: 原文が原典と不一致")
    if both := seen.keys() & quarantined:
        errors.append(f"公開と隔離の両方にある会話: {len(both)} 件")
    if lost := expected_ids - seen.keys() - quarantined:
        errors.append(f"欠落した会話: {len(lost)} 件（例 {sorted(lost)[:3]}）")
    if extra := (seen.keys() | quarantined) - expected_ids:
        errors.append(f"入力に無い会話: {len(extra)} 件")
    return {"published": len(seen), "quarantined": len(quarantined), "expected": len(expected_ids), "errors": errors}


def read_results(run: Path) -> dict[str, dict]:
    return {c["conversation_id"]: c for c in read_jsonl(Path(run) / "results.jsonl")}
