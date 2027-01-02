"""音声版の配布データ（音声を埋め込んだ Parquet）と Dataset Card。公開の手順は jfd.release と同じ。"""

from __future__ import annotations

import argparse
import io
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from jfd import release as base
from jfd.speech.store import RATE, Work

REPO = "tts-dataset/JOSIE-Live-Japanese-Speech"
SHARD = 500_000_000
DATA = Path(__file__).resolve().parents[1] / "data"
ROWS = 4  # 音声が大きいので、1 まとまりの行数を小さくして少しずつ読めるようにする

_S, _F = pa.string(), pa.float64()
_L = pa.list_(_S)
_WORDS = pa.list_(pa.struct([("text", _S), ("start_sec", _F), ("end_sec", _F)]))
SCHEMA = pa.schema([
    ("conversation_id", _S), ("source_id", _S), ("source_revision", _S), ("text_revision", _S), ("scenario", _S),
    ("audio", pa.struct([("bytes", pa.binary()), ("path", _S)])), ("duration_sec", _F),
    ("voice_user", _S), ("voice_assistant", _S), ("source_voice_user", _S),
    ("turns", pa.list_(pa.struct([
        ("turn_id", _S), ("index", pa.int32()), ("speaker", _S), ("text_ja", _S), ("text_en", _S),
        ("was_cut", pa.bool_()), ("start_sec", _F), ("end_sec", _F), ("words", _WORDS),
        ("quality_flags", _L), ("text_quality_flags", _L)]))),
    ("events", pa.list_(pa.struct([
        ("event_id", _S), ("type", _S), ("kind", _S), ("text_ja", _S), ("text_en", _S), ("anchor_turn_id", _S),
        ("related_turn_ids", _L), ("requested_seconds", _F), ("start_sec", _F), ("end_sec", _F), ("words", _WORDS),
        ("quality_flags", _L), ("text_quality_flags", _L)]))),
    ("quality_flags", _L)])


def _feature(t: pa.DataType):
    if pa.types.is_list(t):
        return [_feature(t.value_type)]
    if pa.types.is_struct(t):
        return {f.name: _feature(f.type) for f in t}
    return {"dtype": {"double": "float64"}.get(str(t), str(t)), "_type": "Value"}


_FEATURES = {f.name: _feature(f.type) for f in SCHEMA} | {"audio": {"sampling_rate": RATE, "_type": "Audio"}}
# datasets がこの情報を読み、audio の列を音声として扱う
_ARROW = SCHEMA.with_metadata({"huggingface": json.dumps({"info": {"features": _FEATURES}})})


def merge(r: dict, src: dict, voices: dict, revision: str, audio: bytes) -> dict:
    """日本語音声の記録に、テキスト版の英文・対応・警告を足す。"""
    st, turns = {t["turn_id"]: t for t in src["turns"]}, {t["turn_id"]: t for t in r["turns"]}
    said, events = {e["event_id"]: e for e in r["events"]}, []
    for e in src["events"]:
        x = said.get(e["event_id"])
        if e["type"] == "barge_in":
            x = {"start_sec": turns[e["related_turn_ids"][0]]["start_sec"],
                 "end_sec": turns[e["anchor_turn_id"]]["end_sec"]}
        x = x or {}
        events.append({**{k: e.get(k) for k in ("event_id", "type", "kind", "text_ja", "text_en", "anchor_turn_id",
                                                "related_turn_ids", "requested_seconds")},
                       "start_sec": x.get("start_sec"), "end_sec": x.get("end_sec"), "words": x.get("words", []),
                       "quality_flags": x.get("quality_flags", []), "text_quality_flags": e["quality_flags"]})
    cid = r["conversation_id"]
    return {"conversation_id": cid, **{k: src[k] for k in ("source_id", "source_revision", "scenario")},
            "text_revision": revision, "audio": {"bytes": audio, "path": f"{cid}.flac"},
            "duration_sec": r["duration_sec"], "voice_user": voices[src["voice_user"]], "voice_assistant": "assistant",
            "source_voice_user": src["voice_user"], "events": events, "quality_flags": r["quality_flags"],
            "turns": [{**t, "text_en": st[t["turn_id"]]["text_en"],
                       "text_quality_flags": st[t["turn_id"]]["quality_flags"]} for t in r["turns"]]}


def _shard(job: tuple[str, list[tuple[str, str]]], revision: str, out: Path) -> None:
    name, items = job
    cache: dict[str, tuple] = {}
    tmp = out / f".{name}.tmp"
    with pq.ParquetWriter(tmp, _ARROW, compression="zstd") as f:
        for i in range(0, len(items), ROWS):
            rows = []
            for part, cid in items[i: i + ROWS]:
                if part not in cache:
                    w, need = Work(part), {c for p, c in items if p == part}
                    kept = ({r["conversation_id"]: r for r in w.rows(n) if r["conversation_id"] in need}
                            for n in ("rows.jsonl", "convs.jsonl"))
                    cache[part] = (*kept, json.loads((w.root / "voices.json").read_text())["mapping"])
                r, c, v = cache[part]
                rows.append(merge(r[cid], c[cid], v, revision, (Path(part) / "out" / f"{cid}.flac").read_bytes()))
            f.write_table(pa.Table.from_pylist(rows, schema=_ARROW))
    os.replace(tmp, out / name)


def write(work: Path, out: Path, revision: str, workers: int) -> list[str]:
    """work: 区画ごとの作業フォルダの親。並びはテキスト版と同じ。"""
    data = Path(out) / "data"
    if data.exists():
        raise SystemExit(f"{data} はすでにあります。別の出力先を使ってください")
    data.mkdir(parents=True)
    splits: dict[str, list[list[tuple[str, str]]]] = {}
    size: Counter = Counter()
    for part in sorted(p.parent for p in Path(work).glob("*/rows.jsonl")):
        split = part.name.split("-")[0]
        for c in Work(part).rows("convs.jsonl"):
            n = (part / "out" / f"{c['conversation_id']}.flac").stat().st_size
            if split not in splits or size[split] + n > SHARD:
                splits.setdefault(split, []).append([])
                size[split] = 0
            size[split] += n
            splits[split][-1].append((str(part), c["conversation_id"]))
    jobs = [(f"{s}-{i:05d}-of-{len(g):05d}.parquet", x) for s, g in splits.items() for i, x in enumerate(g)]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(partial(_shard, revision=revision, out=data), jobs))
    return [n for n, _ in jobs]


def _scan(p: Path) -> list[dict]:
    """1 ファイル分の点検。音声は長さ・形式を確かめ、中身は返さない。"""
    f, out = pq.ParquetFile(p), []
    if f.schema_arrow.names != SCHEMA.names:
        return [{"id": p.name, "errors": ["スキーマが不一致"]}]
    for g in range(f.num_row_groups):
        for r in f.read_row_group(g).to_pylist():
            e, d = [], r["duration_sec"]
            i = sf.info(io.BytesIO(r["audio"]["bytes"]))
            if (i.samplerate, i.channels, i.subtype, i.format) != (RATE, 2, "PCM_16", "FLAC"):
                e.append("音声の形式")
            if abs(i.duration - d) > 0.001:
                e.append("音声の長さ")
            for x in (*r["turns"], *(x for x in r["events"] if x["type"] in ("backchannel", "barge_in"))):
                spoken = x["words"] or x.get("type") == "barge_in"
                if not (spoken and 0 <= x["start_sec"] < x["end_sec"] <= d + 0.001):
                    e.append("時刻の範囲")
            out.append({"id": r["conversation_id"], "errors": e, "split": p.name.split("-")[0], "sec": d,
                        "events": Counter(x["type"] for x in r["events"]), "voice": r["voice_user"],
                        "turns": [(t["turn_id"], t["speaker"], t["text_ja"], t["text_en"]) for t in r["turns"]],
                        "said": [(x["event_id"], x["type"], x["text_ja"]) for x in r["events"]],
                        "flags": Counter(q for x in (r, *r["turns"], *r["events"]) for q in x["quality_flags"])})
    return out


def verify(rel: Path, source: list[dict], workers: int) -> dict:
    """配布ファイルを読み直し、テキスト版の全会話と照合する。"""
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for f in ex.map(_scan, sorted((Path(rel) / "data").glob("*.parquet"))) for r in f]
    errors, want = [f"{r['id']}: {e}" for r in rows for e in r["errors"]], {c["conversation_id"]: c for c in source}
    rows = [r for r in rows if "turns" in r]
    for r in rows:
        if not (c := want.get(r["id"])):
            errors.append(f"{r['id']}: テキスト版に無い会話")
            continue
        if r["turns"] != [(t["turn_id"], t["speaker"], t["text_ja"], t["text_en"]) for t in c["turns"]] \
                or r["said"] != [(x["event_id"], x["type"], x["text_ja"]) for x in c["events"]]:
            errors.append(f"{r['id']}: 本文がテキスト版と不一致")
    n = Counter(r["id"] for r in rows)
    errors += [f"{k}: 会話が重複" for k, v in n.items() if v > 1]
    if lost := want.keys() - n.keys():
        errors.append(f"欠落した会話: {len(lost)} 件")
    total = sum((Counter(r["events"]) for r in rows), Counter())
    return {"conversations": len(n), "hours": round(sum(r["sec"] for r in rows) / 3600, 1),
            "split": dict(Counter(r["split"] for r in rows)), "turns": sum(len(r["turns"]) for r in rows),
            "events": dict(total), "voices": len({r["voice"] for r in rows}),
            "flags": dict(sum((r["flags"] for r in rows), Counter())), "errors": errors}


def text_rows(folder: Path) -> list[dict]:
    return [r for p in sorted((Path(folder) / "data").glob("*.parquet"))
            for r in pq.read_table(p, columns=["conversation_id", "turns", "events"]).to_pylist()]


FRONT = """---
license: cc-by-4.0
language: [ja, en]
task_categories: [text-to-speech, automatic-speech-recognition, audio-to-audio]
tags: [full-duplex, spoken-dialogue, backchannels, barge-in, synthetic, synthetic-speech, machine-translated, audio]
pretty_name: JOSIE-Live Japanese Speech (unofficial)
configs:
- config_name: default
  data_files:
  - {split: train, path: data/train-*.parquet}
  - {split: validation, path: data/validation-*.parquet}
  - {split: test, path: data/test-*.parquet}
---

"""

USAGE = f"""```python
from datasets import load_dataset  # pip install "datasets[audio]"

ds = load_dataset("{REPO}", split="validation", streaming=True)
r = next(iter(ds))
audio = r["audio"].get_all_samples()  # audio.data: [2, samples], 24 kHz. 0 = assistant, 1 = user
for t in r["turns"]:
    print(t["start_sec"], t["end_sec"], t["speaker"], t["text_ja"])
```"""

EXPORT = f"""```python
import json, pathlib
from datasets import Audio, load_dataset

ds = load_dataset("{REPO}", split="validation", streaming=True).cast_column("audio", Audio(decode=False))
for r in ds:
    out = pathlib.Path("out") / r["conversation_id"]
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".flac").write_bytes(r["audio"]["bytes"])
    said = [t for t in r["turns"] if t["speaker"] == "assistant"] + r["events"]
    words = sorted((w for x in said for w in x["words"]), key=lambda w: w["start_sec"])
    out.with_suffix(".json").write_text(json.dumps({{"alignments": [
        [w["text"], [w["start_sec"], w["end_sec"]], "SPEAKER_MAIN"] for w in words]}}, ensure_ascii=False))
```"""

MODELS = [("google/gemma-4-31B-it", "842da3794eaa", "Apache-2.0", "翻訳", "translation"),
          ("dena-ai/Irodori-TTS-v5-Small-PDD-4step", "a18e2a2f2139", "MIT", "音声の生成", "speech synthesis"),
          ("dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder", "6f0939ff6f9b", "MIT", "同上（デコーダー）",
           "speech synthesis (decoder)"),
          ("Aratako/Irodori-TTS-v5-Small", "041d283300ab", "MIT", "助手の声の作成", "assistant reference voice"),
          ("Qwen/Qwen3-ForcedAligner-0.6B-hf", "c07281df297b", "Apache-2.0", "語の時刻", "word timings"),
          ("openai/whisper-large-v3", "06f233fe06e7", "Apache-2.0", "読みの検査", "reading check"),
          ("sbintuitions/kana-whisper", "88ecb3d79c58", "MIT", "読みの検査", "reading check"),
          ("microsoft/wavlm-base-plus-sv", "feb593a6c23c", "", "声の検査", "voice check")]


def card(s: dict, lang: str) -> str:
    ja = lang == "ja"
    f, e, sp = Counter(s["flags"]), Counter(s["events"]), Counter(s["split"])
    models = "\n".join(f"- [{m}](https://huggingface.co/{m}) `{r}`" + (f" ({lic})" if lic else "")
                       + f": {a if ja else b}" for m, r, lic, a, b in MODELS)
    v = {"SRC": base.SOURCE, "CC": base.CC, "TEXT": base.REPO, "N": f"{s['conversations']:,}", "H": s["hours"],
         "TRAIN": f"{sp['train']:,}", "VAL": sp["validation"], "TEST": sp["test"], "TURNS": f"{s['turns']:,}",
         "BC": f"{e['backchannel']:,}", "BI": f"{e['barge_in']:,}", "VOICES": s["voices"], "MODELS": models,
         "READ": f["reading_needs_review"], "VOICE": f["voice_needs_review"], "PAUSE": f["pause_estimated"],
         "USAGE": USAGE, "EXPORT": EXPORT}
    c = ("" if ja else FRONT) + (DATA / f"speech_card_{lang}.md").read_text(encoding="utf-8")
    for k in sorted(v, key=len, reverse=True):
        c = c.replace(f"<{k}>", str(v[k]))
    return c



def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["write", "check", "upload", "resume"])
    p.add_argument("release", type=Path)
    p.add_argument("--work", type=Path, help="write: 区画ごとの作業フォルダの親")
    p.add_argument("--text", type=Path, help="write / check: テキスト版のフォルダ")
    p.add_argument("--text-revision", help="write: 公開したテキスト版の revision")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--confirm", default="", help="upload / resume: 公開先と同じ名前")
    p.add_argument("--tag", help="upload / resume: 版のタグ")
    a = p.parse_args()
    if a.cmd == "write":
        print(len(write(a.work, a.release, a.text_revision, a.workers)), "ファイル")
        return
    report = a.release.parent / f"{a.release.name}.check.json"
    if a.cmd == "check":  # 公開するファイルには触れず、説明文だけを書く
        s = verify(a.release, text_rows(a.text), a.workers)
        for lang, name in (("en", "README.md"), ("ja", "README_ja.md")):
            (a.release / name).write_text(card(s, lang), encoding="utf-8")
        s["secrets"] = base.scan_secrets(a.release.glob("*.md"))
        s["files"] = base.plan(a.release)
        report.write_text(json.dumps(s, ensure_ascii=False, indent=1))
        print(json.dumps({**s, "files": len(s["files"]), "gb": round(sum(f["size"] for f in s["files"]) / 1e9, 2),
                          "errors": [len(s["errors"]), s["errors"][:3]]}, ensure_ascii=False, indent=1))
        return
    s = json.loads(report.read_text())
    if s["errors"] or s["secrets"] or s["files"] != base.plan(a.release):
        raise base.NotApproved("検査に通った内容と違います。check をやり直してください")
    from huggingface_hub import HfApi

    oid = getattr(base, a.cmd)(a.release, REPO, a.confirm, HfApi())
    HfApi().create_tag(REPO, tag=a.tag, revision=oid, repo_type="dataset")
    print(json.dumps({"repo": REPO, "revision": oid, "tag": a.tag}))


if __name__ == "__main__":
    main()
