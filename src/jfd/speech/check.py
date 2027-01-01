"""読みの検査、語の時刻付け、声の選定（GPU、このリポジトリの環境の `speech` グループで動かす）。"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from jfd.prepare import write_json, write_jsonl
from jfd.speech import mix, plan, reading, voices
from jfd.speech.store import RATE, Work

ASR = {"lv3": "openai/whisper-large-v3", "kana": "sbintuitions/kana-whisper"}
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B-hf"


def to16k(a: np.ndarray, rate: int = RATE) -> np.ndarray:
    return torchaudio.functional.resample(torch.from_numpy(a), rate, 16000).numpy()


class Recognizer:
    def __init__(self, name: str):
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.proc = AutoProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float16).cuda().eval()

    @torch.inference_mode()
    def __call__(self, audios: list[np.ndarray], batch: int) -> list[str]:
        parts = [(i, p) for i, a in enumerate(audios) for p in mix.pieces(a, 16000)]
        order = sorted(range(len(parts)), key=lambda k: len(parts[k][1]))
        text: dict[int, str] = {}
        for s in range(0, len(order), batch):
            ks = order[s: s + batch]
            x = self.proc.feature_extractor([parts[k][1] for k in ks], sampling_rate=16000, return_tensors="pt",
                                            device="cuda").input_features.to("cuda", torch.float16)
            limit = int(min(430, 25 + len(parts[ks[-1]][1]) / 16000 * 18))
            ids = self.model.generate(x, language="ja", task="transcribe", num_beams=1, do_sample=False,
                                      max_new_tokens=limit)
            text.update(zip(ks, self.proc.batch_decode(ids, skip_special_tokens=True), strict=True))
        out = [""] * len(audios)
        for k, (i, _) in enumerate(parts):
            out[i] += text[k]
        return out


class Speaker:
    """固定した声との近さ。中央の 4 秒か 6 秒だけを使い、同じ長さどうしをまとめて計算する。"""

    def __init__(self, w: Work):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        name = "microsoft/wavlm-base-plus-sv"
        self.fe, self.net = AutoFeatureExtractor.from_pretrained(name), WavLMForXVector.from_pretrained(name)
        self.net = self.net.cuda().eval()
        self.ref = {}
        for p in (w.root / "voices").glob("*.flac"):
            a = to16k(sf.read(p, dtype="float32")[0])
            parts = [a[i: i + 96000] for i in range(0, max(1, len(a) - 95999), 48000)]
            e = self.embed(parts).mean(0)
            self.ref[p.stem] = e / np.linalg.norm(e)

    @torch.inference_mode()
    def embed(self, xs: list[np.ndarray]) -> np.ndarray:
        x = self.fe(xs, sampling_rate=16000, return_tensors="pt").to("cuda")
        return torch.nn.functional.normalize(self.net(**x).embeddings, dim=-1).cpu().numpy()

    def __call__(self, audio: list[np.ndarray], names: list[str]) -> list[float | None]:
        out: list[float | None] = [None] * len(audio)
        groups: dict[int, list[int]] = {}
        for i, a in enumerate(audio):
            if len(a) >= 64000:
                groups.setdefault(96000 if len(a) >= 96000 else 64000, []).append(i)
        for n, ids in groups.items():
            for s in range(0, len(ids), 64):
                part = ids[s: s + 64]
                e = self.embed([audio[i][(len(audio[i]) - n) // 2:][:n] for i in part])
                for i, v in zip(part, e, strict=True):
                    out[i] = round(float(v @ self.ref[names[i]]), 4)
        return out


def cmd_asr(w: Work, a) -> None:
    done = {r["utt_id"] for r in w.rows(f"checks/{a.attempt}.jsonl")}
    todo = [u for u in w.todo(a.attempt) if u["utt_id"] not in done] if a.attempt == 0 else \
        [u for u in w.rows("plan.jsonl") if u["utt_id"] not in done and w.take(a.attempt, u["utt_id"]).exists()]
    if not todo:
        return
    todo.sort(key=lambda u: len(u["text"]))
    t0, models = time.time(), {k: Recognizer(v) for k, v in ASR.items()}
    speaker = Speaker(w)
    load = lambda u: to16k(w.load(a.attempt, u["utt_id"]))  # noqa: E731
    bad = 0
    with ThreadPoolExecutor(6) as ex, ProcessPoolExecutor(5, mp_context=get_context("spawn")) as cpu:
        for i in range(0, len(todo), 1024):
            part = todo[i: i + 1024]
            audio = list(ex.map(load, part))
            hyp = {k: m(audio, a.batch) for k, m in models.items()}
            hyps = [{k: hyp[k][j] for k in hyp} for j in range(len(part))]
            near = speaker(audio, [u["voice"] for u in part])
            got = cpu.map(reading.check, [(plan.spoken(u["text"]), h) for u, h in zip(part, hyps, strict=True)],
                          chunksize=16)
            rows = [{"utt_id": u["utt_id"], **reading.with_voice(r, len(x) / 16000, v),
                     "sec": round(len(x) / 16000, 3), "hyp": h}
                    for u, r, x, h, v in zip(part, got, audio, hyps, near, strict=True)]
            bad += sum(not r["ok"] for r in rows)
            w.append(f"checks/{a.attempt}.jsonl", rows)
            print(json.dumps({"done": i + len(part), "of": len(todo), "bad": bad, "sec": round(time.time() - t0)}),
                  flush=True)


def cmd_rejudge(w: Work, a) -> None:
    """検査の規則を変えたとき、保存した書き起こしで判定だけをやり直す。"""
    text = {u["utt_id"]: plan.spoken(u["text"]) for u in w.rows("plan.jsonl")}
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as cpu:
        for p in sorted((w.root / "checks").glob("*.jsonl")):
            rows = w.rows(f"checks/{p.name}")
            got = cpu.map(reading.check, [(text[r["utt_id"]], r["hyp"]) for r in rows], chunksize=32)
            rows = [{**r, **reading.with_voice(g, r["sec"], r.get("voice"))} for r, g in zip(rows, got, strict=True)]
            write_jsonl(p, rows)
            print(json.dumps({"file": p.name, "n": len(rows), "bad": sum(not r["ok"] for r in rows)}), flush=True)


def cmd_align(w: Work, a) -> None:
    from transformers import AutoModelForTokenClassification, AutoProcessor

    proc = AutoProcessor.from_pretrained(ALIGNER)
    model = AutoModelForTokenClassification.from_pretrained(ALIGNER, dtype=torch.bfloat16).cuda().eval()
    done, best = {r["utt_id"] for r in w.rows("spans.jsonl")}, w.chosen()
    todo = [u for u in w.rows("plan.jsonl") if u["utt_id"] not in done]
    todo.sort(key=lambda u: best[u["utt_id"]]["sec"])
    t0, failed, i = time.time(), 0, 0
    with ThreadPoolExecutor(6) as ex:
        while i < len(todo):
            longest = best[todo[min(i + 31, len(todo) - 1)]["utt_id"]]["sec"]
            part = todo[i: i + max(1, min(a.batch, int(1500 / max(1, longest))))]
            i += len(part)
            audio = list(ex.map(lambda u: to16k(w.load(best[u["utt_id"]]["attempt"], u["utt_id"])), part))
            x, lists = proc.prepare_forced_aligner_inputs(audio=audio, transcript=[u["text"] for u in part],
                                                          language="Japanese")
            x = x.to("cuda", torch.bfloat16)
            with torch.inference_mode():
                logits = model(**x).logits
            got = proc.decode_forced_alignment(logits=logits, input_ids=x["input_ids"], word_lists=lists,
                                               timestamp_token_id=model.config.timestamp_token_id)
            rows = []
            for u, ws, s in zip(part, got, audio, strict=True):
                end = len(s) / 16000
                ws = [{"text": v["text"], "start": min(v["start_time"], end), "end": min(v["end_time"], end)}
                      for v in ws]
                try:
                    sp, ok = reading.spans(u["text"], ws), bool(ws)
                except ValueError:
                    sp, ok = [], False
                if not ok:  # 語の時刻が取れない単位は、全体を 1 語として残す
                    failed += 1
                    sp = [{"text": u["text"], "start": 0.0, "end": end, "char_start": 0, "char_end": len(u["text"])}]
                rows.append({"utt_id": u["utt_id"], "ok": ok, "words": sp})
            w.append("spans.jsonl", rows)
    print(json.dumps({"aligned": len(todo), "failed": failed, "sec": round(time.time() - t0)}), flush=True)


def cmd_voices(w: Work, a) -> None:
    """voices/<声>.flac がすでにある声は変えない。選び直すときは、そのファイルを除いてから実行する。"""
    import parselmouth
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, WavLMForXVector

    g = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
    s = "microsoft/wavlm-base-plus-sv"
    gf, gm = AutoFeatureExtractor.from_pretrained(g), AutoModelForAudioClassification.from_pretrained(g).cuda().eval()
    sf_, sm = AutoFeatureExtractor.from_pretrained(s), WavLMForXVector.from_pretrained(s).cuda().eval()
    male = next(i for i, n in gm.config.id2label.items() if n.lower().startswith("m"))

    @torch.inference_mode()
    def measure(path: Path) -> dict:
        x = to16k(sf.read(path, dtype="float32")[0])
        f = parselmouth.Sound(x.astype(np.float64), 16000).to_pitch(pitch_floor=65, pitch_ceiling=500)
        f = f.selected_array["frequency"]
        p = gm(**gf(x[: 16000 * 8], sampling_rate=16000, return_tensors="pt").to("cuda")).logits.softmax(-1)[0]
        e = sm(**sf_(x[: 16000 * 15], sampling_rate=16000, return_tensors="pt").to("cuda")).embeddings[0]
        return {"f0": float(np.median(f[f > 0])), "male": float(p[male]),
                "emb": torch.nn.functional.normalize(e, dim=-1).cpu().numpy()}

    cands = []
    for p in sorted((w.root / "cands").glob("*.flac")):
        v, seed, style = p.name.split(".")[:3]
        cands.append({"voice": v, "seed": int(seed), "style": style, "path": p, **measure(p)})
    names = [v for v in voices.table() if v != "assistant"]
    helper = measure(w.root / "voices/assistant.flac")
    old = json.loads((w.root / "voices.json").read_text())["voices"] if (w.root / "voices.json").exists() else {}
    fixed = {v: {**old[v], "voice": v, "path": None, **measure(w.root / f"voices/{v}.flac")}
             for v in names if v in old and (w.root / f"voices/{v}.flac").exists()}
    got, missing = voices.choose(cands, names, helper["emb"], fixed)
    if missing:
        raise SystemExit(f"候補が足りない声: {missing}")
    for v, c in got.items():
        if c["path"]:
            shutil.copy(c["path"], w.root / f"voices/{v}.flac")
    e = np.stack([got[v]["emb"] for v in names] + [helper["emb"]])
    sim = (e @ e.T)[np.triu_indices(len(e), 1)]
    write_json(w.root / "voices.json", {
        "mapping": voices.mapping({v: c["f0"] for v, c in got.items()}),
        "voices": {v: {"seed": c["seed"], "style": c["style"], "f0": round(c["f0"], 1)} for v, c in got.items()}})
    f0 = {k: sorted(round(c["f0"]) for v, c in got.items() if v[1] == k) for k in "MF"}
    print(json.dumps({"candidates": len(cands), "fit": sum(voices.fits(c) for c in cands),
                      "max_similarity": round(float(sim.max()), 3), "over_0.95": int((sim > 0.95).sum()),
                      "median": round(float(np.median(sim)), 3),
                      "f0": f0}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["asr", "rejudge", "align", "voices"])
    p.add_argument("work", type=Path)
    p.add_argument("--attempt", type=int, default=0)
    p.add_argument("--batch", type=int, default=96)
    args = p.parse_args()
    {"asr": cmd_asr, "rejudge": cmd_rejudge, "align": cmd_align, "voices": cmd_voices}[args.cmd](Work(args.work), args)
