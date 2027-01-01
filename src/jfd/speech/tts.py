"""Irodori-TTS の環境で動かす音声生成（GPU）。

公式ランタイム（MIT、scripts/speech_setup.sh の版に固定）に、DeNA の 4 ステップ版と軽いデコーダーを差し込む。
差し込みの部分は DeNA のモデルカード（MIT）の手順による。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import irodori_tts.checkpoint
import irodori_tts.generation
import torch
import torchaudio
from huggingface_hub import snapshot_download
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, download_hf_checkpoint
from safetensors.torch import load_file
from torch import nn

from jfd.speech import mix, plan, voices
from jfd.speech.store import RATE, Work

BASE = "Aratako/Irodori-TTS-v5-Small"
FAST = "dena-ai/Irodori-TTS-v5-Small-PDD-4step"
DECODER = "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder"
STEPS = 4
STYLE = {"user": "友だちと気軽に話す、自然な会話。普通のテンポ。",
         "assistant": "温かく丁寧に話しかける、自然な会話。落ち着いた普通のテンポ。"}
STYLE_EN = "Casual, natural conversation with a friend, at a moderate pace."
SAMPLE = {
    "user": "この前の休みに、久しぶりに海まで出かけたんだ。朝はちょっと曇ってたけど、昼ごろには晴れてきて、"
            "すごく気持ちよかったよ。近くの食堂で魚の定食を食べて、そのあと砂浜を少し歩いたんだ。",
    "assistant": "こんにちは、ジョシーです。今日はどのようなことをお手伝いしましょうか。予定の確認や調べもの、"
                 "ちょっとした相談でも大丈夫ですよ。分からないことがあれば、そのときは正直にお伝えします。急がなくていいので、"
                 "思いついたところから、ゆっくり話してみてくださいね。"}


def use_pdd() -> None:
    base = irodori_tts.checkpoint.TextToLatentRFDiT

    class PDD(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            o = self.out_proj
            self.out_proj = nn.Linear(o.in_features, STEPS * o.out_features)

    grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
    grid[0], grid[-1] = 1.0, 0.0
    grid = grid.float()[:: 128 // STEPS]

    @torch.inference_mode()
    def sample(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
        x, t = initial_noise.float(), grid.to(initial_noise.device)
        ctx = model.project_context(conditions) if use_context_kv_cache else None
        for i in range(STEPS):
            out = model.velocity(x.to(model.dtype), t[i].expand(x.shape[0]).to(model.dtype), conditions, latent_mask,
                                 context_kv=ctx)
            x = x + (t[i + 1] - t[i]) * out.reshape(*x.shape[:2], STEPS, x.shape[2])[:, :, i].float()
        return x.to(model.dtype)

    irodori_tts.checkpoint.TextToLatentRFDiT = PDD
    irodori_tts.generation.sample_euler_rf_cfg = sample


class Snake(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, c, 1))

    def forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).square()


class Residual(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.layers = nn.Sequential(Snake(c), nn.Conv1d(c, c, 7, padding=3 * d, dilation=d), Snake(c),
                                    nn.Conv1d(c, c, 1))

    def forward(self, x):
        return x + self.layers(x)


class Decoder(nn.Module):
    def __init__(self, width, sample_rate):
        super().__init__()
        self.projection = nn.Conv1d(32, 1024, 1)
        self.intro = nn.Conv1d(1024, width, 7, padding=3)
        self.blocks = nn.ModuleList()
        for i, s in enumerate({48000: (12, 10, 8, 2), 24000: (12, 10, 4, 2)}[sample_rate]):
            a, b = width // 2**i, width // 2 ** (i + 1)
            self.blocks.append(nn.Sequential(Snake(a), nn.ConvTranspose1d(a, b, 2 * s, stride=s, padding=s // 2),
                                             *(Residual(b, d) for d in (1, 3, 9))))
        last = width // 16
        self.post = nn.Sequential(Snake(last), nn.Conv1d(last, 1, 7, padding=3), nn.Tanh())

    def forward(self, z):
        x = self.intro(self.projection(z))
        for b in self.blocks:
            x = b(x)
        return self.post(x)


def runtime(fast: bool, precision: str = "fp32", light_decoder: bool = False) -> InferenceRuntime:
    if fast:
        use_pdd()
    rt = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(download_hf_checkpoint(FAST if fast else BASE)), model_device="cuda", codec_device="cuda",
        model_precision=precision, codec_precision="fp32"))
    if not rt.watermarker.ready:
        raise SystemExit("電子透かしを入れられないため中止します")
    if light_decoder:
        p = Path(snapshot_download(DECODER, allow_patterns="w768-48k/*")) / "w768-48k"
        d = Decoder(**json.loads((p / "config.json").read_text()))
        d.load_state_dict(load_file(p / "model.safetensors"))
        rt.codec.model.quantizer.out_proj = nn.Identity()
        rt.codec.model.decoder = d.eval().requires_grad_(False).to(rt.codec.device, rt.codec.dtype)
    return rt


def finish(r) -> torch.Tensor:
    a = torchaudio.functional.resample(r.audio.float().cuda(), r.sample_rate, RATE)[0].cpu().numpy()
    return mix.trim(a, RATE)


def cmd_assistant(w: Work, a) -> None:
    """助手の声は元の 40 ステップ版で作る（試聴で決めた声と同じ設定）。"""
    rt, t = runtime(False), voices.table()
    rq = [SamplingRequest(text=SAMPLE["assistant" if v == "assistant" else "user"], voice_caption=c["ja"],
                          style_caption=STYLE["assistant" if v == "assistant" else "user"], seed=11, num_steps=40)
          for v, c in t.items()]
    w.save(w.root / "voices/assistant.flac", finish(rt.synthesize_batch(rq[:30])[0]))


def cmd_voices(w: Work, a) -> None:
    rt, jobs = runtime(True), []
    for v, c in voices.table().items():
        if v != "assistant" and not list((w.root / "cands").glob(f"{v}.*")):  # 候補のある声は作り直さない
            for s in range(1, (12 if c["sex"] == "M" else 5) + 1):
                jobs += [(v, s, "ja+", c["ja"], STYLE["user"]), (v, s, "ja", c["ja"], None),
                         (v, s, "en+", c["en"], STYLE_EN), (v, s, "en", c["en"], None)]
    # 話し方の指定がある要求とない要求は、同じバッチに入れられない
    groups = [[j for j in jobs if (j[4] is None) == plain] for plain in (False, True)]
    for part in (g[i: i + 48] for g in groups for i in range(0, len(g), 48)):
        rs = rt.synthesize_batch([SamplingRequest(text=SAMPLE["user"], voice_caption=c, style_caption=st, seed=s)
                                  for _, s, _, c, st in part])
        for (v, s, k, _, _), r in zip(part, rs, strict=True):
            w.save(w.root / f"cands/{v}.{s}.{k}.flac", finish(r))
    print("candidates", len(jobs), flush=True)


def cmd_synth(w: Work, a) -> None:
    todo = [u for u in w.todo(a.attempt) if not w.take(a.attempt, u["utt_id"]).exists()]
    if not todo:  # 済んでいれば重みを読まない
        return
    todo.sort(key=lambda u: len(u["text"]))
    rt = runtime(True, "bf16", True)
    t0, sec, i = time.time(), 0.0, 0
    with ThreadPoolExecutor(4) as ex:
        jobs = []
        while i < len(todo):
            n = max(4, min(a.batch, a.chars // max(20, len(todo[min(i + 31, len(todo) - 1)]["text"]))))
            part = todo[i: i + n]
            i += n
            rs = rt.synthesize_batch([SamplingRequest(
                text=plan.spoken(u["text"]), ref_wav=str(w.root / f"voices/{u['voice']}.flac"),
                style_caption=STYLE[u["role"]], seed=(u["seed"] + 1_000_003 * a.attempt) % 2**31) for u in part])
            for u, r in zip(part, rs, strict=True):
                x = finish(r)
                sec += len(x) / RATE
                jobs.append(ex.submit(w.save, w.take(a.attempt, u["utt_id"]), x))
            if len(jobs) % 512 < n:
                print(json.dumps({"done": i, "of": len(todo), "audio_h": round(sec / 3600, 2),
                                  "x": round(sec / (time.time() - t0))}), flush=True)
        for j in jobs:
            j.result()
    print(json.dumps({"attempt": a.attempt, "n": len(todo), "audio_sec": round(sec), "wall": round(time.time() - t0, 1),
                      "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["assistant", "voices", "synth"])
    p.add_argument("work", type=Path)
    p.add_argument("--attempt", type=int, default=0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--chars", type=int, default=12000, help="1 回にまとめる文字数の目安")
    args = p.parse_args()
    {"assistant": cmd_assistant, "voices": cmd_voices, "synth": cmd_synth}[args.cmd](Work(args.work), args)
