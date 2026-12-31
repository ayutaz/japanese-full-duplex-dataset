"""推論バックエンド。外部 API へのフォールバックは持たない。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from tokenizers import Tokenizer, models, pre_tokenizers

from jfd.numbers import english_numbers
from jfd.prompts import ChatTokenizer, Prompt


class BackendOOM(RuntimeError):
    """GPU メモリ不足。呼び出し側がバッチを縮小する。"""


@dataclass(frozen=True)
class Generation:
    text: str
    finish_reason: str
    n_tokens: int


class MockBackend:
    """CPU だけで縦断テストを行う模擬翻訳。出力は入力から決まる。"""

    def __init__(self, crash_after: int | None = None, oom_above: int | None = None):
        t = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        t.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = ChatTokenizer(t, "{% for m in messages %}{{ m['content'] }}{% endfor %}", {})
        self.crash_after, self.oom_above = crash_after, oom_above
        self.calls = self.prompts = self.max_ok_batch = 0

    def generate(self, prompts: list[Prompt], params: dict) -> list[Generation]:
        if self.oom_above is not None and len(prompts) > self.oom_above:
            raise BackendOOM(f"batch={len(prompts)}")
        if self.crash_after is not None and self.calls >= self.crash_after:
            raise KeyboardInterrupt
        self.calls += 1
        self.prompts += len(prompts)
        self.max_ok_batch = max(self.max_ok_batch, len(prompts))
        return [Generation(self._fake(p), "stop", 8) for p in prompts]

    @staticmethod
    def _fake(p: Prompt) -> str:
        if p.unit.kind == "backchannel":
            return "うん。"
        h = int(hashlib.sha256(p.masked_src.encode()).hexdigest(), 16)
        s = "".join("あいうえおかきくけこ"[h >> (4 * i) & 7] for i in range(4))
        nums = "、".join(f"{v:g}" if v < 1e6 else f"{v:.0f}" for g in english_numbers(p.masked_src) for v in g)
        neg = "ない" if re.search(r"\bnot?\b|n't", p.masked_src) else ""
        return s + nums + neg + "".join(re.findall(r"⟦\d+⟧", p.masked_src)) + "。"


def stop_strings(src: str) -> list[str] | None:
    """1 行の原文の訳は 1 行。改行したら、訳ではないものを書き始めている。"""
    return None if "\n" in src else ["\n"]


class VllmBackend:
    """vLLM オフラインバッチ。Mac では import されない。"""

    def __init__(self, model_path: str, tokenizer: ChatTokenizer, max_context: int, engine: dict | None = None):
        from vllm import LLM

        self.tokenizer = tokenizer
        self.llm = LLM(model=model_path, max_model_len=max_context,
                       **{"dtype": "bfloat16", "enable_prefix_caching": True, "disable_log_stats": False,
                          **(engine or {})})

    def submit(self, key: str, prompt: Prompt, params: dict) -> None:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        sp = SamplingParams(max_tokens=prompt.max_tokens, output_kind=RequestOutputKind.FINAL_ONLY,
                            stop=stop_strings(prompt.masked_src), **params)
        self.llm.llm_engine.add_request(key, {"prompt_token_ids": prompt.token_ids}, sp)

    def poll(self) -> list[tuple[str, Generation]]:
        """1 ステップ進め、終わったものだけを返す。"""
        return [(r.request_id, self._result(r)) for r in self.llm.llm_engine.step() if r.finished]

    def metrics(self) -> dict:
        """prefix cache、投機的デコード、退避回数の累計。"""
        keep = ("prefix_cache", "spec_decode", "preemption")
        return {m.name.removeprefix("vllm:"): m.value for m in self.llm.get_metrics()
                if hasattr(m, "value") and any(k in m.name for k in keep)}

    @staticmethod
    def _result(r) -> Generation:
        o = r.outputs[0]
        return Generation(o.text, "newline" if o.stop_reason == "\n" else o.finish_reason, len(o.token_ids))

    def generate(self, prompts: list[Prompt], params: dict) -> list[Generation]:
        import torch
        from vllm import SamplingParams

        try:
            res = self.llm.generate(
                [{"prompt_token_ids": p.token_ids} for p in prompts],
                [SamplingParams(max_tokens=p.max_tokens, **params) for p in prompts], use_tqdm=False)
        except torch.cuda.OutOfMemoryError as e:
            raise BackendOOM(str(e)) from e
        return [self._result(r) for r in res]
