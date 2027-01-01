"""モデル公式テンプレートへの組み立てと、実 tokenizer によるトークン予算管理。"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from jfd.units import Unit

_RAW = files("jfd.data").joinpath("guidelines.toml").read_bytes()
GUIDE = tomllib.loads(_RAW.decode())
_FIXES = files("jfd.data").joinpath("fixes.toml").read_bytes()
FIXES = tomllib.loads(_FIXES.decode())
FIXES_HASH = hashlib.sha256(_FIXES).hexdigest()
ADAPTERS = ("lumen", "qingqiu", "gemma")
ADAPTER_VERSION = "3"
PROMPT_HASH = hashlib.sha256(_RAW + ADAPTER_VERSION.encode()).hexdigest()

_PROTECT = re.compile(r"```.*?```|`[^`]+`|https?://[^\s<>\"')\]]+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.S)


class TooLong(ValueError):
    """履歴を全て外しても原文が収まらない。切り捨てずに呼び出し側で分割する。"""


def protect(text: str) -> tuple[str, list[str]]:
    saved: list[str] = []

    def sub(m: re.Match) -> str:
        saved.append(m.group())
        return f"⟦{len(saved) - 1}⟧"

    return _PROTECT.sub(sub, text), saved


def restore(text: str, saved: list[str]) -> str:
    return re.sub(r"⟦(\d+)⟧", lambda m: saved[int(m[1])] if int(m[1]) < len(saved) else m.group(), text)


class ChatTokenizer:
    """tokenizer.json と chat_template だけを使い、Mac と GPU で同じトークン列を作る。"""

    def __init__(self, tok: Tokenizer, template: str, special: dict, chat_kwargs: dict | None = None,
                 reply_prefix: str = ""):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)

        def fail(msg):
            raise jinja2.TemplateError(msg)

        env.globals["raise_exception"] = fail
        # 実行日によって入力が変わらないよう、日付を固定する。
        env.globals["strftime_now"] = datetime(2026, 12, 31).strftime
        self.tok, self.special, self.chat_kwargs = tok, special, chat_kwargs or {}
        self.template, self.reply_prefix = env.from_string(template), reply_prefix
        self.count = lru_cache(maxsize=200_000)(lambda s: len(self.encode(s)))
        self.overhead = lru_cache(maxsize=256)(
            lambda adapter, guides: len(self.encode(self.render(_content(adapter, guides, "", "")))))

    @classmethod
    def load(cls, path: Path, chat_kwargs: dict | None = None, reply_prefix: str = "") -> ChatTokenizer:
        path = Path(path)
        cfg = json.loads((path / "tokenizer_config.json").read_text())
        special = {k: (v["content"] if isinstance(v, dict) else v) for k, v in cfg.items()
                   if k in ("bos_token", "eos_token", "pad_token", "unk_token") and v}
        tpl = path / "chat_template.jinja"
        template = tpl.read_text() if tpl.exists() else cfg["chat_template"]
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()
        return cls(tok, template, special, chat_kwargs, reply_prefix)

    def encode(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False).ids

    def render(self, content: str) -> str:
        return self.template.render(messages=[{"role": "user", "content": content}],
                                    add_generation_prompt=True, **self.special, **self.chat_kwargs) + self.reply_prefix


@dataclass(frozen=True)
class Prompt:
    unit: Unit
    text: str
    token_ids: list[int] = field(repr=False)
    max_tokens: int
    n_history: int
    masked_src: str
    saved: list[str]

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)


def guidelines(u: Unit) -> tuple[str, str]:
    common, own = _guidelines(u)
    return common, f"{own}\n{FIXES[u.fix.partition(':')[0]]}".lstrip("\n") if u.fix else own


def _guidelines(u: Unit) -> tuple[str, str]:
    """(全単位で共通の指示, この単位だけの指示)。共通部分と履歴を先頭に置き prefix cache を効かせる。"""
    common = GUIDE["common"].strip()
    if u.kind == "tool_task":
        return GUIDE["tool_task"].strip(), ""  # 書き言葉なので会話用の指示は付けない
    if u.kind == "backchannel":
        return common, GUIDE["backchannel"].strip().format(
            kind=u.bc_kind, meaning=GUIDE["backchannel_meaning"][u.bc_kind])
    g = [GUIDE[u.speaker]]
    if u.continues:
        g.append(GUIDE["continuation"])
    if u.boundary in ("clause", "phrase"):
        g.append(GUIDE[u.boundary])
    if u.was_cut:
        g.append(GUIDE["cut"])
    return common, "\n".join(g)


def _pair(h: tuple[str, str, str]) -> str:
    who = "User" if h[0] == "user" else "Josie"
    return f"{who}: {h[1]}\n=> {h[2]}\n"


def _content(adapter: str, guides: tuple[str, str], context: str, src: str) -> str:
    guide = guides[0]
    if context:
        guide += "\n- Context already translated (reference only, do not output it again):\n" + context.rstrip("\n")
    guide = f"{guide}\n{guides[1]}".rstrip("\n")
    if adapter == "lumen":
        return f"Please translate the following text into Japanese.\n#guidelines\n{guide}\n#src_text\n{src}"
    if adapter == "qingqiu":
        return ("Translate the following English text into Japanese. Strictly follow the instruction below. "
                f"Output only the translation.\n\ninstruction:\n{guide}\n\ntext:\n{src}")
    if adapter == "gemma":
        return (f"Translate the following English text into Japanese. Follow the guidelines.\n\n"
                f"Guidelines:\n{guide}\n\nSource text:\n{src}")
    raise ValueError(f"未知の adapter: {adapter}")


def output_budget(n_src: int) -> int:
    return max(64, 3 * n_src + 32)


def build(u: Unit, history: list[tuple[str, str, str]], tok: ChatTokenizer, *, adapter: str,
          max_context: int, max_history: int) -> Prompt:
    masked, saved = protect(u.src)
    guide = guidelines(u)
    if saved:
        guide = guide[0], f"{guide[1]}\n{GUIDE['tokens']}".lstrip("\n")
    n_src = tok.count(masked)
    out = output_budget(n_src)
    room = max_context - out - tok.overhead(adapter, guide) - n_src - 32
    if room < 0:
        raise TooLong(u.unit_id)
    keep: list[str] = []
    # 直近 max_history 件以上を残し、max_history 件単位で古い方を捨てる。
    start = max(0, len(history) // max_history - 1) * max_history if max_history else len(history)
    for h in reversed(history[start:]):
        p = _pair(h)
        room -= tok.count(p) + 1
        if room < 0:
            break
        keep.insert(0, p)
    while True:
        text = tok.render(_content(adapter, guide, "".join(keep), masked))
        ids = tok.encode(text)
        if len(ids) + out <= max_context:
            return Prompt(u, text, ids, out, len(keep), masked, saved)
        if not keep:
            raise TooLong(u.unit_id)
        keep.pop(0)
