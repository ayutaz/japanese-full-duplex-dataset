"""訳文の構造検査。モデルを使わず、誤検知しやすい項目は警告にとどめる。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from jfd.numbers import missing_numbers

VERSION = "4"
# 解消しなければ隔離する。
FATAL = {"empty", "truncated", "script", "chinese", "repetition", "prompt_leak", "placeholder", "multiline"}
# 再生成を試すが、残っても警告として公開データの品質フラグに載せる。
RETRY = FATAL | {"number", "length", "foreign", "cut_completed"}

_NEG_EN = re.compile(r"\b(?:not|never|nothing|nobody|none|cannot|without)\b|n['’]t\b", re.I)
_NEG_EN_IDIOM = re.compile(r"(?:why|do|did|does|is|are|was|were|wo|ca|could|would|should)n['’]t\s+(?:you|we|it|they|he|"
                           r"she|that|i)\b|can['’]t wait|not only|why not|if not", re.I)
_NEG_JA = re.compile(
    r"な[いくしかきけ]|ませ?ん|[ずぬ]|無|不|非|未|否|禁|違|別|だめ|ダメ|いや|いえ|だけ|以外|じゃん|ゼロ|嫌|難し")
_PLACE = re.compile(r"⟦\d+⟧")
_LEAK = re.compile(r"#(?:guidelines|src_text)|<\|[^|]*\|>|</?think>|^(?:翻訳|訳文|日本語訳|Translation)\s*[:：]", re.I)
_KANA = re.compile(r"[ぁ-んァ-ヶー]")
_HAN = re.compile(r"[\u3400-\u9fff]")
# 日本語の文に混ざらない文字（キリル、ヘブライ、アラビア、インド系、タイ、ハングル）と文字化け。
_FOREIGN = re.compile(r"[\u0400-\u052f\u0590-\u06ff\u0900-\u0e7f\u1100-\u11ff\u3130-\u318f\uac00-\ud7af\ufffd]")

_SENTENCE_END = re.compile(r"[.!?…][\"'”’)]*\s*$")
_SENTENCE_END_JA = re.compile(r"[。！？!?][」』）)]*\s*$")


@dataclass(frozen=True)
class CheckResult:
    flags: list[str]

    @property
    def hard(self) -> bool:
        return any(f in FATAL for f in self.flags)

    @property
    def retry(self) -> bool:
        return any(f in RETRY for f in self.flags)

    @property
    def score(self) -> tuple[int, int]:
        """小さいほど良い。"""
        return sum(f in FATAL for f in self.flags), len(self.flags)


def clean(src: str, out: str) -> str:
    s = unicodedata.normalize("NFC", out).strip()
    if len(s) > 2 and s[0] + s[-1] in ("「」", "『』", '""', "“”") and s[0] not in s[1:-1] and s[-1] not in s[1:-1]:
        if not re.match(r"[\"'“‘]", src):
            s = s[1:-1].strip()
    return s


def _is_foreign_han(c: str) -> bool:
    try:
        c.encode("cp932")
        return False
    except UnicodeEncodeError:
        return True


def has_foreign(src: str, out: str) -> bool:
    """原文にない他言語の文字や、日本語で使わない漢字（cp932 と JIS X 0213 の外）が混ざっているか。"""
    def outside_jis(c: str) -> bool:
        return _is_foreign_han(c) and not c.encode("euc_jisx0213", "ignore")

    return any(c not in src for c in _FOREIGN.findall(out) + [c for c in _HAN.findall(out) if outside_jis(c)])


def _repeats(s: str) -> bool:
    if re.search(r"([^\s…・ー\-.])\1{19,}", s):
        return True
    m = re.search(r"(.{2,30}?)\1{5,}", s)
    return bool(m) and len(m.group(0)) >= 24


def check(src: str, out: str, *, kind: str = "turn", finish_reason: str = "stop",
          was_cut: bool = False) -> CheckResult:
    if not out.strip():
        return CheckResult(["empty"])
    f: list[str] = []
    if finish_reason not in ("stop", "newline", None):
        f.append("truncated")
    if "\n" in out or finish_reason == "newline":  # 訳した後に書き続けようとした
        f.append("multiline")
    if _LEAK.search(out):
        f.append("prompt_leak")
    if sorted(_PLACE.findall(src)) != sorted(_PLACE.findall(out)):
        f.append("placeholder")
    if _repeats(out) and not _repeats(src):
        f.append("repetition")

    allowed = {w.lower() for w in re.findall(r"[A-Za-z]+", src)}
    latin = sum(len(w) for w in re.findall(r"[A-Za-z]+", out) if w.lower() not in allowed)
    han, kana = _HAN.findall(out), _KANA.findall(out)
    ja = len(han) + len(kana)
    if re.search(r"[A-Za-z]{2}", src) and (ja == 0 or ja / (ja + latin) < 0.3):
        f.append("script")
    if (not kana and len(han) >= 6) or sum(map(_is_foreign_han, han)) >= 2:
        f.append("chinese")
    if has_foreign(src, out):
        f.append("foreign")

    if was_cut and not _SENTENCE_END.search(src) and _SENTENCE_END_JA.search(out):
        f.append("cut_completed")

    limit = 12 if kind == "backchannel" else max(14, 1.2 * len(src) + 8)
    if len(out) > limit or (len(src) >= 40 and len(out) < 0.15 * len(src)):
        f.append("length")
    if kind != "backchannel":
        if missing_numbers(src, out):
            f.append("number")
        if _NEG_EN.search(_NEG_EN_IDIOM.sub(" ", src)) and not _NEG_JA.search(out):
            f.append("negation")
    return CheckResult(f)
