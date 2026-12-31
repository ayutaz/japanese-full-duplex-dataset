"""英日の数値対応の検査。誤検知を避けるため「原文の数が訳に無い」だけを報告する。"""

from __future__ import annotations

import re
import unicodedata

_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: (i + 2) * 10 for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALE = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_EN = re.compile(
    r"(?P<digits>\d[\d,]*(?:\.\d+)?)(?:\s?(?P<scale>thousand|million|billion|trillion|k)\b)?"
    r"|(?P<word>\b(?:" + "|".join([*_ONES, *_TENS, *_SCALE]) + r")\b)", re.I)
_KD = {c: i for i, c in enumerate("〇一二三四五六七八九")}
_KU = {"十": 10, "百": 100, "千": 1000}
_KM = {"万": 10**4, "億": 10**8, "兆": 10**12}


def _word_numbers(words: list[str]) -> list[int]:
    """連続する数詞を数値の列に分ける。'five six seven' は 3 つの数とみなす。"""
    out: list[int] = []
    total = cur = 0
    last = ""
    for w in words:
        if w in _SCALE:
            s = _SCALE[w]
            if s == 100:
                cur = (cur or 1) * 100
            else:
                total += (cur or 1) * s
                cur = 0
            last = "scale"
            continue
        v = _ONES.get(w, _TENS.get(w, 0))
        joins = not last or last == "scale" or (last == "tens" and 0 < v < 10)
        if not joins:
            out.append(total + cur)
            total = cur = 0
        cur += v
        last = "tens" if w in _TENS else "ones"
    if last:
        out.append(total + cur)
    return out


def english_numbers(text: str) -> list[list[float]]:
    """各要素は同じ箇所の数。年の読み（nineteen eighty-four）は [19, 84] のように隣接する。"""
    groups: list[list[float]] = []
    run: list[str] = []
    end = 0

    def flush():
        if run:
            groups.append([float(v) for v in _word_numbers(run)])
            run.clear()

    for m in _EN.finditer(text):
        gap = text[end:m.start()].lower()
        if run and not re.fullmatch(r"[\s-]*(?:and\s+)?", gap):
            flush()
        end = m.end()
        if m["word"]:
            run.append(m["word"].lower())
            continue
        flush()
        v = float(m["digits"].replace(",", ""))
        scale = (m["scale"] or "").lower()
        groups.append([v * (1000 if scale == "k" else _SCALE.get(scale, 1))])
    flush()
    return groups


def japanese_numbers(text: str) -> set[float]:
    s = unicodedata.normalize("NFKC", text)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    out: set[float] = set()
    for m in re.finditer(r"[\d.〇一二三四五六七八九十百千万億兆]+", s):
        for v in _parse_ja(m.group()):
            out.add(v)
            if s[m.end():m.end() + 1] == "割":
                out.add(v * 10)
        if re.match(r"時半", s[m.end():]):
            out.add(30.0)
    return out


def _parse_ja(tok: str) -> list[float]:
    if re.fullmatch(r"[〇一二三四五六七八九]{2,}", tok):
        return [float("".join(str(_KD[c]) for c in tok))]
    total = section = 0.0
    num: float | None = None
    for p in re.findall(r"\d+(?:\.\d+)?|[〇一二三四五六七八九十百千万億兆]", tok):
        if p in _KM:
            total += (section + (num or 0) or 1) * _KM[p]
            section, num = 0.0, None
        elif p in _KU:
            section += (1 if num is None else num) * _KU[p]
            num = None
        else:
            num = float(_KD[p]) if p in _KD else float(p)
    return [total + section + (num or 0)]


def missing_numbers(en: str, ja: str) -> list[float]:
    """数字表記の数は常に、数詞は 10 以上だけを検査する（one of them 等の誤検知を避ける）。"""
    have = japanese_numbers(ja)
    has_digit = {float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", en)}
    miss: list[float] = []
    for g in english_numbers(en):
        if len(g) == 2 and all(10 <= v < 100 for v in g) and g[0] * 100 + g[1] in have:
            continue
        for v in g:
            if v not in have and (v >= 10 or v in has_digit):
                miss.append(int(v) if v == int(v) else v)
    return miss
