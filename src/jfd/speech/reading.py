"""読みの検査（書き起こしとの比較）と、語の時刻を訳文の文字位置へ戻す処理。"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable

import numpy as np

MAX_RATE = 0.12  # かな 1 文字あたりの誤り
MIN_ERRORS = 1  # 短い発話では 1 文字の差を許す（3 文字以下の相づちは許さない）
RATIO = (0.8, 1.25)  # 書き起こしの長さ / 本来の長さ。外れたら抜けや繰り返しを疑う

VOICE_SEC, VOICE_SIM = 4.0, 0.85  # 試作 3,661 発話の 5% 点は 0.92。外れは不安定な声 1 つの 4 件だけだった
_ENGLISH = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[ .'’&/_-]+[A-Za-z][A-Za-z0-9]*)*")
_MARK = "ヴォヴォ"  # 英単語の代わりに置く語。続く助詞の読み（は→ワ など）を保つため、かな変換の前に入れる


def norm(kana: str) -> str:
    return re.sub(r"[^ァ-ヴー]", "", kana.translate(str.maketrans("ヲヅヂ", "オズジ")))


def kana(text: str) -> str:
    import pyopenjtalk  # GPU サーバーの `speech` グループだけに入っている

    return pyopenjtalk.g2p("".join(text.split()), kana=True)


def check(job: tuple[str, dict[str, str]]) -> dict:
    """(読み上げた文, {認識器: 書き起こし}) を判定する。kana-whisper は最初からかなで書き起こす。"""
    text, hyp = job
    return judge(expected(text, kana), [norm(kana(hyp["lv3"])), norm(hyp["kana"])])


def expected(text: str, kana: Callable[[str], str]) -> list[str | tuple[int, int]]:
    """期待する読み。英単語は綴りから読みを決められないので、読みの長さの範囲 (最短, 最長) だけを残す。"""
    runs = [len(re.findall("[A-Za-z]", m)) for m in _ENGLISH.findall(text)]
    parts = norm(kana(_ENGLISH.sub(_MARK, text))).split(_MARK)
    if len(parts) != len(runs) + 1:
        return [norm(kana(text))]
    out: list[str | tuple[int, int]] = [parts[0]]
    for n, p in zip(runs, parts[1:], strict=True):
        out += [(math.ceil(0.35 * n), 3 * n + 2), p]
    return [x for x in out if x]


def errors(ref: str | list[str | tuple[int, int]], hyp: str) -> int:
    """編集距離。ref の (最短, 最長) は、その範囲の長さなら何にでも一致する。"""
    h = np.array([ord(c) for c in hyp], np.int64)
    at = np.arange(len(h) + 1)
    row = at.astype(float)
    for part in [ref] if isinstance(ref, str) else ref:
        if isinstance(part, tuple):
            lo, hi = part
            k = at[:, None] - at[None, :]  # 読まれた文字数
            cost = np.where(k < 0, np.inf, np.maximum(0, np.maximum(lo - k, k - hi)))
            row = (row[None, :] + cost).min(axis=1)
            continue
        for c in part:
            cur = row + 1
            cur[1:] = np.minimum(cur[1:], row[:-1] + (h != ord(c)))
            row = np.minimum.accumulate(cur - at) + at
    return int(row[-1])


def judge(ref: str | list[str | tuple[int, int]], hyps: list[str]) -> dict:
    """認識器は互いに違う間違え方をするので、一番合ったものを採る。どれとも合わなければ音声の誤りを疑う。"""
    ref = [ref] if isinstance(ref, str) else ref
    err, hyp = min(((errors(ref, h), h) for h in hyps), key=lambda x: x[0])
    n = sum(len(p) for p in ref if isinstance(p, str))
    lo, hi = (n + sum(p[k] for p in ref if isinstance(p, tuple)) for k in (0, 1))
    m = max(1, n)
    ratio = len(hyp) / max(1, min(hi, max(lo, len(hyp))))
    full = RATIO[0] <= ratio <= RATIO[1] or lo - 2 <= len(hyp) <= hi + 2
    ok = full and err <= max(MIN_ERRORS if n > 3 else 0, MAX_RATE * m)
    return {"ok": bool(ok), "err": err, "n": n, "ratio": round(ratio, 3)}


def with_voice(r: dict, sec: float, sim: float | None) -> dict:
    """読みの判定に、固定した声との近さを加える。短い音声では声を見分けられないので判定しない。"""
    voice_ok = sim is None or sec < VOICE_SEC or sim >= VOICE_SIM
    return {**r, "ok": r["ok"] and voice_ok, "reading_ok": r["ok"], "voice_ok": voice_ok, "voice": sim}


def flags(r: dict) -> list[str]:
    if r["ok"]:
        return []
    return [name for key, name in (("reading_ok", "reading_needs_review"), ("voice_ok", "voice_needs_review"))
            if not r.get(key, key == "voice_ok")]


def best(takes: list[dict]) -> dict:
    return min(takes, key=lambda t: (not t["ok"], t["err"] / max(1, t["n"]), t["attempt"]))


def _stream(text: str) -> list[tuple[str, int]]:
    """時刻付けモデルと同じ規則（NFKC、文字と数字だけを残す）で、残る文字と元の位置を返す。"""
    return [(c, i) for i, ch in enumerate(text) for c in unicodedata.normalize("NFKC", ch)
            if c == "'" or unicodedata.category(c)[0] in "LN"]


def spans(text: str, words: list[dict]) -> list[dict]:
    """語を順に訳文の中で探し、文字位置を付ける。"""
    stream = _stream(text)
    joined, out, pos = "".join(c for c, _ in stream), [], 0
    for w in words:
        key = "".join(c for c, _ in _stream(w["text"]))
        i = joined.find(key, pos) if key else -1
        if i < 0:
            raise ValueError("時刻付けの語が訳文に見つかりません")
        pos = i + len(key)
        out.append({**w, "char_start": stream[i][1], "char_end": stream[pos - 1][1] + 1})
    return out


def time_at(spans_: list[dict], char: int) -> float:
    """text[:char] を聞き終える時刻。"""
    heard = [w["end"] for w in spans_ if w["char_start"] < char]
    return heard[-1] if heard else spans_[0]["start"]
