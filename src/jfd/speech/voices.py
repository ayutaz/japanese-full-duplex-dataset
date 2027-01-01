"""声の選定。説明文から作った候補のうち、性別と高さが合い、互いに似ていないものを 1 つずつ選ぶ。"""

from __future__ import annotations

import tomllib
from importlib.resources import files

import numpy as np

# 原典のユーザー声の高さ（Hz、2027-01-01 に各 3 会話の冒頭 45 秒で測った中央値）。
# 低い 14 種（102〜156）と高い 15 種（162〜237）に分かれる。
SOURCE_F0 = {f"speaker:{k}": v for k, v in {
    "Preston": 109, "Russell": 114, "Reuben": 115, "Micah": 118, "Spencer": 124, "Sterling": 130, "Miles": 133,
    "Easton": 134, "Trevor": 134, "Alfie": 136, "Toby": 138, "Hugh": 139, "Teddy": 140, "Edwin": 143,
    "Juniper": 165, "Maeve": 173, "Delia": 176, "Hadley": 177, "Brooklyn": 177, "Harper": 183, "Tilly": 187,
    "Bryony": 190, "Freya": 191, "Zoey": 192, "Marlowe": 193, "Imogen": 193, "Elodie-Rose": 197, "Lottie": 217,
    "Pippa": 223}.items()}
LOW_BELOW = 160


def table() -> dict[str, dict]:
    return tomllib.loads((files("jfd") / "data" / "voices.toml").read_text(encoding="utf-8"))


def fits(c: dict) -> bool:
    """説明文の性別と、性別判定・声の高さが合うか。"""
    if c["voice"].startswith("uM"):
        return c["male"] > 0.9 and c["f0"] < 175
    return c["male"] < 0.1 and 160 < c["f0"] < 290


def choose(cands: list[dict], names: list[str], assistant: np.ndarray,
           fixed: dict[str, dict] | None = None) -> tuple[dict[str, dict], list[str]]:
    """fixed の声は変えず、残りを選ぶ。最も似た相手（助手の声を含む）との類似度が下がるように、1 つずつ入れ替える。"""
    fixed = fixed or {}
    pool = {n: [fixed[n]] if n in fixed else [c for c in cands if c["voice"] == n and fits(c)] for n in names}
    got = {n: p[0] for n, p in pool.items() if p}
    near = lambda c, n: max([float(c["emb"] @ assistant), *(float(c["emb"] @ o["emb"])  # noqa: E731
                                                             for m, o in got.items() if m != n)])
    for _ in range(50):
        changed = False
        for n in got:
            b = min(pool[n], key=lambda c: near(c, n))  # noqa: B023
            if near(b, n) < near(got[n], n) - 1e-4:
                got[n], changed = b, True
        if not changed:
            break
    return got, [n for n in names if n not in got]


def mapping(f0: dict[str, float], source: dict[str, float] = SOURCE_F0) -> dict[str, str]:
    """原典の声 → 日本語の声。低い声どうし・高い声どうしで、高さの順に対応させる。"""
    out = {}
    for sex, low in (("uM", True), ("uF", False)):
        src = sorted((s for s, v in source.items() if (v < LOW_BELOW) == low), key=lambda s: (source[s], s))
        ours = sorted((n for n in f0 if n.startswith(sex)), key=lambda n: (f0[n], n))
        out.update(zip(src, ours, strict=True))
    return out
