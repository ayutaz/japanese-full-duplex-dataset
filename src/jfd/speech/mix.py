"""音声の端の無音を除き、音量をそろえ、2 チャンネル（左: 助手、右: ユーザー）に置く。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

TARGET_DB = -23.0
PEAK_DB = -1.0
CHANNEL = {"assistant": 0, "user": 1}


def _frames(a: np.ndarray, sr: int) -> np.ndarray:
    n = min(max(1, sr // 50), len(a))
    m = len(a) // n
    return np.sqrt(np.mean(a[: n * m].reshape(m, n) ** 2, axis=1))


def trim(a: np.ndarray, sr: int, pad: float = 0.05, floor: float = 0.01) -> np.ndarray:
    k = np.flatnonzero(np.abs(a) > floor * max(1e-9, np.abs(a).max()) * 2)
    if not len(k):
        return a
    p = int(pad * sr)
    return a[max(0, k[0] - p): k[-1] + 1 + p]


def level(a: np.ndarray, sr: int) -> np.ndarray:
    """声が出ている区間の大きさを TARGET_DB にそろえる。ピークは PEAK_DB を超えない。"""
    f = _frames(a, sr)
    active = f[f > 0.1 * f.max()] if f.max() > 0 else f
    rms = float(np.sqrt(np.mean(active**2)))
    if rms == 0:
        return a
    gain = min(10 ** (TARGET_DB / 20) / rms, 10 ** (PEAK_DB / 20) / float(np.abs(a).max()))
    return a * gain


def fade(a: np.ndarray, sr: int, sec: float = 0.005) -> np.ndarray:
    n = min(int(sec * sr), len(a) // 2)
    if n:
        a = a.copy()
        r = np.linspace(0, 1, n, endpoint=False, dtype=a.dtype)
        a[:n] *= r
        a[-n:] *= r[::-1]
    return a


def pieces(a: np.ndarray, sr: int, limit: float = 28.0) -> list[np.ndarray]:
    """認識器の上限（30 秒）に収まるよう、後ろ 3 割の区間で一番静かな所で切る。"""
    n = int(limit * sr)
    out = []
    while len(a) > n:
        lo = int(0.7 * n)
        f = _frames(a[lo:n], sr)
        cut = lo + int(np.argmin(f) + 0.5) * max(1, sr // 50) + sr // 100
        out.append(a[:cut])
        a = a[cut:]
    return [*out, a]


def render(items: list[dict], load: Callable[[str], np.ndarray], duration: float, sr: int) -> np.ndarray:
    parts = [(x, load(x["utt_id"]), round(x["start"] * sr)) for x in items]
    n = max([round(duration * sr), *(i + len(a) for _, a, i in parts)])
    out = np.zeros((n, 2), np.float32)
    for x, a, i in parts:
        out[i: i + len(a), CHANNEL[x["channel"]]] += a
    return out
