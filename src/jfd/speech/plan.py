"""発話を読み上げ単位に分ける。原典の発話の途中にある長い無音（検索待ち、静粛の依頼中など）を日本語でも保つ。"""

from __future__ import annotations

import re
import zlib

LONG_PAUSE = 1.5  # 秒。原典では、ふつうの文間の無音は 99.9% が 1 秒未満
_EN_END = re.compile(r"[.!?…][\"'”’)]*$")
_JA_END = re.compile(r"[。！？!?…]+[」』）)”]*")
_JA_COMMA = re.compile(r"[、，：；:;]+")
_STEPS = ((1, 1, 0.0), (1, 2, 1.0), (2, 1, 1.0), (2, 2, 2.0), (1, 3, 2.0), (3, 1, 2.0))
_BRACKETS = str.maketrans("[]<>", "「」＜＞")  # TTS が指示タグと解釈する記号。文字位置は変えない


def spoken(text: str) -> str:
    return text.translate(_BRACKETS)


def _ends(pattern: re.Pattern, text: str) -> list[int]:
    return [m.end() for m in pattern.finditer(text) if text[m.end():].strip() and text[: m.end()].strip()]


def _sentences(text: str) -> list[int]:
    """各文の終わりの位置（最後は必ず文末）。"""
    return [*_ends(_JA_END, text), len(text)]


def _groups(en: list[int], ja: list[int]) -> list[tuple[int, int]]:
    """長さで文を対応付け、対応のまとまりごとに (英語の終わり, 日本語の終わり) の文番号を返す。"""
    r = ja[-1] / max(1, en[-1])
    n, m = len(en), len(ja)
    size = lambda e, i, j: e[j - 1] - (e[i - 1] if i else 0)  # noqa: E731
    best: dict[tuple[int, int], tuple[float, tuple[int, int] | None]] = {(0, 0): (0.0, None)}
    for i in range(n + 1):
        for j in range(m + 1):
            if (i, j) not in best:
                continue
            for di, dj, pen in _STEPS:
                a, b = i + di, j + dj
                if a > n or b > m:
                    continue
                x, y = r * size(en, i, a), size(ja, j, b)
                c = best[i, j][0] + pen + (x - y) ** 2 / (x + y + 10)
                if (a, b) not in best or c < best[a, b][0]:
                    best[a, b] = (c, (i, j))
    if (n, m) not in best:
        return [(n, m)]
    out, k = [], (n, m)
    while k != (0, 0):
        out.append(k)
        k = best[k][1]
    return out[::-1]


def _pauses(words: list[dict]) -> list[tuple[int, float]]:
    """(直前までの語数, 秒)"""
    return [(i + 1, b["start_sec"] - a["end_sec"]) for i, (a, b) in enumerate(zip(words, words[1:], strict=False))
            if b["start_sec"] - a["end_sec"] > LONG_PAUSE]


def _cut_points(words: list[dict], ja: str, pauses: list[int]) -> list[tuple[int | None, bool]]:
    """各無音に対応する日本語の位置と、文の対応がそのまま取れたか。"""
    pos, ends = [], []
    total = 0
    for i, w in enumerate(words):
        total += len(w["text"]) + 1
        pos.append(total)
        if _EN_END.search(w["text"]) or i == len(words) - 1:
            ends.append((i + 1, total))
    en, sent = [e for _, e in ends], _sentences(ja)
    same = len(en) == len(sent)
    groups = [(i + 1, i + 1) for i in range(len(en))] if same else _groups(en, sent)
    marks = sorted({*_ends(_JA_COMMA, ja), *sent[:-1]})
    at_end = {n: k + 1 for k, (n, _) in enumerate(ends)}
    out: list[tuple[int | None, bool]] = []
    for n in pauses:
        k = at_end.get(n)
        hit = next((j for i, j in groups if i == k), None)
        if hit is not None and hit < len(sent):
            out.append((sent[hit - 1], same))
            continue
        x = pos[n - 1]
        e0 = j0 = 0
        for i, j in groups:
            if en[i - 1] >= x:
                break
            e0, j0 = en[i - 1], sent[j - 1]
        e1, j1 = en[i - 1], sent[j - 1]
        target = j0 + (j1 - j0) * (x - e0) / max(1, e1 - e0)
        inside = [q for q in marks if j0 < q < j1] or marks
        out.append((min(inside, key=lambda q: abs(q - target)) if inside else None, False))
    return out


def chunks(turn: dict) -> tuple[list[dict], list[str]]:
    """発話を長い無音で区切る。区切りをつなぐと必ず元の訳文に戻る。"""
    ja, words = turn["text_ja"], turn["words"]
    pauses = _pauses(words)
    flags, gaps = set(), {}
    for (_, sec), (p, exact) in zip(pauses, _cut_points(words, ja, [n for n, _ in pauses]) if pauses else [],
                                    strict=True):
        if p is None:
            flags.add("pause_dropped")
            continue
        gaps[p] = gaps.get(p, 0.0) + sec
        if not exact:
            flags.add("pause_estimated")
    edges = [0, *sorted(gaps), len(ja)]
    out = [{"text": ja[a:b], "char_start": a, "gap_before": gaps.get(a, 0.0)}
           for a, b in zip(edges, edges[1:], strict=False)]
    return out, sorted(flags)


def utterances(conv: dict, voices: dict[str, str]) -> list[dict]:
    """会話の読み上げ単位。相づちは別の単位にする。seed は ID から決まる。"""
    out = []

    def add(owner: str, n: int, kind: str, role: str, text: str, **kw):
        uid = f"{owner}#{n}"
        out.append({"utt_id": uid, "conversation_id": conv["conversation_id"], "owner_id": owner, "kind": kind,
                    "role": role, "voice": "assistant" if role == "assistant" else voices[conv["voice_user"]],
                    "text": text, "seed": zlib.crc32(uid.encode()) % 2**31, **kw})

    for t in conv["turns"]:
        for i, c in enumerate(chunks(t)[0]):
            add(t["turn_id"], i, "turn", t["speaker"], c["text"], char_start=c["char_start"],
                gap_before=c["gap_before"])
    for e in conv["events"]:
        if e["type"] == "backchannel":
            add(e["event_id"], 0, "backchannel", "assistant", e["text_ja"], char_start=0, gap_before=0.0)
    return out
