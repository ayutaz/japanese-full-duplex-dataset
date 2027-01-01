"""会話を翻訳単位に分ける。相づちの位置で発話を区切り、聞こえた範囲を構造として保つ。"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Unit:
    unit_id: str
    conversation_id: str
    kind: str  # turn | backchannel | tool_task
    speaker: str
    anchor_turn_id: str
    src: str
    boundary: str = "end"  # この単位の直後: end | sentence | clause | phrase | split
    continues: bool = False  # 同じ発話の続きか
    was_cut: bool = False
    bc_kind: str | None = None
    heard_en: str | None = None
    event_id: str | None = None
    fix: str = ""  # 訳し直す単位だけ: 誤りの種類（data/fixes.toml）。2 回目以降は「種類:回数」


def boundary_kind(text: str) -> str:
    t = text.rstrip("\"'”’)")
    if t.endswith((".", "!", "?", "…")):
        return "sentence"
    return "clause" if t.endswith((",", ";", ":", "-", "—", "–")) else "phrase"


def split_long(text: str, fits: Callable[[str], bool]) -> list[str]:
    """文 → 節 → 語の順に、収まる最大のまとまりへ分ける。空白で連結すると原文に戻る。"""
    if fits(text):
        return [text]
    for pat in (r"(?<=[.!?])\s", r"(?<=[,;:])\s", r"\s"):
        parts = re.split(pat, text)
        if len(parts) == 1:
            continue
        out: list[str] = []
        for p in parts:
            if out and fits(f"{out[-1]} {p}"):
                out[-1] += f" {p}"
            else:
                out.append(p)
        return [q for p in out for q in split_long(p, fits)]
    raise ValueError("これ以上分割できない語が上限を超えています")


def plan_units(conv: dict, fits: Callable[[str], bool] = lambda s: True) -> list[Unit]:
    cid = conv["conversation_id"]
    bcs: dict[str, list[dict]] = {}
    tasks: dict[str, list[dict]] = {}
    for e in conv["events"]:
        if e["type"] == "backchannel":
            bcs.setdefault(e["anchor_turn_id"], []).append(e)
        elif e["type"] == "tool_call" and e["tool_task_en"]:
            tasks.setdefault(e["anchor_turn_id"], []).append(e)

    out: list[Unit] = []
    for t in conv["turns"]:
        tid, text, pos, n = t["turn_id"], t["text_en"], 0, 0

        def add(end: int, boundary: str, t=t, tid=tid, text=text):
            nonlocal pos, n
            parts = split_long(text[pos:end].strip(), fits)
            for i, p in enumerate(parts):
                last = i == len(parts) - 1
                out.append(Unit(
                    f"{tid}#s{n}", cid, "turn", t["speaker"], tid, p,
                    boundary=boundary if last else "split", continues=n > 0,
                    was_cut=t["was_cut"] and last and boundary == "end",
                ))
                n += 1
            pos = end

        for e in sorted(bcs.get(tid, []), key=lambda e: (e["anchor_end_char_en"], e["source_start_sec"])):
            end = e["anchor_end_char_en"]
            if text[pos:end].strip():
                rest = text[end:].strip()
                add(end, boundary_kind(text[:end]) if rest else "end")
            out.append(Unit(e["event_id"], cid, "backchannel", "assistant", tid, e["text_en"],
                            bc_kind=e["kind"], heard_en=e["heard_text_en"], event_id=e["event_id"]))
        if text[pos:].strip():
            add(len(text), "end")
        for e in tasks.get(tid, []):
            out.append(Unit(f"{e['event_id']}#task", cid, "tool_task", "assistant", tid,
                            re.sub(r"\s+", " ", e["tool_task_en"]).strip(), event_id=e["event_id"]))
    return out
