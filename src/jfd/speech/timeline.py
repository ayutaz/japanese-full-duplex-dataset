"""生成した音声の長さから、日本語の会話の時刻を決める。発話の間・割り込みの重なり・長い無音は原典に合わせる。"""

from __future__ import annotations

from jfd.speech.reading import time_at

MAX_OVERLAP = 0.5  # 割り込みの重なりは、切られた音声の長さの半分まで
SAME_SPEAKER_GAP = 0.1
BACKCHANNEL_DELAY = (0.05, 0.30)  # 原典: 直前の語の 0.09〜0.29 秒後（5〜95%）


def _timers(conv: dict) -> dict[str, tuple[str, float]]:
    """{時間が来て話し始める助手の発話: (静粛の直前の発話, その終わりからの秒数)}"""
    out = {}
    for e in conv["events"]:
        if e["type"] != "quiet" or not e.get("requested_seconds"):
            continue
        before = [t for t in conv["turns"] if t["source_end_sec"] <= e["source_start_sec"] + 0.5]
        after = [t for t in conv["turns"] if t["speaker"] == "assistant"
                 and t["source_start_sec"] >= e["source_end_sec"] - 1]
        if before and after:
            a, b = after[0], before[-1]
            out[a["turn_id"]] = (b["turn_id"], a["source_start_sec"] - b["source_end_sec"])
    return out


def anchors(conv: dict, utts: list[dict], spans: dict[str, list[dict]]) -> dict[str, tuple[str, float]]:
    """相づちが聞いた範囲（日本語の文字位置）を、読み上げ単位の中の時刻に直す。"""
    chunks: dict[str, list[dict]] = {}
    for u in utts:
        if u["kind"] == "turn":
            chunks.setdefault(u["owner_id"], []).append(u)
    out = {}
    for e in conv["events"]:
        if e["type"] == "backchannel":
            n = e["anchor_end_char_ja"]
            c = [u for u in chunks[e["anchor_turn_id"]] if u["char_start"] < n][-1]
            out[f"{e['event_id']}#0"] = (c["utt_id"], time_at(spans[c["utt_id"]], n - c["char_start"]))
    return out


def place(conv: dict, utts: list[dict], durations: dict[str, float],
          anchors: dict[str, tuple[str, float]]) -> dict:
    """anchors: {相づちの utt_id: (相手の utt_id, 聞こえた語の終わりの秒)}"""
    by_owner: dict[str, list[dict]] = {}
    for u in utts:
        by_owner.setdefault(u["owner_id"], []).append(u)
    bcs: dict[str, list[tuple[float, str]]] = {}
    for uid, (target, sec) in anchors.items():
        bcs.setdefault(target, []).append((sec, uid))
    source = {f"{e['event_id']}#0": e for e in conv["events"] if e["type"] == "backchannel"}
    turns = {t["turn_id"]: t for t in conv["turns"]}
    timers, items, flags = _timers(conv), [], set()
    last = {"user": -SAME_SPEAKER_GAP, "assistant": -SAME_SPEAKER_GAP}
    ends: dict[str, float] = {}

    def put(uid: str, channel: str, start: float) -> dict:
        start = max(start, last[channel] + SAME_SPEAKER_GAP, 0.0)
        x = {"utt_id": uid, "channel": channel, "start": start, "end": start + durations[uid]}
        last[channel] = x["end"]
        items.append(x)
        return x

    prev, done = None, {"start": 0.0, "end": 0.0}  # done: 直前に置いた発話の音声
    for t in conv["turns"]:
        tid, who = t["turn_id"], t["speaker"]
        if prev is None:
            start = t["source_start_sec"]
        else:
            gap = t["source_start_sec"] - prev["source_end_sec"]
            start = done["end"] + max(gap, -MAX_OVERLAP * (done["end"] - done["start"]))
        if tid in timers:
            ref, sec = timers[tid]
            start = ends[ref] + sec
            if start < done["end"] + SAME_SPEAKER_GAP:
                start = done["end"] + max(SAME_SPEAKER_GAP, t["source_start_sec"] - prev["source_end_sec"])
                flags.add("timer_overrun")
        for u in by_owner[tid]:
            x = put(u["utt_id"], who, start + u["gap_before"])
            start, done = x["end"], x
            for sec, uid in sorted(bcs.get(u["utt_id"], [])):
                e = source[uid]
                words = [w["end_sec"] for w in turns[tid]["words"] if w["end_sec"] <= e["source_start_sec"] + 0.01]
                lag = e["source_start_sec"] - words[-1] if words else 0.2
                lo, hi = BACKCHANNEL_DELAY
                put(uid, "assistant", x["start"] + sec + min(hi, max(lo, lag)))
        ends[tid] = done["end"]
        prev = t
    return {"items": items, "duration": max(x["end"] for x in items), "flags": sorted(flags)}
