"""原典 details.json を会話・発話・イベントに正規化する。

原典の実測に基づく注意点:
- イベントの user_turn / assistant_turn は待機中雑談が挟まるとずれるため、時刻と本文で対応付ける。
- 相づちは events だけにあり turns には無い。
- 待機中雑談の最後の返答とツールの回答は同じターンに連結されている。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path


class SourceError(ValueError):
    """原典の対応関係が確定できない。推測で補わない。"""


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _words(ws: list[dict]) -> list[dict]:
    return [{"text": w["text"], "start_sec": w["start"], "end_sec": w["end"]} for w in ws]


def _one(hits: list, what: str):
    if len(hits) != 1:
        raise SourceError(f"{what}: 候補が {len(hits)} 件")
    return hits[0]


def normalize(raw: dict, revision: str) -> dict:
    cid = raw["id"]
    turns = []
    for i, t in enumerate(raw["turns"]):
        text, planned = squash(t["text"]), squash(t["full_text"])
        if not text:
            raise SourceError(f"{cid} turn {i}: 空の発話")
        turns.append({
            "turn_id": f"{cid}:t{i:03d}", "index": i, "speaker": t["speaker"], "text_en": text,
            "planned_text_en": planned, "was_cut": text != planned,
            "cut_mid_word": bool(t.get("cut_mid_word")),
            "source_start_sec": t["start"], "source_end_sec": t["end"], "words": _words(t["words"]),
        })
    tool_turns: dict[str, list[dict]] = {}
    for t, r in zip(turns, raw["turns"], strict=True):
        if r.get("rag"):
            tool_turns.setdefault(r["rag"]["tool_call_id"], []).append(t)

    events = []
    for i, e in enumerate(raw["events"]):
        eid = f"{cid}:e{i:03d}"
        events.append(_event(e, eid, turns, tool_turns, raw["events"]))
    return {
        "conversation_id": cid, "source_id": raw["source_id"], "source_revision": revision,
        "scenario": raw["scenario"], "duration_sec": raw["duration"],
        "voice_user": raw["voices"]["user"], "voice_assistant": raw["voices"]["assistant"],
        "turns": turns, "events": events,
    }


def _event(e: dict, eid: str, turns: list[dict], tool_turns: dict, raw_events: list[dict]) -> dict:
    kind = e["type"]
    out = {
        "event_id": eid, "type": kind, "kind": e.get("kind"), "text_en": None, "anchor_turn_id": None,
        "related_turn_ids": [], "heard_text_en": None, "anchor_end_char_en": None,
        "source_start_sec": e.get("start"), "source_end_sec": e.get("end"), "words": [],
        "is_error": False, "requested_seconds": None, "tool_task_en": None,
    }
    users = [t for t in turns if t["speaker"] == "user"]
    if kind == "backchannel":
        heard = squash(e["heard_text"])
        t = _one([t for t in users if t["source_start_sec"] <= e["start"] <= t["source_end_sec"]
                  and t["text_en"].startswith(heard)], eid)
        out |= {"text_en": squash(e["text"]), "anchor_turn_id": t["turn_id"], "heard_text_en": heard,
                "anchor_end_char_en": len(heard), "words": _words(e["words"])}
    elif kind == "barge_in":
        played = squash(e["played_text"])
        t = _one([t for t in turns if t["speaker"] == "assistant" and t["text_en"] == played
                  and abs(t["source_end_sec"] - e["assistant_stop"]) < 0.05], eid)
        nxt = turns[t["index"] + 1 : t["index"] + 2]
        out |= {"anchor_turn_id": t["turn_id"], "related_turn_ids": [n["turn_id"] for n in nxt],
                "heard_text_en": squash(e["heard_text"]), "source_start_sec": e["onset"],
                "source_end_sec": e["assistant_stop"]}
    elif kind == "retrieval":
        ts = tool_turns.get(e["tool_call_id"], [])
        if not ts:
            raise SourceError(f"{eid}: ツールに対応するターンがない")
        out |= {"type": "tool_call", "kind": e["retrieval_mode"], "anchor_turn_id": ts[0]["turn_id"],
                "related_turn_ids": [t["turn_id"] for t in ts[1:]], "is_error": bool(e.get("tool_error")),
                "source_start_sec": e["trigger_time"], "source_end_sec": e["reference_ready_time"],
                "tool_task_en": e.get("coding_task")}
    elif kind == "small_talk":
        lead = _one([r for r in raw_events if r["type"] == "retrieval"
                     and r["assistant_turn"] == e["assistant_turn"]], eid)
        ts = tool_turns[lead["tool_call_id"]]
        inside = turns[ts[0]["index"] + 1 : ts[-1]["index"] + 1]
        said = [squash(x[k]) for x in e["exchanges"] for k in ("user", "josie")]
        if len(inside) != len(said) or not all(
            s in t["planned_text_en"] for s, t in zip(said, inside, strict=True)
        ):
            raise SourceError(f"{eid}: 雑談とターンが一致しない")
        out |= {"anchor_turn_id": ts[0]["turn_id"], "related_turn_ids": [t["turn_id"] for t in inside]}
    elif kind == "quiet":
        req = _one([t for t in users if t["text_en"] == squash(e["request"])], eid)
        rel = []
        if e["release"]:
            rel = [_one([t for t in users if t["index"] > req["index"]
                         and squash(e["release"]) in t["text_en"]], f"{eid} release")]
        out |= {"anchor_turn_id": req["turn_id"], "related_turn_ids": [t["turn_id"] for t in rel],
                "requested_seconds": e["requested_seconds"]}
    else:
        raise SourceError(f"{eid}: 未知のイベント {kind}")
    return out


def iter_folder(folder: Path, revision: str) -> Iterator[dict]:
    raw = json.loads((folder / "details.json").read_text(encoding="utf-8"))
    for cid in sorted(raw):
        yield normalize(raw[cid], revision)


def summary(c: dict) -> dict:
    """分割と集計に使う、本文を含まない会話メタデータ。"""
    n = lambda t: sum(e["type"] == t for e in c["events"])  # noqa: E731
    return {
        "conversation_id": c["conversation_id"], "duration_sec": c["duration_sec"], "n_turns": len(c["turns"]),
        "n_backchannel": n("backchannel"), "n_barge_in": n("barge_in"), "n_tool_call": n("tool_call"),
        "n_tool_error": sum(e["is_error"] for e in c["events"]), "n_quiet": n("quiet"),
        "n_small_talk": n("small_talk"),
        "chars_user": sum(len(t["text_en"]) for t in c["turns"] if t["speaker"] == "user"),
        "chars_assistant": sum(len(t["text_en"]) for t in c["turns"] if t["speaker"] == "assistant"),
    }
