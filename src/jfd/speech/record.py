"""組み立てた会話の記録。時刻はすべて日本語音声の先頭からの秒。"""

from __future__ import annotations

from jfd.speech import plan


def row(conv: dict, utts: list[dict], placed: dict, spans: dict[str, list[dict]], bad: dict[str, list[str]]) -> dict:
    """bad: 作り直しても検査に通らなかった単位と、その印"""
    at = {x["utt_id"]: x for x in placed["items"]}
    own: dict[str, list[dict]] = {}
    for u in utts:
        own.setdefault(u["owner_id"], []).append(u)

    def part(owner: str) -> dict:
        us = own[owner]
        words = [{"text": w["text"], "start_sec": round(at[u["utt_id"]]["start"] + w["start"], 3),
                  "end_sec": round(at[u["utt_id"]]["start"] + w["end"], 3)}
                 for u in us for w in spans[u["utt_id"]]]
        flags = {f for u in us for f in bad.get(u["utt_id"], [])}
        return {"start_sec": at[us[0]["utt_id"]]["start"], "end_sec": at[us[-1]["utt_id"]]["end"], "words": words,
                "quality_flags": sorted(flags)}

    turns = []
    for t in conv["turns"]:
        p = part(t["turn_id"])
        p["quality_flags"] = sorted({*p["quality_flags"], *plan.chunks(t)[1]})
        turns.append({"turn_id": t["turn_id"], "index": t["index"], "speaker": t["speaker"], "text_ja": t["text_ja"],
                      "was_cut": t["was_cut"], **p})
    events = [{"event_id": e["event_id"], "type": e["type"], "kind": e.get("kind"), "text_ja": e["text_ja"],
               "anchor_turn_id": e["anchor_turn_id"], **part(e["event_id"])}
              for e in conv["events"] if e["type"] == "backchannel"]
    return {"conversation_id": conv["conversation_id"], "duration_sec": placed["duration"], "turns": turns,
            "events": events, "quality_flags": placed["flags"]}


def alignments(r: dict) -> dict:
    """原典の `<id>.json` と同じ形（moshi-finetune 用。助手の語だけ）。"""
    ws = [w for x in (*(t for t in r["turns"] if t["speaker"] == "assistant"), *r["events"]) for w in x["words"]]
    ws.sort(key=lambda w: w["start_sec"])
    return {"alignments": [[w["text"], [w["start_sec"], w["end_sec"]], "SPEAKER_MAIN"] for w in ws]}
