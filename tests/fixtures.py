"""自作の小さな会話。原典の文面は含まない（Apache-2.0 の対象）。"""


def words(text, start, step=0.25):
    return [
        {"text": w, "start": round(start + i * step, 3), "end": round(start + (i + 1) * step, 3)}
        for i, w in enumerate(text.split())
    ]


def turn(speaker, text, start, full=None, **extra):
    ws = words(text, start)
    return {
        "speaker": speaker, "text": text, "full_text": full or text, "start": start,
        "end": ws[-1]["end"], "words": ws, "full_words": words(full or text, start),
        "cut_mid_word": False, **extra,
    }


def conversation(cid="c1", closing="You're welcome."):
    """相づち・割り込み・静粛要求・ツール・待機中雑談を 1 会話に含む。

    原典と同じく、雑談が挟まるとイベントの user_turn / assistant_turn は実際の並びとずれる。
    雑談の最後の返答とツールの回答は 1 ターンに連結され、話者は必ず交互になる。
    """
    rag = {"tool_call_id": "tool_1", "type": "retrieval"}
    turns = [
        turn("user", "Can you check the train times?", 0.0),
        turn("assistant", "Sure, let me look.", 3.0, rag=rag),
        turn("user", "Do you like trains?", 5.0),
        turn("assistant", "I do, quite a lot. The next one leaves at 3:30.", 7.0, rag=rag),
        turn("user", "Yesterday, I lost my job. So I need a cheap ticket.", 12.0),
        turn("assistant", "I'm sorry. The cheapest", 16.0, full="I'm sorry. The cheapest one is 40 dollars."),
        turn("user", "Please be quiet until I say Josie.", 17.0),
        turn("assistant", "Okay.", 20.0),
        turn("user", "Josie, thanks.", 40.0),
        turn("assistant", closing, 42.0),
    ]
    return {
        "id": cid, "source_id": "src-1", "scenario": "barge_in", "duration": 45.0,
        "voices": {"user": "speaker:A", "assistant": "speaker:B"},
        "turns": turns,
        "events": [
            {
                "type": "retrieval", "assistant_turn": 0, "tool_call_id": "tool_1", "retrieval_mode": "web",
                "lead": "Sure, let me look.", "body": "The next one leaves at 3:30.", "tail": "",
                "search_queries": ["train times"], "tool_error": "timeout", "reference_text": "SECRET-REF",
                "sources": [], "trigger_time": 3.0, "reference_ready_time": 8.9, "body_played": True,
                "delegation_model": "m",
            },
            {
                "type": "small_talk", "assistant_turn": 0, "start": 5.0, "end": 8.0,
                "exchanges": [{"user": "Do you like trains?", "josie": "I do, quite a lot."}],
            },
            {
                "type": "backchannel", "kind": "sympathy", "text": "Oh no.", "user_turn": 1, "take": 0,
                "start": 13.3, "end": 13.6, "heard_text": "Yesterday, I lost my job.",
                "words": words("Oh no.", 13.3),
            },
            {
                "type": "barge_in", "assistant_turn": 2, "user_turn": 2, "onset": 17.0,
                "assistant_stop": turns[5]["end"], "reaction_ms": 600.0, "cut_mid_word": False,
                "heard_text": "I'm sorry.", "played_text": "I'm sorry. The cheapest",
            },
            {
                "type": "quiet", "kind": "name", "user_turn": 2, "start": 20.5, "end": 40.0,
                "request": "Please be quiet until I say Josie.", "release": "Josie, thanks.",
                "requested_seconds": None,
            },
        ],
    }
