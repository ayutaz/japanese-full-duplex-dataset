"""発話の区切りと読み上げ計画。本文はすべて自作。"""
import pytest
from fixtures import words

from jfd.speech import plan


def t(text_en, text_ja, pauses=(), speaker="user", tid="c:t000", index=0, start=0.0, **kw):
    """pauses: (何語目の後か, 秒)。英語の語の間に無音を入れる。"""
    ws = [{"text": w["text"], "start_sec": w["start"], "end_sec": w["end"]} for w in words(text_en, start)]
    for n, sec in pauses:
        for w in ws[n:]:
            w["start_sec"] += sec
            w["end_sec"] += sec
    return {"turn_id": tid, "index": index, "speaker": speaker, "text_en": text_en, "text_ja": text_ja,
            "was_cut": False, "source_start_sec": start, "source_end_sec": ws[-1]["end_sec"], "words": ws, **kw}


def texts(cs):
    return [c["text"] for c in cs]


def test_turn_without_long_pause_is_one_chunk():
    cs, flags = plan.chunks(t("Hello there. How are you?", "こんにちは。元気ですか？", pauses=[(2, 0.8)]))
    assert texts(cs) == ["こんにちは。元気ですか？"]
    assert cs[0]["gap_before"] == 0 and flags == []


def test_long_pause_splits_at_the_matching_sentence():
    ja = "調べますね。晴れです。帽子をどうぞ。"
    cs, flags = plan.chunks(t("Let me check. It is sunny. Take a hat.", ja, pauses=[(3, 8.0)]))
    assert texts(cs) == ["調べますね。", "晴れです。帽子をどうぞ。"]
    assert cs[1]["gap_before"] == pytest.approx(8.0)
    assert [c["char_start"] for c in cs] == [0, 6]
    assert flags == []


def test_chunks_always_rebuild_the_whole_text():
    ja = "まず、確認します。少し待って。はい、三時半です。まだ間に合います。"
    en = "Checking. Hold on. Right. It is three thirty. You have time."
    cs, _ = plan.chunks(t(en, ja, pauses=[(3, 5.0), (8, 2.0)]))
    assert "".join(texts(cs)) == ja
    assert all(ja[c["char_start"]:c["char_start"] + len(c["text"])] == c["text"] for c in cs)


def test_mismatched_sentence_count_uses_length_and_is_flagged():
    en = "Wait. Okay. I found a very long answer about the museum opening hours on Monday. Bye."
    ja = "待って、はい。月曜の博物館の開館時間について、とても長い答えが見つかりました。またね。"
    cs, flags = plan.chunks(t(en, ja, pauses=[(2, 6.0)]))
    assert texts(cs)[0] == "待って、はい。"
    assert flags == ["pause_estimated"]


def test_pause_inside_a_sentence_falls_back_to_a_comma():
    ja = "明日もし雨が降ったら、家にいます"
    cs, flags = plan.chunks(t("If it rains tomorrow we stay home", ja, pauses=[(4, 3.0)]))
    assert texts(cs) == ["明日もし雨が降ったら、", "家にいます"]
    assert flags == ["pause_estimated"]


def test_pause_with_no_boundary_is_dropped_and_flagged():
    cs, flags = plan.chunks(t("yes of course", "もちろんです", pauses=[(1, 3.0)]))
    assert texts(cs) == ["もちろんです"]
    assert flags == ["pause_dropped"]


def conv():
    a = t("Can you help? I am lost.", "助けてくれる？道に迷ったの。", tid="c:t000")
    b = t("Sure. Found it.", "はい。見つけました。", [(1, 4.0)], "assistant", "c:t001", 1, 3.0)
    e = {"event_id": "c:e000", "type": "backchannel", "text_ja": "うん。", "anchor_turn_id": "c:t000",
         "anchor_end_char_ja": 7, "source_start_sec": 1.0, "source_end_sec": 1.3, "related_turn_ids": []}
    return {"conversation_id": "c", "voice_user": "speaker:A", "turns": [a, b], "events": [e]}


def test_utterances_cover_turns_and_backchannels_with_the_right_voice():
    us = plan.utterances(conv(), {"speaker:A": "uF01"})
    assert [(u["utt_id"], u["role"], u["voice"]) for u in us] == [
        ("c:t000#0", "user", "uF01"), ("c:t001#0", "assistant", "assistant"), ("c:t001#1", "assistant", "assistant"),
        ("c:e000#0", "assistant", "assistant")]
    assert us[-1]["kind"] == "backchannel"
    assert len({u["seed"] for u in us}) == len(us)
    assert us == plan.utterances(conv(), {"speaker:A": "uF01"})


def test_spoken_text_hides_annotation_brackets_without_moving_characters():
    s = "配列[0]と<b>を見て。"
    out = plan.spoken(s)
    assert len(out) == len(s) and not set("[]<>") & set(out)
