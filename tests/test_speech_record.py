import pytest
from test_speech_plan import conv, t

from jfd.speech import plan, record, timeline

SPANS = {
    "c:t000#0": [{"text": "助けて", "start": 0.1, "end": 0.9, "char_start": 0, "char_end": 3},
                 {"text": "くれる", "start": 0.9, "end": 1.4, "char_start": 3, "char_end": 6},
                 {"text": "道に迷ったの", "start": 1.9, "end": 3.0, "char_start": 7, "char_end": 13}],
    "c:t001#0": [{"text": "はい", "start": 0.1, "end": 0.6, "char_start": 0, "char_end": 2}],
    "c:t001#1": [{"text": "見つけました", "start": 0.1, "end": 1.4, "char_start": 0, "char_end": 6}],
    "c:e000#0": [{"text": "うん", "start": 0.1, "end": 0.4, "char_start": 0, "char_end": 2}],
}
DUR = {"c:t000#0": 3.1, "c:t001#0": 0.7, "c:t001#1": 1.5, "c:e000#0": 0.5}


def build(c):
    us = plan.utterances(c, {"speaker:A": "uF01"})
    placed = timeline.place(c, us, DUR, timeline.anchors(c, us, SPANS))
    return placed, record.row(c, us, placed, SPANS, {"c:t001#1": ["reading_needs_review"]})


def test_anchor_is_the_end_of_the_heard_words():
    c = conv()
    us = plan.utterances(c, {"speaker:A": "uF01"})
    assert timeline.anchors(c, us, SPANS) == {"c:e000#0": ("c:t000#0", 1.4)}


def test_anchor_in_a_later_chunk_uses_that_chunk():
    c = conv()
    c["turns"][0] = t("Can you help? I am lost.", "助けてくれる？道に迷ったの。", [(3, 6.0)], tid="c:t000")
    c["events"][0] |= {"anchor_end_char_ja": 13, "source_start_sec": 9.0}
    us = plan.utterances(c, {"speaker:A": "uF01"})
    sp = {**SPANS, "c:t000#1": [{"text": "道に迷ったの", "start": 0.1, "end": 1.0, "char_start": 0, "char_end": 6}]}
    assert timeline.anchors(c, us, sp) == {"c:e000#0": ("c:t000#1", 1.0)}


def test_row_has_conversation_times_and_marks_bad_readings():
    placed, r = build(conv())
    a, b = r["turns"]
    at = {x["utt_id"]: x for x in placed["items"]}
    assert a["start_sec"] == at["c:t000#0"]["start"] and b["end_sec"] == at["c:t001#1"]["end"]
    assert [w["text"] for w in b["words"]] == ["はい", "見つけました"]
    assert b["words"][1]["start_sec"] == pytest.approx(at["c:t001#1"]["start"] + 0.1)
    assert b["quality_flags"] == ["reading_needs_review"] and a["quality_flags"] == []
    e = r["events"][0]
    assert e["start_sec"] == at["c:e000#0"]["start"] and e["anchor_turn_id"] == "c:t000"


def test_alignments_list_only_the_assistant_in_time_order():
    _, r = build(conv())
    al = record.alignments(r)["alignments"]
    assert [x[0] for x in al] == ["うん", "はい", "見つけました"]
    assert all(x[2] == "SPEAKER_MAIN" and x[1][0] < x[1][1] for x in al)
    assert [x[1][0] for x in al] == sorted(x[1][0] for x in al)
