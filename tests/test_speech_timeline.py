import pytest
from test_speech_plan import conv, t

from jfd.speech import plan, timeline


def run(c, durs, anchors=None):
    return timeline.place(c, plan.utterances(c, {"speaker:A": "uF01"}), durs, anchors or {})


def at(r, uid):
    return next(x for x in r["items"] if x["utt_id"] == uid)


DUR = {"c:t000#0": 4.0, "c:t001#0": 1.0, "c:t001#1": 2.0, "c:e000#0": 0.5}


def test_gaps_follow_the_source_and_inner_pause_is_kept():
    c = conv()
    r = run(c, DUR, {"c:e000#0": ("c:t000#0", 1.5)})
    gap = c["turns"][1]["source_start_sec"] - c["turns"][0]["source_end_sec"]
    assert at(r, "c:t000#0")["start"] == 0
    assert at(r, "c:t001#0")["start"] == pytest.approx(4.0 + gap)
    assert at(r, "c:t001#1")["start"] == pytest.approx(at(r, "c:t001#0")["end"] + 4.0)
    assert r["duration"] >= at(r, "c:t001#1")["end"]


def test_backchannel_starts_just_after_its_anchor_while_the_user_keeps_talking():
    r = run(conv(), DUR, {"c:e000#0": ("c:t000#0", 1.5)})
    b = at(r, "c:e000#0")
    assert 1.5 <= b["start"] <= 1.8
    assert b["channel"] == "assistant" and b["end"] < at(r, "c:t000#0")["end"]


def test_assistant_never_overlaps_itself():
    c = conv()
    r = run(c, {**DUR, "c:e000#0": 1.0}, {"c:e000#0": ("c:t000#0", 3.9)})
    assert at(r, "c:t001#0")["start"] >= at(r, "c:e000#0")["end"]


def test_barge_in_overlaps_the_cut_turn_but_never_more_than_half():
    c = conv()
    cut = t("The cheapest one is", "一番安いのは", speaker="assistant", tid="c:t001", index=1, start=3.0, was_cut=True)
    cut["was_cut"] = True
    u = t("Stop.", "待って。", tid="c:t002", index=2, start=cut["source_end_sec"] - 0.6)
    c["turns"][1:] = [cut, u]
    d = {"c:t000#0": 4.0, "c:t001#0": 3.0, "c:t002#0": 1.0, "c:e000#0": 0.5}
    a = {"c:e000#0": ("c:t000#0", 1.5)}
    r = run(c, d, a)
    assert at(r, "c:t001#0")["end"] - at(r, "c:t002#0")["start"] == pytest.approx(0.6)
    r = run(c, {**d, "c:t001#0": 0.8}, a)
    assert at(r, "c:t001#0")["end"] - at(r, "c:t002#0")["start"] == pytest.approx(0.4)


def timer(user_sec):
    q = t("Please be quiet for twenty seconds.", "二十秒静かにして。", tid="c:t000")
    ok = t("Okay.", "はい。", speaker="assistant", tid="c:t001", index=1, start=q["source_end_sec"] + 0.3)
    u = t("Just thinking aloud.", "独り言だよ。", tid="c:t002", index=2, start=ok["source_end_sec"] + 1)
    t0 = ok["source_end_sec"] + 0.1
    back = t("Time is up.", "時間です。", speaker="assistant", tid="c:t003", index=3, start=t0 + 20.2)
    e = {"event_id": "c:e000", "type": "quiet", "kind": "timer", "requested_seconds": 20.0, "anchor_turn_id": "c:t000",
         "related_turn_ids": [], "source_start_sec": t0, "source_end_sec": t0 + 20}
    c = {"conversation_id": "c", "voice_user": "speaker:A", "turns": [q, ok, u, back], "events": [e]}
    return c, run(c, {"c:t000#0": 2.0, "c:t001#0": 0.5, "c:t002#0": user_sec, "c:t003#0": 1.0})


def test_timer_silence_keeps_the_requested_length_even_if_speech_is_longer():
    for sec in (1.0, 9.0):
        _, r = timer(sec)
        assert at(r, "c:t003#0")["start"] - at(r, "c:t001#0")["end"] == pytest.approx(20.3)
        assert r["flags"] == []


def test_timer_overrun_is_flagged_instead_of_talking_over_the_user():
    _, r = timer(25.0)
    assert at(r, "c:t003#0")["start"] > at(r, "c:t002#0")["end"]
    assert r["flags"] == ["timer_overrun"]


def test_missing_audio_is_an_error():
    with pytest.raises(KeyError):
        run(conv(), {})
