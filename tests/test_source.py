import copy

import pytest
from fixtures import conversation

from jfd import source


def by_type(c, t):
    return next(e for e in c["events"] if e["type"] == t)


def test_turns_keep_order_ids_and_separate_source_times():
    c = source.normalize(conversation(), "rev")
    assert [t["turn_id"] for t in c["turns"]][:2] == ["c1:t000", "c1:t001"]
    assert c["turns"][4]["source_start_sec"] == 12.0
    assert len(c["turns"]) == 10 and c["source_revision"] == "rev"


def test_cut_turn_keeps_spoken_and_planned_text():
    t = source.normalize(conversation(), "rev")["turns"][5]
    assert t["text_en"] == "I'm sorry. The cheapest"
    assert t["planned_text_en"] == "I'm sorry. The cheapest one is 40 dollars."
    assert t["was_cut"] is True


def test_backchannel_is_anchored_by_time_even_when_source_index_is_shifted():
    bc = by_type(source.normalize(conversation(), "rev"), "backchannel")
    assert bc["anchor_turn_id"] == "c1:t004"
    assert bc["heard_text_en"] == "Yesterday, I lost my job."
    assert bc["anchor_end_char_en"] == len("Yesterday, I lost my job.")


def test_barge_in_points_to_cut_turn_and_interrupting_turn():
    b = by_type(source.normalize(conversation(), "rev"), "barge_in")
    assert (b["anchor_turn_id"], b["related_turn_ids"]) == ("c1:t005", ["c1:t006"])


def test_tool_event_links_lead_and_answer_turns_around_small_talk():
    c = source.normalize(conversation(), "rev")
    tool = by_type(c, "tool_call")
    assert tool["anchor_turn_id"] == "c1:t001" and tool["related_turn_ids"] == ["c1:t003"]
    assert tool["is_error"] is True and tool["kind"] == "web"
    assert by_type(c, "small_talk")["related_turn_ids"] == ["c1:t002", "c1:t003"]


def test_quiet_links_request_and_release():
    q = by_type(source.normalize(conversation(), "rev"), "quiet")
    assert q["anchor_turn_id"] == "c1:t006" and q["related_turn_ids"] == ["c1:t008"]


def test_unresolvable_backchannel_raises_instead_of_guessing():
    raw = copy.deepcopy(conversation())
    raw["events"][2]["heard_text"] = "Something never said"
    with pytest.raises(source.SourceError):
        source.normalize(raw, "rev")


def test_backchannels_are_not_duplicated_as_turns():
    c = source.normalize(conversation(), "rev")
    assert all(t["text_en"] != "Oh no." for t in c["turns"])
