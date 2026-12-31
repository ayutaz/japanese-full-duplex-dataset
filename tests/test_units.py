from fixtures import conversation

from jfd import source, units


def plan(**kw):
    return units.plan_units(source.normalize(conversation(), "rev"), **kw)


def test_turn_is_cut_at_backchannel_and_backchannel_comes_between_segments():
    us = [u for u in plan() if u.anchor_turn_id == "c1:t004"]
    assert [(u.kind, u.src) for u in us] == [
        ("turn", "Yesterday, I lost my job."),
        ("backchannel", "Oh no."),
        ("turn", "So I need a cheap ticket."),
    ]
    assert us[0].boundary == "sentence" and us[2].boundary == "end"
    assert us[1].heard_en == "Yesterday, I lost my job." and us[1].bc_kind == "sympathy"


def test_segments_rebuild_source_exactly():
    c = source.normalize(conversation(), "rev")
    for t in c["turns"]:
        segs = [u.src for u in units.plan_units(c) if u.kind == "turn" and u.anchor_turn_id == t["turn_id"]]
        assert " ".join(segs) == t["text_en"]


def test_interrupted_turn_uses_only_spoken_text():
    u = next(u for u in plan() if u.anchor_turn_id == "c1:t005")
    assert u.src == "I'm sorry. The cheapest" and u.was_cut


def test_unit_ids_are_unique_and_stable():
    ids = [u.unit_id for u in plan()]
    assert len(set(ids)) == len(ids) and ids == [u.unit_id for u in plan()]


def test_long_text_is_split_at_sentence_then_clause_without_loss():
    s = "One two three. Four five, six seven eight nine ten."
    parts = units.split_long(s, lambda x: len(x.split()) <= 6)
    assert " ".join(parts) == s and all(len(p.split()) <= 6 for p in parts)
    assert parts[0] == "One two three."


def test_boundary_kinds():
    assert units.boundary_kind("I left.") == "sentence"
    assert units.boundary_kind("Yesterday,") == "clause"
    assert units.boundary_kind("I went to the") == "phrase"
