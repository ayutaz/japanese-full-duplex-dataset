import numpy as np

from jfd.speech import voices


def cand(voice, seed, f0, male, e):
    e = np.array(e, float)
    return {"voice": voice, "seed": seed, "f0": f0, "male": male, "emb": e / np.linalg.norm(e)}


def test_table_has_one_voice_per_source_voice_and_an_assistant():
    t = voices.table()
    assert sum(v["sex"] == "F" for k, v in t.items() if k != "assistant") == 15
    assert sum(v["sex"] == "M" for k, v in t.items() if k != "assistant") == 14
    assert len(voices.SOURCE_F0) == 29


def test_choose_drops_candidates_that_do_not_match_the_description():
    cs = [cand("uM01", 1, 230, 0.99, [1, 0, 0]), cand("uM01", 2, 120, 0.2, [0, 1, 0]),
          cand("uM01", 3, 120, 0.99, [0, 0, 1])]
    got, missing = voices.choose(cs, ["uM01", "uF01"], np.array([1.0, 0, 0]))
    assert got["uM01"]["seed"] == 3 and missing == ["uF01"]


def test_choose_prefers_voices_that_differ_from_each_other():
    cs = [cand("uF01", 1, 200, 0.0, [1, 0, 0]), cand("uF02", 1, 200, 0.0, [1, 0.05, 0]),
          cand("uF02", 2, 200, 0.0, [0, 1, 0])]
    got, _ = voices.choose(cs, ["uF01", "uF02"], np.array([0, 0, 1.0]))
    assert got["uF02"]["seed"] == 2


def test_mapping_keeps_pitch_order_within_low_and_high_voices():
    f0 = {"uM01": 150.0, "uM02": 100.0, "uF01": 250.0, "uF02": 180.0}
    m = voices.mapping(f0, {"speaker:A": 110, "speaker:B": 140, "speaker:C": 230, "speaker:D": 170})
    assert m == {"speaker:A": "uM02", "speaker:B": "uM01", "speaker:C": "uF01", "speaker:D": "uF02"}


def test_already_fixed_voices_are_kept():
    a, b = cand("uF01", 1, 200, 0.0, [1, 0, 0]), cand("uF01", 2, 200, 0.0, [0, 1, 0])
    c, d = cand("uF02", 1, 200, 0.0, [1, 0.01, 0]), cand("uF02", 2, 200, 0.0, [0, 0.9, 0.4])
    got, _ = voices.choose([b, c, d], ["uF01", "uF02"], np.array([0, 0, 1.0]), fixed={"uF01": a})
    assert got["uF01"] is a and got["uF02"]["seed"] == 2
