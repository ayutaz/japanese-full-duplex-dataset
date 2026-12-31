import json

import pytest

from jfd import evaluate


def test_weights_are_normalised_over_applicable_items():
    full = dict.fromkeys(evaluate.WEIGHTS, 80)
    assert evaluate.weighted(full) == pytest.approx(80)
    assert evaluate.weighted({**full, "backchannel": None, "interruption": None}) == pytest.approx(80)
    assert evaluate.weighted({**dict.fromkeys(evaluate.WEIGHTS), "meaning": 100, "naturalness": 50}) == 75
    assert sum(evaluate.WEIGHTS.values()) == 100


def test_blind_order_is_swapped_and_labels_do_not_leak():
    a, b = evaluate.blind_pairs("c1", {"model-x": "XX", "model-y": "YY"})
    assert (a["A"], a["B"]) == (b["B"], b["A"])
    for p in (a, b):
        assert "model" not in evaluate.judge_text(p, "source text")


def test_parse_rejects_malformed_or_out_of_range_scores():
    ok = {k: 70 for k in evaluate.WEIGHTS}
    good = json.dumps({"A": ok, "B": {**ok, "backchannel": None}})
    assert evaluate.parse_judgement(f"```json\n{good}\n```")["B"]["backchannel"] is None
    assert evaluate.parse_judgement("no json") is None
    assert evaluate.parse_judgement(json.dumps({"A": ok, "B": {**ok, "meaning": 900}})) is None


def test_paired_bootstrap_is_reproducible_and_detects_clear_difference():
    a = {f"c{i}": 80 + i % 5 for i in range(100)}
    b = {f"c{i}": 70 + i % 3 for i in range(100)}
    r = evaluate.paired_bootstrap(a, b, seed=1)
    assert r == evaluate.paired_bootstrap(a, b, seed=1)
    assert r["low"] > 0 and r["n"] == 100
    same = evaluate.paired_bootstrap(a, a, seed=1)
    assert same["mean"] == same["low"] == same["high"] == 0


def test_only_common_conversations_are_compared():
    assert evaluate.paired_bootstrap({"a": 1, "b": 2}, {"b": 1, "c": 9}, seed=0)["n"] == 1


def test_estimate_scales_by_units_and_keeps_load_time_separate():
    r = evaluate.estimate({"units": 100, "generate_sec": 60.0}, total_units=1000, usd_per_hour=2.0, load_sec=600)
    assert r["hours"] == pytest.approx((600 + 600) / 3600)
    assert r["usd"] == pytest.approx(r["hours"] * 2)


def test_estimate_refuses_a_run_that_generated_nothing():
    with pytest.raises(ValueError, match="生成"):
        evaluate.estimate({"units": 0, "generate_sec": 1.0}, total_units=1000, usd_per_hour=2.0, load_sec=600)


def test_judge_reasoning_before_the_final_answer_is_ignored():
    row = dict.fromkeys(evaluate.WEIGHTS, 80)
    good = json.dumps({"A": row, "B": row})
    text = 'analysisMaybe {"A": {"meaning": 1}} hmmassistantfinal' + good
    assert evaluate.parse_judgement(text)["A"]["meaning"] == 80
