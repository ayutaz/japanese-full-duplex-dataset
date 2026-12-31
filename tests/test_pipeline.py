import pytest
from fixtures import conversation

from jfd import pipeline, source
from jfd.backends import BackendOOM, Generation, MockBackend
from jfd.store import Store

CFG = pipeline.RunConfig(model_id="mock", model_revision="r1", adapter="lumen", max_context=4096)


def convs(n=3):
    return [source.normalize(conversation(f"c{i}"), "rev") for i in range(n)]


def run(tmp_path, backend, cs=None, cfg=CFG, **kw):
    with Store(tmp_path / "s.sqlite") as st:
        return pipeline.translate(cs or convs(), backend, st, cfg, **kw)


def test_every_turn_and_backchannel_is_translated(tmp_path):
    r = run(tmp_path, MockBackend())
    assert r.quarantined == {} and len(r.done) == 3
    c = r.done["c0"]
    assert all(t["text_ja"] for t in c["turns"])
    assert next(e for e in c["events"] if e["type"] == "backchannel")["text_ja"]


def test_backchannel_anchor_is_code_point_prefix_of_turn(tmp_path):
    c = run(tmp_path, MockBackend()).done["c0"]
    bc = next(e for e in c["events"] if e["type"] == "backchannel")
    t = next(t for t in c["turns"] if t["turn_id"] == bc["anchor_turn_id"])
    assert t["text_ja"][: bc["anchor_end_char_ja"]] == bc["anchor_prefix_ja"]
    assert 0 < bc["anchor_end_char_ja"] < len(t["text_ja"])
    assert bc["anchor_confidence"] == "high"


def test_second_run_uses_cache_only(tmp_path):
    first = run(tmp_path, MockBackend())
    b = MockBackend()
    assert run(tmp_path, b).done == first.done
    assert b.calls == 0


def test_crash_then_resume_finishes_without_redoing_work(tmp_path):
    total = MockBackend()
    want = run(tmp_path / "a", total).done
    crash = MockBackend(crash_after=4)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "b", crash)
    rest = MockBackend()
    assert run(tmp_path / "b", rest).done == want
    assert rest.prompts < total.prompts


def test_oom_halves_batch_and_still_completes(tmp_path):
    b = MockBackend(oom_above=2)
    assert len(run(tmp_path, b, convs(8)).done) == 8
    assert b.max_ok_batch <= 2


def test_oom_on_single_item_is_not_retried_forever(tmp_path):
    with pytest.raises(BackendOOM):
        run(tmp_path, MockBackend(oom_above=0), convs(1))


class BadOnce(MockBackend):
    """最初の生成だけ空訳を返す。"""

    def generate(self, prompts, params):
        out = super().generate(prompts, params)
        return out if params.get("retry") else [Generation("", "stop", 0) for _ in out]


class AlwaysBad(MockBackend):
    def generate(self, prompts, params):
        super().generate(prompts, params)
        return [Generation("", "stop", 0) for _ in prompts]


def test_flagged_output_is_retried_and_both_stages_are_recorded(tmp_path):
    cfg = CFG.replace(retry_params={"retry": True})
    r = run(tmp_path, BadOnce(), cfg=cfg)
    assert len(r.done) == 3
    p = r.done["c0"]["turns"][0]["provenance"]
    assert p["attempts"] == 2 and p["first_pass_flags"] == ["empty"]


def test_unresolved_conversation_is_quarantined_with_reason(tmp_path):
    r = run(tmp_path, AlwaysBad(), convs(2))
    assert r.done == {} and set(r.quarantined) == {"c0", "c1"}
    assert "empty" in r.quarantined["c0"]["flags"]


def test_retry_failed_reprocesses_only_failures(tmp_path):
    run(tmp_path, AlwaysBad(), convs(2))
    b = MockBackend()
    assert run(tmp_path, b, convs(2)).done == {} and b.calls == 0
    assert len(run(tmp_path, MockBackend(), convs(2), retry_failed=True).done) == 2


def test_changed_model_revision_does_not_reuse_cache(tmp_path):
    run(tmp_path, MockBackend())
    b = MockBackend()
    run(tmp_path, b, cfg=CFG.replace(model_revision="r2"))
    assert b.calls > 0


def test_budget_stop_ends_cleanly_and_reports_remaining(tmp_path):
    r = run(tmp_path, MockBackend(), should_stop=lambda: True)
    assert r.done == {} and set(r.pending) == {"c0", "c1", "c2"}


def test_identical_settings_are_not_retried(tmp_path):
    b = AlwaysBad()
    run(tmp_path, b, convs(1))
    assert b.calls == 1
