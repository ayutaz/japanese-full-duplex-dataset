import random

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


class SlowFirst(MockBackend):
    """c0 の生成だけ 50 倍かかる、逐次投入型のバックエンド。"""

    def __init__(self):
        super().__init__()
        self.waiting, self.tick, self.finished, self.peak = {}, 0, [], 0

    def submit(self, key, prompt, params):
        assert key not in self.waiting
        slow = prompt.unit.conversation_id == "c0"
        self.waiting[key] = (self.tick + (50 if slow else 1), prompt, params)
        self.peak = max(self.peak, len(self.waiting))

    def poll(self):
        self.tick += 1
        ready = [k for k, w in self.waiting.items() if w[0] <= self.tick]
        out = []
        for k in ready:
            _, p, params = self.waiting.pop(k)
            self.finished.append(p.unit.conversation_id)
            out.append((k, self.generate([p], params)[0]))
        return out


def test_slow_conversation_does_not_hold_back_the_others(tmp_path):
    b = SlowFirst()
    r = run(tmp_path, b, convs(3))
    assert len(r.done) == 3
    first_slow = b.finished.index("c0")
    assert {"c1", "c2"}.isdisjoint(b.finished[first_slow:])


def test_streaming_gives_the_same_result_as_batches(tmp_path):
    assert run(tmp_path / "a", SlowFirst(), convs(5)).done == run(tmp_path / "b", MockBackend(), convs(5)).done


def test_active_conversations_are_limited_and_refilled(tmp_path):
    b = SlowFirst()
    assert len(run(tmp_path, b, convs(6), CFG.replace(max_active=2)).done) == 6
    assert b.peak == 2


def test_stop_saves_what_is_already_finished(tmp_path):
    n = iter(range(1000))
    r = run(tmp_path, MockBackend(), should_stop=lambda: next(n) >= 3)
    assert r.pending
    rest, whole = MockBackend(), MockBackend()
    run(tmp_path, rest)
    run(tmp_path / "x", whole)
    assert 0 < rest.prompts < whole.prompts


def test_longest_conversations_go_first():
    cs = convs(3)
    cs[1]["turns"][0]["text_en"] += " word" * 500
    assert pipeline.schedule(cs)[0]["conversation_id"] == "c1"


def test_quantized_run_is_not_mixed_with_full_precision():
    assert CFG.config_hash != CFG.replace(precision="fp8").config_hash
    assert CFG.config_hash == CFG.replace(max_active=7).config_hash


class Shuffled(MockBackend):
    """完了順がばらばらで、何も返さない回もある。"""

    def __init__(self, seed=0):
        super().__init__()
        self.rng, self.waiting = random.Random(seed), {}

    def submit(self, key, prompt, params):
        assert key not in self.waiting
        self.waiting[key] = (prompt, params)

    def poll(self):
        keys = [k for k in self.waiting if self.rng.random() < 0.3]
        self.rng.shuffle(keys)
        return [(k, self.generate([p], params)[0]) for k in keys for p, params in [self.waiting.pop(k)]]


@pytest.mark.parametrize("seed", range(5))
def test_random_completion_order_with_stop_and_resume_matches_batches(tmp_path, seed):
    want = run(tmp_path / "a", MockBackend(), convs(6)).done
    n = iter(range(10**6))
    half = Shuffled(seed)
    first = run(tmp_path / "b", half, convs(6), should_stop=lambda: next(n) >= 8)
    assert first.pending
    rest = Shuffled(seed + 100)
    second = run(tmp_path / "b", rest, convs(6))
    whole = MockBackend()
    run(tmp_path / "c", whole, convs(6))
    assert second.done == want
    assert half.prompts + rest.prompts == whole.prompts


def test_units_in_flight_are_not_counted_as_finished(tmp_path):
    n = iter(range(1000))
    b = SlowFirst()
    r = run(tmp_path, b, convs(3), should_stop=lambda: next(n) >= 2)
    assert r.stats["units"] == len(b.finished)


class DerailsWithHistory(MockBackend):
    """文脈の対訳があると、訳の後に書き続けるモデル。"""

    def generate(self, prompts, params):
        out = super().generate(prompts, params)
        return [Generation(g.text, "newline", g.n_tokens) if p.n_history else g
                for p, g in zip(prompts, out, strict=True)]


def test_output_that_runs_on_is_retried_without_history(tmp_path):
    r = run(tmp_path, DerailsWithHistory(), convs(1))
    assert not r.quarantined
    late = r.done["c0"]["turns"][-1]
    assert late["provenance"]["n_history"] == 0 and late["provenance"]["attempts"] == 2
    assert late["provenance"]["first_pass_flags"] == ["multiline"] and "multiline" not in late["quality_flags"]
