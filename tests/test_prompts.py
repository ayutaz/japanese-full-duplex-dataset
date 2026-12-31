import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from jfd import prompts
from jfd.units import Unit


@pytest.fixture
def tok():
    t = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tpl = "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}<out>"
    return prompts.ChatTokenizer(t, tpl, {})


def unit(src="Hello there.", **kw):
    return Unit(unit_id="u", conversation_id="c", kind="turn", speaker="user", anchor_turn_id="t", src=src, **kw)


HIST = [("user", f"old {i}", f"旧 {i}") for i in range(50)]


def build(tok, u, hist, ctx=4096, adapter="lumen", **kw):
    return prompts.build(u, hist, tok, adapter=adapter, max_context=ctx, max_history=20, **kw)


def test_lumen_prompt_uses_official_markers(tok):
    p = build(tok, unit(), [])
    assert "Please translate the following text into Japanese.\n#guidelines\n" in p.text
    assert p.text.endswith("\n#src_text\nHello there.<out>")


def test_qingqiu_prompt_uses_official_sections(tok):
    p = build(tok, unit(), [], adapter="qingqiu")
    assert "Translate the following English text into Japanese." in p.text
    assert "\n\ninstruction:\n" in p.text and p.text.endswith("\n\ntext:\nHello there.<out>")


def test_oldest_history_is_dropped_first_and_budget_is_respected(tok):
    full = build(tok, unit(), HIST, ctx=10**6)
    ctx = full.n_tokens + full.max_tokens - 60
    p = build(tok, unit(), HIST, ctx=ctx)
    assert p.n_history < full.n_history
    assert "old 49" in p.text and "old 30" not in p.text
    assert p.n_tokens + p.max_tokens <= ctx


def test_source_that_cannot_fit_raises_instead_of_truncating(tok):
    with pytest.raises(prompts.TooLong):
        build(tok, unit("word " * 3000), [])


def test_partial_and_cut_segments_get_specific_instructions(tok):
    base = build(tok, unit(), []).text
    assert build(tok, unit(boundary="clause"), []).text != base
    assert build(tok, unit(was_cut=True), []).text != base


def test_backchannel_prompt_shows_only_what_was_heard(tok):
    u = Unit(unit_id="u", conversation_id="c", kind="backchannel", speaker="assistant", anchor_turn_id="t",
             src="Oh no.", heard_en="Yesterday, I lost my job.", bc_kind="sympathy")
    text = build(tok, u, [("user", "Yesterday, I lost my job.", "昨日、仕事をクビになって。")]).text
    assert "sympathy" in text and "昨日、仕事をクビになって。" in text


def test_protect_round_trip():
    s = "Run `ls -la` at https://example.com/a?b=1 now"
    masked, saved = prompts.protect(s)
    assert "example.com" not in masked and "ls -la" not in masked
    assert prompts.restore(masked, saved) == s


def test_fixed_instructions_are_tokenised_once_for_many_units(tok):
    seen = []
    real = tok.encode
    tok.encode = lambda s: seen.append(len(s)) or real(s)
    for i in range(20):
        build(tok, unit(f"Hello number {i}."), [])
    long_calls = sum(n > 500 for n in seen)
    assert long_calls <= 21  # 完成したプロンプト 20 回 + 固定部分 1 回


def test_consecutive_turns_share_most_of_the_prompt_prefix(tok):
    """prefix cache を効かせるため、履歴の先頭はブロック単位でしか動かない。"""
    hist = [("user", f"english {i} " * 20, f"日本語{i}" * 20) for i in range(50)]
    shared = []
    for n in range(20, 40):
        a, b = (prompts.build(unit(), hist[:k], tok, adapter="lumen", max_context=10**6, max_history=8).text
                for k in (n, n + 1))
        same = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(a))
        shared.append(same / len(a))
    assert sorted(shared)[len(shared) // 2] > 0.8


def test_history_keeps_at_least_requested_pairs(tok):
    for n in range(0, 40):
        p = prompts.build(unit(), HIST[:n], tok, adapter="lumen", max_context=10**6, max_history=8)
        assert min(n, 8) <= p.n_history < 16
