import pytest

from jfd import checks


def flags(src, out, **kw):
    return checks.check(src, out, **kw).flags


@pytest.mark.parametrize("src,out", [
    ("Got it.", "なるほど。"),
    ("Mhm.", "うん。"),
    ("NASA launched it in 1998.", "NASAが1998年に打ち上げました。"),
    ("I don't think so.", "そうは思わないな。"),
    ("The cheapest", "一番安いのは"),
    ("Ha ha ha ha ha!", "ははははは！"),
    ("Is it called Python?", "それってPythonっていうの？"),
])
def test_good_translations_have_no_flags(src, out):
    assert flags(src, out) == []


@pytest.mark.parametrize("src,out,flag", [
    ("Hello there, my friend.", "", "empty"),
    ("Hello there, my friend.", "Hello there, my friend.", "script"),
    ("It costs 40 dollars.", "14ドルです。", "number"),
    ("I do not like it at all.", "とても気に入っています。", "negation"),
    ("Please wait for me here.", "ここで待ってて" + "ください" * 30, "repetition"),
    ("Please wait here.", "ここで待ってください。\n\n注：丁寧な表現にしました。", "multiline"),
    ("Please wait here.", "#src_text ここで待って", "prompt_leak"),
    ("Nice.", "それは本当に素晴らしいことですね、もっと詳しく聞かせてください。", "length"),
])
def test_bad_translations_are_flagged(src, out, flag):
    assert flag in flags(src, out)


def test_truncated_generation_is_hard_failure():
    r = checks.check("Hello there.", "こんにち", finish_reason="length")
    assert "truncated" in r.flags and r.hard


def test_simplified_chinese_output_is_flagged():
    assert "chinese" in flags("I will check this for you.", "我会为您检查这个问题。")


def test_missing_placeholder_is_hard():
    assert checks.check("See ⟦0⟧ now.", "今すぐ見て。").hard


def test_clean_strips_wrapping_quotes_only_when_source_has_none():
    assert checks.clean("Hi.", " 「やあ。」 ") == "やあ。"
    assert checks.clean('"Hi."', "「やあ。」") == "「やあ。」"


def test_newline_stop_is_reported_as_multiline_not_truncated():
    r = checks.check("Hello there.", "こんにちは。", finish_reason="newline")
    assert r.flags == ["multiline"] and r.hard


@pytest.mark.parametrize("src,out", [
    ("It felt a bit heavy.", "少し 답답に感じます。"),
    ("The best one.", "最高のもの искатьです。"),
    ("Is that another version?", "それは別の改编なの？"),
])
def test_foreign_characters_mixed_into_japanese_are_retried(src, out):
    r = checks.check(src, out)
    assert r.flags == ["foreign"] and r.retry and not r.hard


@pytest.mark.parametrize("src,out", [
    ("The word 한국 means Korea.", "한국という語は韓国を指します。"),
    ("The angle α — see H2O.", "角度α — H₂Oを見てください。"),
    ("Mr. Takahashi ate dim sum.", "髙橋さんは飲茶と餃子を食べました。"),
])
def test_characters_from_source_or_normal_japanese_are_not_foreign(src, out):
    assert "foreign" not in flags(src, out)


def test_completed_sentence_after_an_interruption_is_flagged():
    from jfd import checks

    f = lambda src, out, cut=True: "cut_completed" in checks.check(src, out, was_cut=cut).flags  # noqa: E731
    assert f("The cheapest ticket", "一番安い切符です。")
    assert not f("The cheapest ticket", "一番安い切符は")
    assert not f("The cheapest ticket", "一番安い切符は…")
    assert not f("I'm sorry.", "ごめんなさい。")
    assert not f("The cheapest ticket", "一番安い切符です。", cut=False)
