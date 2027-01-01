import numpy as np
import pytest

from jfd.speech import mix, reading


def test_kana_normalisation_ignores_spelling_differences():
    assert reading.norm("ヲ、ヅヂ。 abc") == "オズジ"


def test_errors_counts_edits():
    assert reading.errors("アメガフル", "アメガフル") == 0
    assert reading.errors("アメガフル", "アメフル") == 1


def test_judge_accepts_when_either_recognizer_agrees():
    r = reading.judge("キョウハハレデス", ["キョウハハレデス", "キョウワ"])
    assert r["ok"] and r["err"] == 0


def test_judge_rejects_missing_words_even_if_one_recognizer_is_wrong_too():
    ref = "キョウハトテモヨイテンキナノデコウエンマデアルキマショウ"
    r = reading.judge(ref, [ref[:12], ref[:13]])
    assert not r["ok"] and r["ratio"] < 0.6


def test_short_utterance_tolerates_one_error():
    assert reading.judge("ウンウン", ["ウンウ", "ウン"])["ok"]


def test_best_prefers_passing_then_fewer_errors():
    takes = [{"attempt": 0, "ok": False, "err": 5, "n": 20}, {"attempt": 1, "ok": True, "err": 1, "n": 20},
             {"attempt": 2, "ok": True, "err": 0, "n": 20}]
    assert reading.best(takes)["attempt"] == 2
    assert reading.best(takes[:1])["attempt"] == 0


def test_spans_map_aligned_words_back_to_text_positions():
    text = "はい、三時半です。"
    ws = [{"text": "はい", "start": 0.1, "end": 0.4}, {"text": "三時半", "start": 0.6, "end": 1.2},
          {"text": "です", "start": 1.2, "end": 1.5}]
    s = reading.spans(text, ws)
    assert [(w["char_start"], w["char_end"]) for w in s] == [(0, 2), (3, 6), (6, 8)]
    assert reading.time_at(s, 3) == pytest.approx(0.4)  # 読点の直後 = 「はい」の終わり
    assert reading.time_at(s, 6) == pytest.approx(1.2)


def test_spans_reject_words_that_are_not_in_the_text():
    with pytest.raises(ValueError):
        reading.spans("はい", [{"text": "いいえ", "start": 0, "end": 1}])


SR = 1000


def test_trim_removes_edge_silence_only():
    a = np.concatenate([np.zeros(500), np.full(300, 0.5), np.zeros(200), np.full(300, 0.5), np.zeros(500)])
    b = mix.trim(a, SR, pad=0.05)
    assert len(b) == 900


def test_level_matches_loudness_and_never_clips():
    rng = np.random.default_rng(0)
    quiet, loud = rng.normal(0, 0.01, 5000), rng.normal(0, 0.3, 5000)
    a, b = mix.level(quiet, SR), mix.level(loud, SR)
    assert np.sqrt(np.mean(a**2)) == pytest.approx(np.sqrt(np.mean(b**2)), rel=0.05)
    spiky = quiet.copy()
    spiky[10] = 1.0
    assert np.abs(mix.level(spiky, SR)).max() <= 10 ** (-1 / 20) + 1e-6


def test_render_puts_assistant_left_and_user_right():
    items = [{"utt_id": "a", "channel": "assistant", "start": 0.1, "end": 0.2},
             {"utt_id": "u", "channel": "user", "start": 0.3, "end": 0.4}]
    w = mix.render(items, {"a": np.full(100, 0.5), "u": np.full(100, 0.25)}.get, 0.5, SR)
    assert w.shape == (500, 2)
    assert w[150, 0] == pytest.approx(0.5) and w[150, 1] == 0
    assert w[350, 1] == pytest.approx(0.25) and w[350, 0] == 0


def test_spans_survive_width_normalisation_by_the_tokenizer():
    text = "ＡＩは１０㎞先。"  # 分かち書きは全角英数を半角に、㎞ を km に直して返す
    ws = [{"text": x, "start": i, "end": i + 1} for i, x in enumerate(["AI", "は", "10", "km", "先"])]
    s = reading.spans(text, ws)
    assert [text[w["char_start"]:w["char_end"]] for w in s] == ["ＡＩ", "は", "１０", "㎞", "先"]


def test_long_audio_is_cut_at_the_quietest_point():
    a = np.full(50 * SR, 0.5)
    a[22 * SR:22 * SR + 500] = 0
    ps = mix.pieces(a, SR, limit=28)
    assert sum(map(len, ps)) == len(a) and all(len(p) <= 28 * SR for p in ps)
    assert 22 * SR <= len(ps[0]) <= 22 * SR + 500
    assert len(mix.pieces(a[: 10 * SR], SR, limit=28)) == 1


def fake_kana(text):
    """テスト用のかな変換: 英字は 1 文字ずつ読む（pyopenjtalk が知らない英単語でする動作）。"""
    return "".join({"は": "ワ", "。": "", " ": ""}.get(c, "エー" if c.isascii() and c.isalpha() else c) for c in text)


def test_english_words_are_checked_by_length_not_by_spelling():
    ref = reading.expected("ワタシワ Brotherhood はスキ。", fake_kana)
    assert reading.judge(ref, ["ワタシワブラザーフッドワスキ"])["ok"]
    assert reading.judge(ref, ["ワタシワブラザーフッドワスキ"])["err"] == 0
    assert reading.judge(ref, ["ワタシワ" + "エー" * 11 + "ワスキ"])["err"] == 0


def test_skipped_or_rambling_english_word_still_fails():
    ref = reading.expected("ワタシワ Brotherhood はスキ。", fake_kana)
    assert not reading.judge(ref, ["ワタシワワスキ"])["ok"]
    assert not reading.judge(ref, ["ワタシワ" + "ブラザーフッド" * 9 + "ワスキ"])["ok"]


def test_errors_around_an_english_word_are_still_counted():
    ref = reading.expected("ワタシワ Brotherhood はトテモスキデス。", fake_kana)
    assert reading.judge(ref, ["ワタシワブラザーフッドワ"])["err"] >= 6


def test_expected_without_english_is_plain_kana():
    assert reading.expected("アメはフル。", fake_kana) == ["アメワフル"]


def test_very_short_backchannel_must_match_exactly():
    assert not reading.judge("ハイ", ["アイ", "イ"])["ok"]
    assert reading.judge("ハイ", ["アイ", "ハイ"])["ok"]


def test_voice_drift_fails_only_when_the_audio_is_long_enough_to_tell():
    good = {"ok": True, "err": 0, "n": 9, "ratio": 1.0}
    assert reading.with_voice(good, 9.0, 0.97)["ok"]
    bad = reading.with_voice(good, 9.0, 0.7)
    assert not bad["ok"] and reading.flags(bad) == ["voice_needs_review"]
    assert reading.with_voice(good, 1.0, None)["ok"]
    worse = reading.with_voice({**good, "ok": False}, 9.0, 0.7)
    assert reading.flags(worse) == ["reading_needs_review", "voice_needs_review"]
    assert reading.flags({"ok": False}) == ["reading_needs_review"]
