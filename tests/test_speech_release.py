"""音声版の配布データ。音声は正弦波で代用する。"""
import io
import json
import re

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf
from test_speech_plan import conv
from test_speech_record import build

from jfd import release as text_release
from jfd.speech import release
from jfd.speech.store import RATE, Work


def source(cid="c"):
    c = conv()
    return {**c, "source_id": "s", "source_revision": "rev", "scenario": "plain", "voice_user": "speaker:A",
            "voice_assistant": "josie",
            "turns": [{"text_en": "en", "quality_flags": [], **t} for t in c["turns"]],
            "events": [{"text_en": "en", "related_turn_ids": [], "quality_flags": [], "requested_seconds": None, **e}
                       for e in c["events"]]
            + [{"event_id": "c:e001", "type": "barge_in", "kind": None, "text_en": None, "text_ja": None,
                "anchor_turn_id": "c:t000", "related_turn_ids": ["c:t001"], "requested_seconds": None,
                "quality_flags": []}]}


@pytest.fixture
def made(tmp_path):
    w, src = Work(tmp_path / "work/test-00000"), source()
    _, r = build(src)
    r["turns"][1]["start_sec"] = r["turns"][0]["end_sec"] - 0.2  # 割り込みの重なり
    n = round(r["duration_sec"] * RATE)
    w.save(w.root / "out/c.flac", np.stack([np.sin(np.arange(n) / 15), np.zeros(n)], 1).astype(np.float32) * 0.3)
    w.append("rows.jsonl", [{**r, "peak": 0.3, "unaligned": 0}])
    w.append("convs.jsonl", [src])
    (w.root / "voices.json").write_text(json.dumps({"mapping": {"speaker:A": "uF01"}, "voices": {}}))
    release.write(tmp_path / "work", tmp_path / "rel", "text-rev", 1)
    return tmp_path, src, r


def test_row_carries_audio_japanese_times_and_event_links(made):
    tmp, src, r = made
    (p,) = (tmp / "rel/data").glob("test-00000-of-00001.parquet")
    (row,) = pq.read_table(p).to_pylist()
    x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
    assert sr == RATE and x.shape == (round(row["duration_sec"] * RATE), 2)
    assert row["audio"]["path"] == "c.flac" and row["voice_user"] == "uF01" and row["source_voice_user"] == "speaker:A"
    assert row["text_revision"] == "text-rev"
    assert [t["start_sec"] for t in row["turns"]] == [t["start_sec"] for t in r["turns"]]
    assert row["turns"][0]["text_en"] == src["turns"][0]["text_en"] and "peak" not in row
    bc, cut = row["events"]
    assert bc["type"] == "backchannel" and bc["start_sec"] == r["events"][0]["start_sec"] and bc["words"]
    # 割り込みは、割り込んだ発話の始まりから、切られた発話の終わりまで
    assert cut["start_sec"] == r["turns"][1]["start_sec"] and cut["end_sec"] == r["turns"][0]["end_sec"]


def test_schema_tells_datasets_that_the_column_is_audio(made):
    meta = json.loads(pq.read_schema(next((made[0] / "rel/data").iterdir())).metadata[b"huggingface"])
    f = meta["info"]["features"]
    assert f["audio"] == {"sampling_rate": RATE, "_type": "Audio"}
    assert f["turns"][0]["start_sec"] == {"dtype": "float64", "_type": "Value"}
    assert set(f) == set(release.SCHEMA.names)


def test_verify_accepts_good_data_and_finds_changes(made):
    tmp, src, _ = made
    assert release.verify(tmp / "rel", [src], 1)["errors"] == []
    other = {**src, "turns": [{**src["turns"][0], "text_ja": "別の文"}, *src["turns"][1:]]}
    assert any("本文" in e for e in release.verify(tmp / "rel", [other], 1)["errors"])
    missing = {**src, "conversation_id": "d"}
    assert any("欠落" in e for e in release.verify(tmp / "rel", [src, missing], 1)["errors"])


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_card_states_synthesis_watermark_and_unknown_training_audio(made, lang):
    tmp, src, _ = made
    c = release.card(release.verify(tmp / "rel", [src], 1), lang)
    for need in ("JOSIE Labs", text_release.SOURCE, text_release.CC, "claude-haiku-5-5", "gemma-4-31B-it",
                 "Irodori-TTS", "dena-ai", "silentcipher", "reading_needs_review", release.REPO, "MIT"):
        assert need in c
    assert ("合成音声" if lang == "ja" else "synthetic speech") in c
    assert ("学習に使われた音声の出所" if lang == "ja" else "training audio") in c
    assert ("license: cc-by-4.0" in c) == (lang == "en") and not re.search(r"<[A-Z]+>", c)
