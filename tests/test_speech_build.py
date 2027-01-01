"""計画から組み立てまでを、合成した音の代わりに正弦波で通す。"""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from test_speech_plan import conv

from jfd.speech import build
from jfd.speech.store import RATE, Work


def test_plan_to_stereo_files(tmp_path):
    (tmp_path / "rel/data").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([conv()]), tmp_path / "rel/data/validation-00000-of-00001.parquet")
    w = Work(tmp_path / "w")
    w.root.mkdir()
    (w.root / "voices.json").write_text(json.dumps({"mapping": {"speaker:A": "uF01"}}))
    got = build.make_plan(tmp_path / "rel", "validation", None, w.root)
    assert got["utterances"] == 4
    for u in w.rows("plan.jsonl"):
        n = len(u["text"])
        w.save(w.take(0, u["utt_id"]), (np.sin(np.arange(n * RATE // 6) / 15) * 0.3).astype(np.float32))
        w.append("checks/0.jsonl", [{"utt_id": u["utt_id"], "ok": u["utt_id"] != "c:t001#1", "err": 0, "n": n,
                                     "sec": n / 6}])
        w.append("spans.jsonl", [{"utt_id": u["utt_id"], "ok": True, "words": [
            {"text": u["text"], "start": 0.0, "end": n / 6, "char_start": 0, "char_end": n}]}])
    rep = build.assemble(w.root, 1)
    assert rep["failed"] == 1 and rep["flags"] == {"reading_needs_review": 1}
    x, sr = sf.read(w.root / "out/c.flac")
    r = w.rows("rows.jsonl")[0]
    assert sr == RATE and x.shape == (round(r["duration_sec"] * RATE), 2)
    a = r["turns"][1]
    i = int((a["start_sec"] + 0.1) * RATE)
    assert np.abs(x[i:i + 500, 0]).max() > 0.01 and np.abs(x[i:i + 500, 1]).max() == 0
    assert json.loads((w.root / "out/c.json").read_text())["alignments"]
