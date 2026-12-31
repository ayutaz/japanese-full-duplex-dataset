import copy
import json

import pyarrow.parquet as pq
import pytest
from fixtures import conversation

from jfd import export, pipeline, source
from jfd.backends import MockBackend
from jfd.store import Store

CFG = pipeline.RunConfig(model_id="mock", model_revision="r1", adapter="lumen", max_context=4096)


@pytest.fixture
def done(tmp_path):
    cs = [source.normalize(conversation(f"c{i}"), "rev") for i in range(4)]
    with Store(tmp_path / "s.sqlite") as st:
        return pipeline.translate(cs, MockBackend(), st, CFG).done


SPLIT = {"c0": "train", "c1": "train", "c2": "validation", "c3": "test"}


def write(done, tmp_path, quarantined=None, split=SPLIT):
    out = tmp_path / "release"
    export.write_release(done, split, quarantined or {}, out)
    return out


def test_round_trip_preserves_every_row(done, tmp_path):
    out = write(done, tmp_path)
    rows = [r for f in sorted((out / "data").glob("*.parquet")) for r in pq.read_table(f).to_pylist()]
    assert {r["conversation_id"] for r in rows} == set(done)
    r = next(r for r in rows if r["conversation_id"] == "c0")
    assert [t["text_ja"] for t in r["turns"]] == [t["text_ja"] for t in done["c0"]["turns"]]
    assert r["turns"][0]["words"][0]["text"] == "Can"
    assert r["translation"]["model_id"] == "mock"


def test_debug_and_tool_result_text_never_leave_the_pipeline(done, tmp_path):
    out = write(done, tmp_path)
    export.to_jsonl(out / "data", out / "jsonl")
    blob = b"".join(p.read_bytes() for p in (out / "jsonl").glob("*.jsonl"))
    assert b"SECRET-REF" not in blob and b"prompt_tokens" not in blob


def test_jsonl_equals_parquet(done, tmp_path):
    out = write(done, tmp_path)
    export.to_jsonl(out / "data", out / "jsonl")
    n = [json.loads(x) for p in (out / "jsonl").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert len(n) == 4 and {type(r["turns"]) for r in n} == {list}


def test_verify_accepts_good_release_and_counts_quarantine(done, tmp_path):
    q = {"c9": {"unit_id": "c9:t000#s0", "flags": ["empty"]}}
    out = write(done, tmp_path, q)
    r = export.verify_release(out, expected_ids={*done, "c9"})
    assert r["errors"] == [] and (r["published"], r["quarantined"]) == (4, 1)


def mutate(done, fn):
    d = copy.deepcopy(done)
    fn(d["c0"])
    return d


def bc(c):
    return next(e for e in c["events"] if e["type"] == "backchannel")


@pytest.mark.parametrize("fn,word", [
    (lambda c: c["turns"][0].update(text_ja=""), "空訳"),
    (lambda c: bc(c).update(anchor_turn_id="c0:t999"), "参照切れ"),
    (lambda c: bc(c).update(anchor_end_char_ja=999), "接頭辞"),
    (lambda c: c["turns"][3].update(turn_id="c0:t000"), "重複"),
])
def test_verify_rejects_broken_rows(done, tmp_path, fn, word):
    out = write(mutate(done, fn), tmp_path)
    errors = export.verify_release(out, expected_ids=set(done))["errors"]
    assert any(word in e for e in errors), errors


def test_verify_reports_missing_conversations(done, tmp_path):
    out = write(done, tmp_path)
    assert any("欠落" in e for e in export.verify_release(out, expected_ids={*done, "lost"})["errors"])


def test_verify_compares_source_text_with_original(done, tmp_path):
    out = write(mutate(done, lambda c: c["turns"][0].update(text_en="Tampered")), tmp_path)
    origin = {cid: [t["text_en"] for t in c["turns"]] for cid, c in done.items()}
    errors = export.verify_release(out, expected_ids=set(done), source_texts=origin)["errors"]
    assert any("原文" in e for e in errors)


def test_existing_release_is_not_overwritten(done, tmp_path):
    write(done, tmp_path)
    with pytest.raises(FileExistsError):
        write(done, tmp_path)
