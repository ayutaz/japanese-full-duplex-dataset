import numpy as np

from jfd.speech.store import RATE, Work


def test_only_failed_readings_are_retried_and_the_best_take_is_chosen(tmp_path):
    w = Work(tmp_path)
    w.append("plan.jsonl", [{"utt_id": "ab:t000#0"}, {"utt_id": "ab:t001#0"}])
    assert len(w.todo(0)) == 2
    w.append("checks/0.jsonl", [{"utt_id": "ab:t000#0", "ok": True, "err": 0, "n": 9},
                                {"utt_id": "ab:t001#0", "ok": False, "err": 5, "n": 9}])
    assert [u["utt_id"] for u in w.todo(1)] == ["ab:t001#0"]
    w.append("checks/1.jsonl", [{"utt_id": "ab:t001#0", "ok": False, "err": 7, "n": 9}])
    assert w.chosen()["ab:t001#0"]["attempt"] == 0
    assert [u["utt_id"] for u in w.todo(2)] == ["ab:t001#0"]


def test_audio_round_trip(tmp_path):
    w = Work(tmp_path)
    a = np.sin(np.arange(RATE) / 20).astype(np.float32) * 0.5
    w.save(w.take(0, "ab:t000#0"), a)
    assert np.abs(w.load(0, "ab:t000#0") - a).max() < 1e-3
