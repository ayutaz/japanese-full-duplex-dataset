"""縦断テスト: 自作会話 → 正規化・分割 → 模擬翻訳 → 検証 → Parquet 再読込。"""

import json

import pyarrow.parquet as pq
import pytest
from fixtures import conversation

from jfd import cli


@pytest.fixture
def raw(tmp_path):
    for f in range(3):
        d = tmp_path / "raw" / "recordings" / f"folder{f}"
        d.mkdir(parents=True)
        cs = {}
        for i in range(4):
            unique = " ".join(f"topic{'klm'[f]}{'abcd'[i]}{'efgh'[n % 4]}{chr(105 + n // 4)}" for n in range(60))
            cs[f"c{f}{i}"] = conversation(f"c{f}{i}", closing=f"Bye {unique}.")
        (d / "details.json").write_text(json.dumps(cs))
    return tmp_path


def run(*args):
    return cli.main([str(a) for a in args])


def test_vertical_slice(raw, capsys):
    work = raw / "work"
    assert run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1) == 0
    assert run("translate", "--work", work, "--model", "mock", "--run", raw / "run") == 0
    assert run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel") == 0
    assert run("verify", "--work", work, "--release", raw / "rel") == 0
    rows = [r for p in (raw / "rel" / "data").glob("*.parquet") for r in pq.read_table(p).to_pylist()]
    assert len(rows) == 12
    stats = json.loads((work / "stats.json").read_text())
    assert stats["conversations"] == 12 and stats["events"]["backchannel"] == 12


def test_translate_limits_to_split_and_records_progress(raw):
    work = raw / "work"
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    split = json.loads((work / "split.json").read_text())["assignments"]
    n = sum(v == "test" for v in split.values())
    assert run("translate", "--work", work, "--model", "mock", "--run", raw / "run", "--split", "test") == 0
    s = json.loads((raw / "run" / "summary.json").read_text())
    assert s["done"] == n > 0 and s["pending"] == 0


def test_verify_fails_with_nonzero_exit_when_release_is_incomplete(raw):
    work = raw / "work"
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    run("translate", "--work", work, "--model", "mock", "--run", raw / "run", "--limit", 3)
    run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel")
    assert run("verify", "--work", work, "--release", raw / "rel") == 1


def test_model_with_unsuitable_licence_is_refused_for_release(raw):
    with pytest.raises(SystemExit):
        run("translate", "--work", raw / "work", "--model", "plamo-3-translate-31b", "--run", raw / "run")


def test_release_dry_run_refuses_unapproved_translator_and_never_uploads(raw, capsys):
    work = raw / "work"
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    run("translate", "--work", work, "--model", "mock", "--run", raw / "run")
    run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel")
    with pytest.raises(cli.release.NotApproved, match="mock"):
        run("release", "--work", work, "--release", raw / "rel", "--repo", "me/data")


def test_release_dry_run_lists_files_and_writes_cards(raw, capsys, monkeypatch):
    work = raw / "work"
    monkeypatch.setattr(cli.release, "APPROVED", {"mock"})
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    run("translate", "--work", work, "--model", "mock", "--run", raw / "run")
    run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel")
    capsys.readouterr()
    assert run("release", "--work", work, "--release", raw / "rel", "--repo", "me/data") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["uploaded"] is False and out["secrets"] == []
    assert {"README.md", "README_ja.md"} <= {f["path"] for f in out["files"]}
