"""ssh をローカル実行の代役に置き換え、同期・起動・状態確認・取得を通しで確かめる。"""

import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
REMOTE = ROOT / "scripts" / "remote"


@pytest.fixture
def env(tmp_path):
    fake = tmp_path / "bin" / "ssh"
    fake.parent.mkdir()
    # 引数: オプション... ホスト コマンド
    fake.write_text('#!/bin/sh\necho "$@" >> "$FAKE_SSH_LOG"\nfor last; do :; done\nexec sh -c "$last"\n')
    fake.chmod(0o755)
    return {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}", "FAKE_SSH_LOG": str(tmp_path / "ssh.log"),
            "JFD_REMOTE_ROOT": str(tmp_path / "remote"), "JFD_REMOTE_DATA": str(tmp_path / "rdata"),
            "JFD_REMOTE_PYTHON": sys.executable, "JFD_LAUNCHER": "session", "JFD_PULL_DIR": str(tmp_path / "pulled")}


def remote(env, *args, ok=True):
    r = subprocess.run([sys.executable, REMOTE, *args], env=env, capture_output=True, text=True, timeout=60)
    if ok:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


def test_sync_sends_only_allowlisted_files(env, tmp_path):
    out = json.loads(remote(env, "sync").stdout)
    snap = Path(out["path"])
    names = {str(p.relative_to(snap)) for p in snap.rglob("*") if p.is_file()}
    assert "pyproject.toml" in names and "src/jfd/cli.py" in names and "uv.lock" in names
    assert not [n for n in names if n.split("/")[0] in (".env", ".git", ".venv", ".claude", "data")]
    assert out["snapshot"] in json.loads((snap / "SNAPSHOT.json").read_text())["snapshot"]


def test_same_content_gives_same_snapshot_id(env):
    assert json.loads(remote(env, "sync").stdout) == json.loads(remote(env, "sync").stdout)


def test_run_status_logs_pull_cycle(env, tmp_path):
    remote(env, "sync")
    code = ("import os,pathlib;d=pathlib.Path(os.environ['JFD_RUN_DIR']);"
            "(d/'summary.json').write_text('{}');(d/'results.jsonl').write_text('secret text');print('worked')")
    remote(env, "run", "job1", "--", sys.executable, "-c", code)
    for _ in range(100):
        s = json.loads(remote(env, "status", "job1").stdout)
        if s["state"] == "done":
            break
        time.sleep(0.05)
    assert s["exit_code"] == 0
    assert "worked" in remote(env, "logs", "job1").stdout
    remote(env, "pull", "job1")
    got = {p.name for p in (tmp_path / "pulled" / "job1").rglob("*") if p.is_file()}
    assert "summary.json" in got and "results.jsonl" not in got


def test_unknown_or_unsafe_job_names_are_refused(env):
    assert remote(env, "status", "a;rm -rf x", ok=False).returncode != 0


def test_ssh_is_non_interactive_and_does_not_forward_agent(env):
    remote(env, "sync")
    log = Path(env["FAKE_SSH_LOG"]).read_text()
    assert "BatchMode=yes" in log and "ForwardAgent=no" in log


def test_script_starts_through_uv_from_any_directory(tmp_path):
    assert REMOTE.read_text().splitlines()[0] == "#!/usr/bin/env -S uv run --no-project python"
    r = subprocess.run([REMOTE, "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "bootstrap" in r.stdout, r.stderr


def test_script_runs_on_macos_system_python():
    r = subprocess.run(["/usr/bin/python3", "-m", "py_compile", str(REMOTE), str(ROOT / "src/jfd/jobctl.py")],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPYCACHEPREFIX": "/dev/null"})
    assert "SyntaxError" not in r.stderr


def test_checkpoint_can_be_restored_on_a_new_server_and_resumed(env, tmp_path):
    remote(env, "sync")
    make = ("import sqlite3,sys;d=sqlite3.connect(sys.argv[1]+'/state.sqlite');"
            "d.execute('create table if not exists t(x)');d.execute('insert into t values(1)');d.commit();"
            "print('rows',d.execute('select count(*) from t').fetchone()[0])")
    remote(env, "run", "a1", "--", sys.executable, "-c", make, "{run}")
    wait_done(env, "a1")
    remote(env, "pull", "a1", "--checkpoint")
    new = {**env, "JFD_REMOTE_ROOT": str(tmp_path / "remote2")}
    remote(new, "sync")
    remote(new, "restore", "a1")
    remote(new, "run", "a2", "--resume", "a1", "--", sys.executable, "-c", make, "{run}")
    wait_done(new, "a2")
    assert "rows 2" in remote(new, "logs", "a2").stdout


def test_restore_never_overwrites_existing_state(env, tmp_path):
    remote(env, "sync")
    (tmp_path / "pulled" / "a1").mkdir(parents=True)
    (tmp_path / "pulled" / "a1" / "state.sqlite").write_bytes(b"x")
    remote(env, "restore", "a1")
    assert remote(env, "restore", "a1", ok=False).returncode != 0


def wait_done(env, job):
    for _ in range(100):
        if json.loads(remote(env, "status", job).stdout)["state"] == "done":
            return
        time.sleep(0.05)
    raise AssertionError(remote(env, "logs", job).stdout)


def test_server_uses_managed_python_with_headers_and_fast_downloads():
    # サーバー標準の Python には Python.h がなく、Qwen3.5 系の GPU 処理をコンパイルできない
    text = runpy.run_path(str(REMOTE), run_name="remote")["prelude"]()
    assert "export UV_PYTHON_PREFERENCE=only-managed;" in text
    assert "export HF_XET_HIGH_PERFORMANCE=1;" in text
