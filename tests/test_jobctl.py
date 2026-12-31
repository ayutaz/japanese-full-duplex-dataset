"""ジョブ管理は標準ライブラリだけで動くので、実プロセスで確かめる。"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

CTL = Path(__file__).parents[1] / "src/jfd/jobctl.py"


def ctl(root, *args, check=True):
    r = subprocess.run([sys.executable, CTL, "--root", root, *args], capture_output=True, text=True, timeout=30)
    if check:
        assert r.returncode == 0, r.stderr
    return r


def status(root, job):
    return json.loads(ctl(root, "status", job).stdout)


def wait_for(root, job, *states):
    for _ in range(100):
        s = status(root, job)
        if s["state"] in states:
            return s
        time.sleep(0.05)
    raise AssertionError(s)


def start(root, job, code, *extra):
    return ctl(root, "start", job, "--launcher", "session", *extra, "--", sys.executable, "-c", code, check=False)


def test_exit_code_and_log_are_recorded(tmp_path):
    assert start(tmp_path, "j1", "print('hello'); raise SystemExit(7)").returncode == 0
    s = wait_for(tmp_path, "j1", "failed")
    assert s["exit_code"] == 7 and s["heartbeat"] > 0
    assert "hello" in ctl(tmp_path, "logs", "j1").stdout


def test_second_job_is_refused_while_one_is_running(tmp_path):
    start(tmp_path, "a", "import time; time.sleep(30)")
    wait_for(tmp_path, "a", "running")
    r = start(tmp_path, "b", "pass")
    assert r.returncode != 0 and "a" in r.stderr
    ctl(tmp_path, "stop", "a")


def test_stop_only_kills_the_target_job(tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        start(tmp_path, "a", "import time; time.sleep(30)")
        pid = wait_for(tmp_path, "a", "running")["pid"]
        ctl(tmp_path, "stop", "a")
        assert wait_for(tmp_path, "a", "stopped")["state"] == "stopped"
        assert other.poll() is None
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        other.kill()


def test_job_gets_time_to_save_on_stop(tmp_path):
    out = tmp_path / "saved"
    code = (f"import signal,time,sys\nsignal.signal(signal.SIGTERM, lambda *a: (open({str(out)!r},'w').write('ok'), "
            "sys.exit(3)))\nprint('ready', flush=True)\ntime.sleep(30)")
    start(tmp_path, "a", code)
    for _ in range(100):
        if "ready" in ctl(tmp_path, "logs", "a").stdout:
            break
        time.sleep(0.05)
    ctl(tmp_path, "stop", "a")
    assert out.read_text() == "ok"


def test_dead_supervisor_is_reported_as_lost_not_running(tmp_path):
    d = tmp_path / "jobs" / "x"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps(
        {"job": "x", "state": "running", "supervisor_pid": 999999, "supervisor_id": "gone", "pid": 999999,
         "heartbeat": 1}))
    assert status(tmp_path, "x")["state"] == "lost"


def test_job_name_cannot_escape_root(tmp_path):
    assert start(tmp_path, "../evil", "pass").returncode != 0


def test_job_id_is_not_reused(tmp_path):
    start(tmp_path, "a", "pass")
    wait_for(tmp_path, "a", "done")
    assert start(tmp_path, "a", "pass").returncode != 0
