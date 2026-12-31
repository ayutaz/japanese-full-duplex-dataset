#!/usr/bin/env python3
"""GPU サーバー側のジョブ管理。標準ライブラリだけで動く（Python 3.9 以降）。

生存確認は PID ではなくファイルロックで行う。監視プロセスとジョブ本体がロックを保持するため、
PID の再利用で別プロセスを停止することがない。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HEARTBEAT = 5.0
STALE = 60.0
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def job_dir(root: Path, job: str) -> Path:
    if not NAME.fullmatch(job):
        raise SystemExit(f"ジョブ名に使えない文字があります: {job!r}")
    return root / "jobs" / job


def write_state(d: Path, **kw) -> dict:
    p = d / "state.json"
    s = json.loads(p.read_text()) if p.exists() else {}
    s.update(kw)
    tmp = d / ".state.tmp"
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1))
    os.replace(tmp, p)
    return s


def locked(d: Path) -> bool:
    if not (d / "lock").exists():
        return False
    with open(d / "lock") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def read_state(d: Path) -> dict:
    if not (d / "state.json").exists():
        raise SystemExit(f"ジョブがありません: {d.name}")
    s = json.loads((d / "state.json").read_text())
    if s["state"] in ("starting", "running") and not locked(d):
        s = json.loads((d / "state.json").read_text())  # 終了直後の書き込みを拾う
        if s["state"] == "running" or (s["state"] == "starting" and time.time() - s["heartbeat"] > 30):
            s["state"] = "lost"
    s["stale"] = s["state"] == "running" and time.time() - s["heartbeat"] > STALE
    prog = d.parents[1] / "runs" / s.get("run", d.name) / "progress.json"
    if prog.exists():
        s["progress"] = json.loads(prog.read_text())
    return s


def start(root: Path, job: str, cmd: list, launcher: str, grace: float, run: str) -> None:
    d = job_dir(root, job)
    job_dir(root, run)  # 名前の検査
    (root / "jobs").mkdir(parents=True, exist_ok=True)
    with open(root / "jobs" / ".start.lock", "w") as g:
        fcntl.flock(g, fcntl.LOCK_EX)
        for o in sorted((root / "jobs").iterdir()):
            if o.is_dir() and (o / "state.json").exists() and read_state(o)["state"] in ("starting", "running"):
                raise SystemExit(f"実行中のジョブがあります: {o.name}")
        if d.exists():
            raise SystemExit(f"ジョブ名は使用済みです: {job}")
        d.mkdir()
        (root / "runs" / run).mkdir(parents=True, exist_ok=True)
        write_state(d, job=job, run=run, state="starting", command=cmd, cwd=os.getcwd(), heartbeat=time.time(),
                    exit_code=None)
        sup = [sys.executable, os.path.abspath(__file__), "--root", str(root), "_supervise", job,
               "--grace", str(grace), "--", *cmd]
        if launcher == "auto":
            launcher = "tmux" if shutil.which("tmux") else "session"
        if launcher == "tmux":
            env = " ".join(f"{k}={shlex.quote(v)}" for k, v in os.environ.items()
                           if k in ("PATH", "HOME", "HF_HOME") or k.startswith(("JFD_", "HF_HUB_")))
            subprocess.run(["tmux", "new-session", "-d", "-s", "jfd-" + job.replace(".", "_"),
                            f"env {env} {shlex.join(sup)}"], check=True)
        else:
            subprocess.Popen(sup, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        for _ in range(200):
            if json.loads((d / "state.json").read_text())["state"] != "starting":
                break
            time.sleep(0.05)
        else:
            raise SystemExit("監視プロセスが起動しませんでした")
    print(json.dumps(read_state(d), ensure_ascii=False))


def supervise(root: Path, job: str, cmd: list, grace: float) -> None:
    d = job_dir(root, job)
    lock = open(d / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    run = json.loads((d / "state.json").read_text())["run"]
    env = {**os.environ, "JFD_RUN_DIR": str(root / "runs" / run), "PYTHONUNBUFFERED": "1"}
    with open(d / "log.txt", "ab") as log:
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True, pass_fds=(lock.fileno(),))
        except OSError as e:
            log.write(f"起動できません: {e}\n".encode())
            write_state(d, state="failed", exit_code=127, heartbeat=time.time())
            return
    write_state(d, state="running", pid=p.pid, supervisor_pid=os.getpid(), started=time.time(), heartbeat=time.time())
    beat, term = time.time(), None
    while p.poll() is None:
        now = time.time()
        if term is None and (d / "stop").exists():
            os.killpg(p.pid, signal.SIGTERM)
            term = now
        if term is not None and now - term > grace:
            os.killpg(p.pid, signal.SIGKILL)
        if now - beat >= HEARTBEAT:
            write_state(d, heartbeat=now)
            beat = now
        time.sleep(0.1)
    code = p.returncode
    state = "stopped" if term else {0: "done", 3: "paused"}.get(code, "failed")
    write_state(d, state=state, exit_code=code, finished=time.time(), heartbeat=time.time())


def stop(root: Path, job: str, wait: float) -> None:
    d = job_dir(root, job)
    s = read_state(d)
    if s["state"] in ("starting", "running"):
        (d / "stop").touch()
        if s["stale"]:
            # 監視プロセスだけが落ちた場合。ロックはジョブ本体が保持しているので PID は有効。
            os.killpg(s["pid"], signal.SIGTERM)
        end = time.time() + wait
        while time.time() < end and read_state(d)["state"] in ("starting", "running"):
            time.sleep(0.1)
    print(json.dumps(read_state(d), ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("start", "_supervise"):
        c = sub.add_parser(name)
        c.add_argument("job")
        c.add_argument("--launcher", choices=["auto", "tmux", "session"], default="auto")
        c.add_argument("--run", help="実行ディレクトリ名（既定はジョブ名。再開時に前回の名前を指定）")
        c.add_argument("--grace", type=float, default=600.0, help="SIGTERM 後、保存を待つ秒数")
    c = sub.add_parser("status")
    c.add_argument("job", nargs="?")
    c = sub.add_parser("logs")
    c.add_argument("job")
    c.add_argument("--lines", type=int, default=100)
    c = sub.add_parser("stop")
    c.add_argument("job")
    c.add_argument("--wait", type=float, default=620.0)
    # 最初の -- より後ろはジョブのコマンド。argparse には渡さない。
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a, cmd = p.parse_args(argv[:cut]), argv[cut + 1:]
    root = a.root.resolve()
    if a.cmd in ("start", "_supervise"):
        if not cmd:
            raise SystemExit("実行するコマンドがありません")
        if a.cmd == "start":
            start(root, a.job, cmd, a.launcher, a.grace, a.run or a.job)
        else:
            supervise(root, a.job, cmd, a.grace)
    elif a.cmd == "status" and a.job:
        print(json.dumps(read_state(job_dir(root, a.job)), ensure_ascii=False, indent=1))
    elif a.cmd == "status":
        ds = sorted(x for x in (root / "jobs").glob("*") if (x / "state.json").exists())
        print(json.dumps({x.name: read_state(x)["state"] for x in ds}, ensure_ascii=False, indent=1))
    elif a.cmd == "logs":
        log = job_dir(root, a.job) / "log.txt"
        print("\n".join(log.read_text(errors="replace").splitlines()[-a.lines:]) if log.exists() else "")
    else:
        stop(root, a.job, a.wait)


if __name__ == "__main__":
    main()
