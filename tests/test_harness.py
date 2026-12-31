"""Claude Code 用フックを、実際と同じ標準入力の JSON で確かめる。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
HOOK = ROOT / ".claude" / "hooks" / "harness.py"
pytestmark = pytest.mark.skipif(not (ROOT / ".claude").exists(), reason="GPU サーバーには .claude を送らない")


def hook(name, payload, cwd=ROOT, **env):
    r = subprocess.run([sys.executable, HOOK, name], input=json.dumps(payload), capture_output=True, text=True,
                       env={**os.environ, "CLAUDE_PROJECT_DIR": str(cwd), **env}, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout) if r.stdout.strip() else {}


def decision(command):
    out = hook("guard", {"tool_name": "Bash", "tool_input": {"command": command}})
    return out.get("hookSpecificOutput", {}).get("permissionDecision")


@pytest.mark.parametrize("cmd", [
    "pip install numpy", "cd x && python3 -m pip install numpy", "uv pip install numpy",
    "cat .env", "grep KEY ./.env", "sudo mkfs.ext4 /dev/vdb", "rsync -a --delete src/ host:dst/",
])
def test_forbidden_commands_are_denied(cmd):
    assert decision(cmd) == "deny"


@pytest.mark.parametrize("cmd", [
    "git push origin main", "uv run jfd release --release r --confirm ayousanz/X", "huggingface-cli upload a b",
    "hf upload a b", "curl -X POST https://api.cloudrift.ai/api/v1/instances/rent -d '{}'",
    "curl https://api.cloudrift.ai/api/v1/volumes/delete", "git add -f data/raw",
])
def test_outward_or_costly_commands_ask_the_user(cmd):
    assert decision(cmd) == "ask"


@pytest.mark.parametrize("cmd", [
    "uv add numpy", "uv run pytest", "cat .env.example", "git status", "uv run jfd release --release r",
    "scripts/remote status", "curl https://api.cloudrift.ai/api/v1/instances/list", "echo 'pip install は使わない'",
    "git check-ignore .env",
])
def test_ordinary_commands_pass_without_decision(cmd):
    assert decision(cmd) is None


@pytest.fixture
def repo(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", tmp_path, *a], check=True, capture_output=True)

    git("init")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    return tmp_path


def test_commit_with_staged_secret_is_denied_without_showing_it(repo):
    secret = "hf_" + "a" * 34
    (repo / "note.txt").write_text(secret)
    subprocess.run(["git", "-C", repo, "add", "note.txt"], check=True)
    out = hook("guard", {"tool_name": "Bash", "tool_input": {"command": "git commit -m x"}}, cwd=repo)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert secret not in json.dumps(out) and "note.txt" in json.dumps(out, ensure_ascii=False)


def test_commit_checks_the_staged_version_not_the_working_file(repo):
    (repo / "note.txt").write_text("hf_" + "a" * 34)
    subprocess.run(["git", "-C", repo, "add", "note.txt"], check=True)
    (repo / "note.txt").write_text("clean")
    out = hook("guard", {"tool_name": "Bash", "tool_input": {"command": "git commit -m x"}}, cwd=repo)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_stop_blocks_on_failure_once_then_lets_go(repo):
    out = hook("stop", {"stop_hook_active": False}, cwd=repo, JFD_HARNESS_CHECK="echo broken; false")
    assert out["decision"] == "block" and "broken" in out["reason"]
    again = hook("stop", {"stop_hook_active": True}, cwd=repo, JFD_HARNESS_CHECK="echo broken; false")
    assert "decision" not in again and "systemMessage" in again


def test_stop_runs_checks_only_when_code_changed(repo):
    log = repo / "log"
    check = f"echo ran >> {log}"
    for _ in range(2):
        assert hook("stop", {}, cwd=repo, JFD_HARNESS_CHECK=check) == {}
    assert log.read_text().count("ran") == 1
    (repo / "src" / "a.py").write_text("x = 2\n")
    hook("stop", {}, cwd=repo, JFD_HARNESS_CHECK=check)
    assert log.read_text().count("ran") == 2


def test_post_edit_reports_lint_errors_for_python_only(tmp_path):
    bad = ROOT / "tests" / "_lint_probe.py"
    try:
        bad.write_text("import os\n")
        out = hook("post-edit", {"tool_name": "Write", "tool_input": {"file_path": str(bad)}})
        assert "F401" in out["hookSpecificOutput"]["additionalContext"]
    finally:
        bad.unlink()
    assert hook("post-edit", {"tool_name": "Write", "tool_input": {"file_path": str(ROOT / "README.md")}}) == {}


def test_session_start_reports_state_but_never_the_key(repo):
    (repo / ".env").write_text("CLOUDRIFT_API_KEY=" + "0f" * 32 + "\n")
    out = hook("session-start", {"source": "startup"}, cwd=repo, JFD_HARNESS_SETUP="true", JFD_HOST="no-such-alias")
    text = out["hookSpecificOutput"]["additionalContext"]
    assert "設定済み" in text and "0f0f" not in text and "docs/STATUS.md" in text


def test_settings_register_every_hook_and_protect_env():
    s = json.loads((ROOT / ".claude" / "settings.json").read_text())
    text = json.dumps(s["hooks"])
    assert all(f"harness.py {n}" in text.replace('\\"', "") for n in ("session-start", "guard", "post-edit", "stop"))
    assert "Read(./.env)" in s["permissions"]["deny"]


@pytest.mark.parametrize("path", sorted((ROOT / ".claude" / "skills").glob("*/SKILL.md")), ids=lambda p: p.parent.name)
def test_skills_have_matching_name_and_trigger(path):
    head = path.read_text().split("---")[1]
    assert f"name: {path.parent.name}" in head and "description: " in head
