"""Claude Code のフック。`uv run --no-sync` で起動し、依存関係の同期前でも動くよう標準ライブラリだけを使う。

guard は文字列の照合で、うっかりを防ぐためのもの。安全境界ではない。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2])
STATE = ROOT / ".claude" / ".state"
CHECK = "uv run --frozen ruff check . .claude/hooks scripts/remote && uv run --frozen pytest"
# コマンドの先頭（行頭、; & | の直後、sudo の後）だけを見る。引用文中の語には反応しない。
AT = r"(?:^|[;&|\n]\s*)(?:sudo\s+)?"
DENY = [
    (AT + r"(?:uv\s+)?(?:python[\d.]*\s+-m\s+)?pip[\d.]*\s+install\b", "ライブラリは uv add で管理します。"),
    (AT + r"(?:cat|less|more|head|tail|grep|rg|sed|awk|bat|strings|xxd|cp|source|\.)\s[^;&|\n]*"
          r"(?<![\w.-])(?:\S*/)?\.env(?![\w.])", ".env の値を出力・複製しません。"),
    (AT + r"mkfs\b", "既存ディスクの初期化は禁止です。必要ならユーザーが実行します。"),
    (AT + r"rsync\b[^;&|\n]*\s--delete", "rsync --delete は使いません。scripts/remote sync を使ってください。"),
]
# 引用文と heredoc の中（ssh 先で動かすコマンドなど）を除いた文字列に当てる。
DIRECT_PYTHON = [
    (AT + r"(?:\w+=(?:''|\S)*\s+)*(?:[^\s;&|]*/)?python[\d.]*(?![\w./-])",
     "Python は uv で実行します。`uv run python ...` を使ってください。"),
]
ASK = [
    (AT + r"git\s+(?:-C\s+\S+\s+)?push\b", "GitHub への公開です。"),
    (r"\bjfd\s+release\b[^;&|\n]*--confirm", "Hugging Face への公開です。"),
    (AT + r"(?:hf|huggingface-cli)\s+(?:upload|repos?\s+(?:create|delete))", "Hugging Face への公開・変更です。"),
    (r"api\.cloudrift\.ai\S*/(?:rent|terminate|stop|start|pause|resume|reset|create|delete|update)\b",
     "CloudRift の課金や他の VM に影響する操作です。"),
    (AT + r"git\s+add\s+[^;&|\n]*(?:-f\b|--force\b)", "Git 管理外のファイルを追加しようとしています。"),
]


def emit(event: str, **fields) -> None:
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event, **fields}}, ensure_ascii=False))


def run(cmd: list, timeout: float = 20, **kw) -> str:
    try:
        r = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="ignore",
                           timeout=timeout, **kw)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def staged_secrets() -> list:
    """コミットされる版（index）を検査する。値は返さない。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from jfd.release import scan_text

    names = [n for n in run(["git", "diff", "--cached", "--name-only", "--diff-filter=d", "-z"]).split("\0") if n]
    hits = [h for n in names for h in scan_text(run(["git", "show", f":{n}"]), n)]
    return [f"{h['file']}:{h['line']} ({h['type']})" for h in hits]


def unquoted(cmd: str) -> str:
    """heredoc の本文を消し、引用符で囲まれた部分を '' に置き換える。"""
    cmd = re.sub(r"(?s)(<<-?\s*(['\"]?)(\w+)\2[^\n]*)\n.*?(?:^\s*\3$|\Z)", r"\1", cmd, flags=re.M)
    return re.sub(r"""(?s)'[^']*'|"(?:\\.|[^"\\])*\"""", "''", cmd)


def guard(data: dict) -> None:
    cmd = data.get("tool_input", {}).get("command", "")
    for rules, verdict, text in ((DENY, "deny", cmd), (DIRECT_PYTHON, "deny", unquoted(cmd)), (ASK, "ask", cmd)):
        for pattern, why in rules:
            if re.search(pattern, text):
                return emit("PreToolUse", permissionDecision=verdict, permissionDecisionReason=why)
    if re.search(AT + r"git\s+(?:-\S+\s+\S+\s+)*commit\b", cmd):
        hits = staged_secrets()
        if hits:
            emit("PreToolUse", permissionDecision="deny",
                 permissionDecisionReason="秘密情報の疑いがあるためコミットを止めました: " + ", ".join(hits[:5]))


def post_edit(data: dict) -> None:
    path = data.get("tool_input", {}).get("file_path", "")
    if not path or not Path(path).resolve().is_relative_to(ROOT.resolve()):
        return
    if not (path.endswith(".py") or path.endswith("scripts/remote")):
        return
    r = subprocess.run(["uv", "run", "--frozen", "ruff", "check", "--output-format", "concise", path], cwd=ROOT,
                       capture_output=True, text=True, timeout=30)
    if r.returncode:
        emit("PostToolUse", additionalContext="ruff の指摘:\n" + r.stdout[-2000:])


def fingerprint() -> str:
    """テスト結果に影響するファイルの内容。"""
    h = hashlib.sha256()
    names = run(["git", "ls-files", "-co", "--exclude-standard", "-z", "--",
                 "src", "tests", "scripts", ".claude", "pyproject.toml", "uv.lock", ":(exclude).claude/.state"])
    for n in sorted(x for x in names.split("\0") if x):
        p = ROOT / n
        if p.is_file():
            h.update(n.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def stop(data: dict) -> None:
    now, saved = fingerprint(), STATE / "checked"
    if saved.exists() and saved.read_text() == now:
        return
    try:
        r = subprocess.run(["sh", "-c", os.environ.get("JFD_HARNESS_CHECK", CHECK)], cwd=ROOT, capture_output=True,
                           text=True, stdin=subprocess.DEVNULL, timeout=150)
        ok, out = r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        ok, out = False, "検査が 150 秒以内に終わりませんでした"
    if ok:
        STATE.mkdir(parents=True, exist_ok=True)
        saved.write_text(now)
    elif data.get("stop_hook_active"):
        # 一度差し戻しても直らない場合は止めない。失敗をユーザーに見せる。
        print(json.dumps({"systemMessage": "lint またはテストが失敗したままです"}, ensure_ascii=False))
    else:
        print(json.dumps({"decision": "block", "reason": "lint またはテストが失敗しています。直すか、直せない理由を"
                          "報告してください。\n" + out}, ensure_ascii=False))


def session_start(data: dict) -> None:
    lines = ["# japanese-full-duplex-dataset の現在の状態（起動時に自動取得）"]
    setup = os.environ.get("JFD_HARNESS_SETUP", "uv sync --frozen --quiet")
    try:
        ok = subprocess.run(["sh", "-c", setup], cwd=ROOT, capture_output=True, stdin=subprocess.DEVNULL,
                            timeout=90).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    lines.append(f"- Python 環境: {'uv.lock と同期済み' if ok else '同期に失敗。uv sync --frozen を確認'}")
    lines.append(f"- Git: {run(['git', 'branch', '--show-current']) or '?'}、未コミット "
                 f"{len(run(['git', 'status', '--porcelain']).splitlines())} 件")
    ready = (ROOT / "data" / "work" / "stats.json").exists()
    lines.append("- 原典の前処理: " + ("済み" if ready else "未実施（uv run jfd download && uv run jfd prepare）"))
    env = ROOT / ".env"
    has_key = env.exists() and re.search(r"(?m)^CLOUDRIFT_API_KEY=\S", env.read_text(errors="ignore"))
    lines.append(f"- CloudRift API キー: {'設定済み' if has_key else '未設定'}（値は読まない）")
    host = os.environ.get("JFD_HOST", "cloudrift-jfd")
    m = re.search(r"(?m)^hostname (\S+)", run(["ssh", "-G", host], timeout=5))
    if not m or m.group(1) == host:
        lines.append(f"- GPU サーバー: SSH の {host} が未設定（docs/cloudrift.md）")
    else:
        jobs = run([sys.executable, "scripts/remote", "status"], timeout=20)
        lines.append("- GPU サーバーのジョブ: " + (" ".join(jobs.split()) or "接続できないか、まだ sync していない"))
    lines.append("- 進捗と次のコマンド: docs/STATUS.md")
    emit("SessionStart", additionalContext="\n".join(lines))


if __name__ == "__main__":
    {"guard": guard, "post-edit": post_edit, "stop": stop, "session-start": session_start}[sys.argv[1]](
        json.load(sys.stdin))
