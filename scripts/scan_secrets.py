"""Git に載る全ファイルと全履歴を検査する。値は表示しない。"""

import subprocess
import sys
from pathlib import Path

from jfd.release import scan_secrets, scan_text


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, errors="ignore").stdout


files = [Path(p) for p in git("ls-files", "-co", "--exclude-standard", "-z").split("\0") if p and Path(p).is_file()]
hits = scan_secrets(files) + scan_text(git("log", "--all", "-p", "--no-color"), "git history")
for h in hits:
    print(h)
print(f"{len(files)} ファイルと全履歴を検査: {len(hits)} 件")
sys.exit(bool(hits))
