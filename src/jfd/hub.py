"""原典の一覧取得と検証付きダウンロード。音声・Parquet は選択対象に含めない。"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HF = "https://huggingface.co"
TEXT_NAMES = {"README.md", "LICENSE", "LICENSE.md", "LICENSE.txt", "NOTICE"}


class IntegrityError(RuntimeError):
    """取得した内容が Hub のハッシュと一致しない。"""


def _get(url: str, attempts: int = 5):
    for i in range(attempts):
        try:
            return urllib.request.urlopen(url, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == attempts - 1:
                raise
        time.sleep(2**i)
    raise AssertionError("unreachable")


def fetch_bytes(url: str, attempts: int = 5) -> bytes:
    return _fetch(url, attempts)[0]


def _fetch(url: str, attempts: int = 5) -> tuple[bytes, str]:
    """(本文, Link ヘッダー)。本文の受信中に切れた場合も、最初から取り直す。"""
    for i in range(attempts):
        try:
            with _get(url) as r:
                return r.read(), r.headers.get("Link") or ""
        except (TimeoutError, ConnectionError, http.client.IncompleteRead):
            if i == attempts - 1:
                raise
        time.sleep(2**i)
    raise AssertionError("unreachable")


def list_tree(repo: str, revision: str) -> list[dict]:
    url: str | None = f"{HF}/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000"
    out: list[dict] = []
    while url:
        body, link = _fetch(url)
        out += json.loads(body)
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def select_text_files(tree: list[dict]) -> list[dict]:
    """許可リスト方式。知らない拡張子は取得しない。"""

    def ok(path: str) -> bool:
        return path in TEXT_NAMES or (
            path.startswith("recordings/") and path.endswith((".json", ".jsonl"))
        )

    return sorted((e for e in tree if e["type"] == "file" and ok(e["path"])), key=lambda e: e["path"])


def _matches(entry: dict, data: bytes) -> bool:
    if len(data) != entry["size"]:
        return False
    if entry.get("lfs"):
        return hashlib.sha256(data).hexdigest() == entry["lfs"]["oid"]
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry["oid"]


def download_file(entry: dict, root: Path, fetch: Callable[[str], bytes]) -> str:
    root = Path(root).resolve()
    dest = (root / entry["path"]).resolve()
    if not dest.is_relative_to(root):
        raise ValueError(f"保存先が範囲外です: {entry['path']}")
    if dest.exists() and _matches(entry, dest.read_bytes()):
        return "cached"
    data = fetch(entry["path"])
    if not _matches(entry, data):
        raise IntegrityError(entry["path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o444)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return "downloaded"


def download_text(repo: str, revision: str, root: Path, workers: int = 16) -> dict:
    """テキスト系ファイルだけを取得し、パス・サイズ・ハッシュの manifest を残す。"""
    entries = select_text_files(list_tree(repo, revision))

    def fetch(path: str) -> bytes:
        return fetch_bytes(f"{HF}/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(path)}")

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        status = list(ex.map(lambda e: download_file(e, root, fetch), entries))
    manifest = {
        "repo": repo,
        "revision": revision,
        "files": [
            {"path": e["path"], "size": e["size"], "hash": (e.get("lfs") or e)["oid"]} for e in entries
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return {
        "files": len(entries),
        "bytes": sum(e["size"] for e in entries),
        "downloaded": status.count("downloaded"),
        "cached": status.count("cached"),
    }
