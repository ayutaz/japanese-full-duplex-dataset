"""翻訳単位ごとの処理状態。1 バッチを 1 トランザクションで保存し、強制終了後も再開できる。"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class Store:
    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS units(key TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,"
            " unit_id TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('done','failed')),"
            " output TEXT NOT NULL, info TEXT NOT NULL, updated_at REAL NOT NULL)")

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc) -> None:
        self.db.close()

    def get(self, key: str) -> tuple[str, str, dict] | None:
        r = self.db.execute("SELECT status, output, info FROM units WHERE key=?", (key,)).fetchone()
        return (r[0], r[1], json.loads(r[2])) if r else None

    def put_many(self, rows: list[tuple[str, str, str, str, str, dict]]) -> None:
        now = time.time()
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO units VALUES(?,?,?,?,?,?,?)",
                [(*r[:5], json.dumps(r[5], ensure_ascii=False), now) for r in rows])
