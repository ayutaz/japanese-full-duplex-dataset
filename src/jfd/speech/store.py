"""音声版の作業フォルダ。途中で止まっても、済んだ分を残して続きから動く。

convs.jsonl / plan.jsonl      対象の会話と読み上げ単位
voices/<声>.flac, voices.json 固定した参照音声と、原典の声との対応
takes/<回>/<ID>.flac          生成した音声（24kHz）
checks/<回>.jsonl             読みの検査結果
spans.jsonl                   採用した音声の語の時刻
out/<会話>.flac / .json, rows.jsonl, report.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from jfd.prepare import read_jsonl
from jfd.speech import reading

RATE = 24000
ATTEMPTS = 4


class Work:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    def rows(self, name: str) -> list[dict]:
        p = self.root / name
        return list(read_jsonl(p)) if p.exists() else []

    def append(self, name: str, rows: list[dict]) -> None:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    def take(self, attempt: int, uid: str) -> Path:
        return self.root / "takes" / str(attempt) / uid[:2] / f"{uid.replace(':', '_').replace('#', '-')}.flac"

    def save(self, path: Path, a: np.ndarray, rate: int = RATE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        sf.write(tmp, a, rate, format="FLAC", subtype="PCM_16")
        os.replace(tmp, path)

    def load(self, attempt: int, uid: str) -> np.ndarray:
        return sf.read(self.take(attempt, uid), dtype="float32")[0]

    def takes(self) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for k in range(ATTEMPTS):
            for r in self.rows(f"checks/{k}.jsonl"):
                out.setdefault(r["utt_id"], []).append({**r, "attempt": k})
        return out

    def chosen(self) -> dict[str, dict]:
        return {uid: reading.best(t) for uid, t in self.takes().items()}

    def todo(self, attempt: int) -> list[dict]:
        """この回で生成する単位。1 回目は全部、2 回目以降はまだ検査に通らないものだけ。"""
        plan = self.rows("plan.jsonl")
        if attempt == 0:
            return plan
        got = self.chosen()
        return [u for u in plan if not got[u["utt_id"]]["ok"]]
