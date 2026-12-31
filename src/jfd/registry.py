"""固定 revision のモデル設定。"""

from __future__ import annotations

import tomllib
from importlib.resources import files

from jfd.pipeline import RunConfig


def names() -> list[str]:
    return sorted(p.name[:-5] for p in files("jfd.data").joinpath("models").iterdir() if p.name.endswith(".toml"))


def read(name: str) -> dict:
    return tomllib.loads(files("jfd.data").joinpath("models", f"{name}.toml").read_text(encoding="utf-8"))


def load(name: str) -> dict:
    if name not in names():
        raise SystemExit(f"未知のモデル: {name}（候補: {', '.join(names())}）")
    m = read(name)
    if m.get("hold"):
        raise SystemExit(f"{name} は保留中です: {m['hold']}")
    return m


def run_config(m: dict, max_context: int | None = None, max_history: int | None = None) -> RunConfig:
    c = RunConfig(model_id=m["repo"], model_revision=m["revision"], adapter=m["adapter"],
                  max_context=max_context or m["max_context"], params=m.get("params", {}),
                  retry_params=m.get("retry_params", {}), reply_prefix=m.get("reply_prefix", ""))
    return c if max_history is None else c.replace(max_history=max_history)


def fetch(m: dict, weights: bool):
    """固定 revision だけを取得する。weights=False なら tokenizer と設定のみ。"""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    sub = f"{m['subdir']}/" if m.get("subdir") else ""
    names_ = ["*.json", "*.jinja"] + (["*.safetensors"] if weights else [])
    root = snapshot_download(m["repo"], revision=m["revision"], allow_patterns=[sub + n for n in names_],
                             ignore_patterns=["original/*", "metal/*"])
    return Path(root) / sub


def fetch_drafter(m: dict) -> None:
    """投機的デコードの補助モデルを、固定した revision で取得する。"""
    from huggingface_hub import snapshot_download

    if d := m.get("engine", {}).get("speculative_config"):
        snapshot_download(d["model"], revision=d["revision"], allow_patterns=["*.json", "*.jinja", "*.safetensors"])
