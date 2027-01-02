# 開発への参加

```bash
uv sync
uv run ruff check . .claude/hooks scripts/remote
uv run pytest
uv run python scripts/scan_secrets.py
```

- Python は `uv run` で実行します（例: `uv run python scripts/scan_secrets.py`）。
- ライブラリは `uv add` / `uv remove` で管理し、`pyproject.toml` の依存関係を手で編集しません。`uv.lock` も一緒にコミットします。
  - 実行時: `uv add <名前>` / 開発用: `uv add --dev <名前>`
  - GPU 用: `uv add --group gpu "<名前>==<版>; sys_platform == 'linux' and platform_machine == 'x86_64'"`
- テストには自作の会話だけを使います。原典の本文をテストや Issue に貼らないでください。
- 動作の変更には、先に失敗するテストを付けてください。
- 新しい翻訳モデルや音声モデルを追加するときは、出力の再配布と第三者による学習利用の条件を `docs/licensing.md` に記録してください。
- 貢献は Apache-2.0 で提供されたものとして扱います。
