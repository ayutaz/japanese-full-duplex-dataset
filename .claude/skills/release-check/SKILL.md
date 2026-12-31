---
name: release-check
description: データセットを Hugging Face に公開する前の検証や dry-run、GitHub への push、公開後の確認をするときに使う。「公開して」「アップロードして」「リリースして」「push して」のとき、実行前に読む。
---

# 公開前の確認

## GitHub
1. `uv run ruff check . .claude/hooks scripts/remote`、`uv run pytest`、`uv run python scripts/scan_secrets.py` を通す。
2. 原典の本文、`data/`、`runs/`、`.env` が含まれないことを `git status` で確かめる。
3. push はユーザーが頼んだときだけ。force push はしない。

## Hugging Face
1. `scripts/remote pull <ジョブ> --release` で Mac に取得する。公開の認証は Mac だけで使う。
2. `uv run jfd verify --release <場所>` のエラーが 0 件であること。隔離した会話の件数と理由も報告する。
3. `uv run jfd release --release <場所>`（dry-run）で、ファイル一覧・サイズ・ハッシュ・権利の確認結果をユーザーに見せる。
4. **ユーザーが公開先の名前を挙げて承認したときだけ** `--confirm <所有者/名前>` を付ける。非公開で作られ、既存データは上書きされない。
5. 再読み込みして件数とスキーマを確かめ、承認を得てから公開設定に変える。
6. ログインしていない状態で再取得し、URL と revision を報告する。
7. `CHANGELOG.md` の対応表と `docs/STATUS.md` を更新する。
