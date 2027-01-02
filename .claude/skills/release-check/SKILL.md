---
name: release-check
description: データセットを Hugging Face に公開する前の検証や dry-run、GitHub への push、公開後の確認をするときに使う。「公開して」「アップロードして」「リリースして」「push して」のとき、実行前に読む。
---

# 公開前の確認

## GitHub
1. `uv run ruff check . .claude/hooks scripts/remote`、`uv run pytest`、`uv run python scripts/scan_secrets.py` を通す。
2. 原典の本文、`data/`、`runs/`、`.env` が含まれないことを `git status` で確かめる。
3. push はユーザーが頼んだときだけ。force push はしない。

## Hugging Face（テキスト版）
1. `scripts/remote pull <ジョブ> --release` で Mac に取得する。公開の認証は Mac だけで使う。
2. `uv run jfd verify --release <場所>` のエラーが 0 件であること。隔離した会話の件数と理由も報告する。
3. `uv run jfd release --release <場所>`（dry-run）で、ファイル一覧・サイズ・ハッシュ・権利の確認結果をユーザーに見せる。
4. **ユーザーが公開先の名前を挙げて承認したときだけ** `--confirm <所有者/名前>` を付ける。非公開で作成 → 送信 → 手動承認（gated manual）とコミュニティ無効を設定 → 一致を確認 → public の順に自動で進む。既存データは上書きされない。
   公開済みのデータを更新するときは `--update-from <今の revision> --old-tag <今の版> --tag <新しい版>` も付ける。今の版が違えば止まり、前の版はタグに残る。
5. 途中で失敗したら非公開のまま止まる。原因を直してから、ユーザーに確認して続ける。
6. 承認済みのログインで再取得して件数とスキーマを確かめ、ログインなしではファイルを取れないことも確かめる。URL と revision を報告する。
7. `CHANGELOG.md` の対応表と `docs/STATUS.md` を更新する。

## Hugging Face（音声版）
手順は `docs/speech.md` の「公開」。承認と公開後の確認は、上のテキスト版と同じ決まりに従う。
1. `python -m jfd.speech.release check` のエラーが 0 件であること。
2. 送信の前に、組織の非公開データの使用量を確かめる。無料の組織は合計 100GB まで。
3. 上限で止まったら非公開のままにし、ユーザーの承認を得てから `resume` で続ける。
