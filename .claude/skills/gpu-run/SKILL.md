---
name: gpu-run
description: CloudRift などの GPU サーバーで翻訳ジョブを準備・起動・監視・再開・停止するときに使う。「GPU につないで」「試走して」「全件回して」「ジョブの状況は」「VM を用意した」など、scripts/remote を使う作業の前に読む。
---

# GPU サーバーでの実行

下の順番はテキスト版の翻訳のもの。音声版の作成は `docs/speech.md` の手順（`scripts/speech_setup.sh`、`speech_run.sh`、`speech_all.sh`）で行い、承認と終了時の報告は同じ決まりに従う。

手順の詳細は `docs/cloudrift.md`。操作は必ず `scripts/remote` を使う（uv 経由で起動するので、`python3` を付けずそのまま実行する）。

## 始める前に
1. `scripts/remote check` を実行する。`problems` が空でなければ進まない。
2. 永続ボリュームが無い場合は、`JFD_ALLOW_EPHEMERAL` と保存先の環境変数をユーザーに確認してから設定する。
3. 契約価格と残高をユーザーに確認する。同じアカウントの他の VM も残高を消費する。

## 順番（飛ばさない）
1. `sync` → `bootstrap`（サーバー上のテストも通ること）
2. `run prep -- sh -c "jfd download && jfd prepare"`
3. 3 会話の試走: `--split validation --limit 3 --max-hours 0.5`
4. 開発用 100 会話 → `jfd estimate` で全件の時間と費用を見積もる
5. **全件処理は、見積もりを見せて承認を得てから。** `--max-hours` か `--max-usd` と `--usd-per-hour` を必ず付ける

## 実行中
- `status` の `progress` を見る。`stale: true` は監視プロセスだけが落ちた状態、`lost` は両方落ちた状態。
- 永続ボリュームが無い間は `pull <ジョブ> --checkpoint` で途中状態を退避する。
- `paused` / `stopped` は `run <新しい名前> --resume <前の名前> -- ...` で続きから動く。
- `pull` は集計だけを取得する。訳文や原典の本文を会話に表示しない。

## 終わったら
実行時間・費用・残った警告・隔離数を実測値で報告し、`docs/STATUS.md` を更新する。
ジョブを止めても VM の課金は続くと伝える。VM の作成・停止・削除はユーザーに任せる。
