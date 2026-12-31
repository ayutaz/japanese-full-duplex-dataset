# 進捗（2026-12-31）

## 済んだこと
- 原典テキスト 3,193 ファイル（1.28GB）を取得し、全件のハッシュを照合
- 全 3,064 会話を対応エラーなしで正規化。会話数と全イベント件数がカードの記載と一致。近似重複グループは 0
- test 100 / validation 100 / train 2,864 に分割（配分どおり、不足なし）
- 翻訳単位は 124,800 件。履歴なしのプロンプトは最長 617 トークンで、長さによる分割は不要
- 翻訳・検査・再開・エクスポート・検証・比較・公開前検査・Mac からの遠隔操作を実装
- Claude Code 用のルール・フック・スキルを追加し、実際の Claude Code で自動起動を確認
- 実データの test 100 会話で、模擬翻訳からエクスポートまで通ることを確認

## まだのこと
- 実モデルでの翻訳、速度・VRAM・費用の計測、モデル比較（GPU が必要）
- `VllmBackend` と `scripts/remote bootstrap` は**実機で未検証**。遠隔操作のテストは ssh の代役で実施
- Hugging Face への公開

## 決めてほしいこと
- 翻訳に Claude を使うかどうか。現状は規約上の理由で不使用（[licensing.md](licensing.md)）

## 次に実行するコマンド
VM を用意し、`~/.ssh/config` に `cloudrift-jfd` を追加したあと（[cloudrift.md](cloudrift.md)）:

```bash
export JFD_ALLOW_EPHEMERAL=1 JFD_REMOTE_ROOT=/home/riftuser/jfd/work \
  JFD_REMOTE_DATA=/home/riftuser/jfd/data JFD_REMOTE_HF_HOME=/home/riftuser/jfd/hf
scripts/remote check && scripts/remote sync && scripts/remote bootstrap
scripts/remote run prep -- sh -c "jfd download && jfd prepare"
scripts/remote run smoke-lumen -- jfd translate --model qwen-mt-lumen --run {run} --split validation --limit 3 --max-hours 0.5
```
