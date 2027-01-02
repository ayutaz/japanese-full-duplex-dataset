# リリース履歴

## コードとデータの対応

| データの版 | コードの版 | 原典 revision | 状態 |
|---|---|---|---|
| [音声版 v1.0 `10681adb3286`](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Speech) | 0.3.0 | `39f5397514e2`（テキスト版 v1.1 から作成） | 2027-01-02 公開（3,064 会話、597.5 時間、手動承認制） |
| [v1.1 `91fe7de6a00b`](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Text) | 0.2.0 | `39f5397514e2` | 2027-01-01 更新（195 会話の訳 2,440 件を訳し直し） |
| [v1.0 `576df4fb0fec`](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Text/tree/v1.0) | 0.1.0 | `39f5397514e2` | 2027-01-01 公開（3,064 会話、手動承認制） |

## 0.3.0（2027-01-02）
- 日本語音声版: 訳文からの音声の生成、聞き直しと声の照合による検査、語の時刻、ステレオの組み立て（`src/jfd/speech/`、`scripts/speech_all.sh`）
- 音声版の配布データの書き出し・全件検査・公開（`python -m jfd.speech.release`）
- 途中で止まった送信の続き（`resume`）。手動承認を確かめて公開してから、足りないファイルだけを送る
- 文書を、公開済みのテキスト版と音声版に合わせて更新

## 0.2.0（2027-01-01）
- 指定した単位だけを注意書き付きで訳し直し、残りの訳を前の設定から引き継ぐ（`jfd translate --fixes --carry-from`）
- 割り込みで切れた発話の訳が文として閉じていることを見つける検査 `cut_completed`（検査 v4）
- 公開中のデータセットを、想定した revision のときだけ更新し、版のタグを付ける（`jfd release --update-from`）
- 原典のファイル一覧の受信が途中で切れたら取り直す
- Dataset Card の翻訳モデル欄の表示を修正

## 0.1.0（2027-01-01）
- 原典の取得・正規化・分割、翻訳、検証、比較、公開前検査、遠隔操作の最初の実装
- 他言語の文字の混入を見つける検査 `foreign` を追加（検査 v3）
