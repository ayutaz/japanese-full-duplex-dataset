# 進捗（2027-01-02）

| 公開データ | 版 | revision | 内容 |
|---|---|---|---|
| [テキスト版](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Text) | v1.1 | `91fe7de6a00b` | 全 3,064 会話の英日対訳 |
| [音声版](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Speech) | v1.0 | `10681adb3286` | 同じ会話の日本語の合成音声 597.5 時間 |

どちらも public・手動承認制・コミュニティ無効。このプロジェクトで動いている GPU サーバーはない。

## テキスト版 v1.0（2026-12-31〜2027-01-01）
- 原典テキスト 3,193 ファイル（1.28GB）を取得し、全件のハッシュを照合
- 全 3,064 会話を対応エラーなしで正規化。会話数と全イベント件数がカードの記載と一致。近似重複グループは 0
- test 100 / validation 100 / train 2,864 に分割（配分どおり、不足なし）
- 翻訳・検査・再開・エクスポート・検証・比較・公開前検査・Mac からの遠隔操作を実装
- CloudRift の RTX PRO 6000（96GB）1 台で 4 モデルを比較し、Gemma 4 31B（量子化なし）に決定（[comparison.md](comparison.md)）
- Gemma で validation 100 会話を通し、隔離 0 件。実測は毎秒 5.8 単位（4,609 単位を 13 分）
- 公開先は `tts-dataset/JOSIE-Live-Japanese-Text`、public・手動承認制・コミュニティは無効に決定

- 全 124,800 単位を翻訳（5 時間 5 分、隔離 0 件）。初回に警告が出た 560 単位は自動で再生成
- 全件の集計でハングル・キリル文字・簡体字の混入を 13 単位で発見。検査 `foreign` を追加し、該当単位と、文脈が変わった後続の計 302 単位を同じ設定で訳し直した
- `jfd verify` のエラー 0 件。[Hugging Face](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Text) に公開（revision `576df4fb0fec`）。再取得した 11 ファイルのハッシュが一致し、`datasets` で 2,864 / 100 / 100 件を読めた。ログインなしではデータを取れず、コミュニティは無効
- VM は終了済み。利用は 8 時間 47 分、約 $17.5（比較と検証を含む）

## テキスト版 v1.1（2027-01-01）
- 警告の付いた訳と、切れた発話が文として閉じた訳の計 1,303 件を Claude Code で判定し、231 件を誤りとした（残りは警告の誤検出）。代わりの訳は書いていない
- 該当する 231 単位と、文脈が変わる後続の単位を、CloudRift の Gemma 4 31B（量子化なし）で訳し直した。該当単位だけ誤りの種類に応じた注意書きを足し、2 回目以降は乱数を変えた。3 回繰り返し、途中で見つかった 6 単位も加えた
- v1.0 から変わった訳は 195 会話の 2,440 件。英語・ID・時刻は全件同じ。隔離 0 件、`jfd verify` のエラー 0 件
- 判定で残った誤りは 71 件。36 件は切れた発話の軽い先取りで、意味に関わるものは 35 件（重いもの 19 件）
- 文脈だけが変わった訳から無作為に選んだ 120 件では、軽い誤訳が 4 件（3.3%）。警告のない発話にも、同じくらいの誤訳があると考えられる
- [Hugging Face](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Text) を更新（revision `91fe7de6a00b`、タグ `v1.1`）。前の版はタグ `v1.0` で読める
- VM は 89 分、約 $3 で終了済み。`scripts/remote` の check / sync / bootstrap / run / status / logs / pull / restore を本番で使った

## 音声版 v1.0（2027-01-02）
- 全 3,064 会話（597.5 時間）の日本語音声を Irodori-TTS（DeNA の 4 ステップ版）で作成。作り方と検査の結果は [speech.md](speech.md)
- [Hugging Face](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Speech) に公開（revision `10681adb3286`、タグ `v1.0`、手動承認制、コミュニティは無効）。Parquet 84 ファイルと説明文で 40.3GB。送信後に全 86 ファイルのハッシュが手元と一致
- 1 回目の送信は、組織の非公開データの上限（無料は 100GB）に当たって 75 ファイルで止まった。手動承認を先に設定して公開し、残り 11 ファイルを送った
- 人による全件の試聴と、語の時刻の人手による確認はしていない。「要確認」の印は 135 か所

## 残っている印（`quality_flags`、テキスト版 v1.1）
`negation` 590、`number` 524、`anchor_needs_review` 60、`cut_completed` 9、`foreign` 1。v1.0 の判定では、`negation` と `number` の 9 割以上が誤検出だった。

## 分かっている弱点
- 専門用語の誤訳が一部残る。切れた発話で、次の語を少し先取りする訳がある
- 相づちの約 4 割が「なるほど。」に偏る（原文の相づちも 26 種類だけ）
- 判定は自動で、人による全件の確認はしていない
- 音声は文章の読み上げなので、笑いや言いよどみをほとんど含まない。短い相づちは、読みの検査で「要確認」になりやすい（135 件のうち 89 件が 8 文字以下の相づち）

## まだのこと
- テキスト版と音声版の両方で、他の人の利用申請を承認して取得できるかの確認。Mac の Hugging Face のログインには申請一覧を読む権限がないので、承認は設定画面で行う
  1. 別のアカウントで[テキスト版](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Text)と[音声版](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Speech)のページを開き、利用を申請する
  2. 所有者がデータセットの Settings にある申請一覧で承認する
  3. 別のアカウントで `hf auth login` を実行し、データセットのページの読み込み例で、train の 2,864 会話を読めることを確かめる

## 公開に使ったファイル（Mac のみ、git 管理外）
- v1.1: `data/runs/v11/`（結果と途中状態）、`data/release/v1.1/`（公開したファイル）
- v1.0: `data/runs/full3/`、`data/release/v1-final/`
- 音声版 v1.0: `data/release/speech-v1/`（配布データ）、`data/tts/full_v1/<区画>/`（41GB）、`data/tts/full_v1/listen/index.html`（試聴ページ）、`data/tts/voices_v1/`（決めた 30 声）
