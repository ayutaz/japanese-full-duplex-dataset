# 権利の確認

確認日: 2026-12-31（音声版のモデルは 2027-01-01）。公開したテキスト版の訳はすべて gemma-4-31B-it によるもので、ほかの翻訳モデルは比較にだけ使いました。法的助言ではありません。

| 対象 | 固定した版 | 表示 | 出力の公開・再配布・学習利用 | 判断 |
|---|---|---|---|---|
| [JOSIE-Live-0-Duplex-422H](https://huggingface.co/datasets/josie-labs/JOSIE-Live-0-Duplex-422H) | `39f5397514e2` | CC BY 4.0 | 表示を条件に翻案・再配布・商用利用が可能 | 利用可。下の注意あり |
| [Qwen-MT-Lumen](https://huggingface.co/ATH-MaaS/Qwen-MT-Lumen) | `3bf800fcf95d` | Apache-2.0 | 出力を制限する条項なし | 利用可 |
| [Qingqiu-MT-9B](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B) | `82385ebe3238` | Apache-2.0（元の Qwen3.5-9B の表示も記載） | 同上 | 利用可 |
| [gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | `842da3794eaa` | Apache-2.0（[本文](https://ai.google.dev/gemma/docs/gemma_4_license)） | 同上 | 利用可 |
| [llm-jp-4.2-8b-thinking](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking) | `505077473272` | Apache-2.0（モデルカード。リポジトリに LICENSE ファイルはなし） | 同上 | 利用可 |
| [plamo-3-translate-31b](https://huggingface.co/pfnet/plamo-3-translate-31b) | `cc92b5b3ba84` | PLaMo Community License | 第5条3項: 出力で学習したモデルは派生モデルとして同契約の対象。4項: 学習用に公開する場合はその旨の表示が必要 | **保留**。追加制限なしの CC BY 4.0 と両立しない |
| Claude（Anthropic） | – | 規約 | [利用ポリシー](https://www.anthropic.com/legal/aup)（2026-12-08 発効）が事前承認のない出力の学習利用を禁止。[商用規約](https://www.anthropic.com/legal/commercial-terms) D.4 が競合モデルの学習と第三者によるその支援を禁止 | **承認が確認できるまで不使用** |

重みはこのリポジトリで再配布しません。`jfd fetch --model <名前>` が上の版を取得します。
`src/jfd/release.py` の `APPROVED` にないモデルの訳が 1 件でもあれば、公開処理は止まります。

### 音声版で使うモデル

| 対象 | 版 | ライセンス | 用途 |
|---|---|---|---|
| [Irodori-TTS v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | `041d283300ab` | MIT | 助手の声の作成 |
| [DeNA 4 ステップ版](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step) | `a18e2a2f2139` | MIT | 音声の生成 |
| [DeNA の軽いデコーダー](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder) | `6f0939ff6f9b` | MIT | 同上 |
| [Irodori-TTS の公式コード](https://github.com/Aratako/Irodori-TTS) | `ee0d11b34364` | MIT | 実行環境。電子透かしを自動で入れる |
| [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) | `c07281df297b` | Apache-2.0 | 語の時刻 |
| [whisper-large-v3](https://huggingface.co/openai/whisper-large-v3)、[kana-whisper](https://huggingface.co/sbintuitions/kana-whisper) | `06f233fe06e7`、`88ecb3d79c58` | Apache-2.0、MIT | 読みの検査だけ |

出力の利用を制限する記載は見つからず、2027-01-01 にユーザーが公開に使うと決定した。2027-01-02 に音声版 v1.0 として公開済み。学習に使われた音声の出所は公開されていないので、
Dataset Card にその事実、合成音声であること、透かしが入っていることを書いた。声はすべて説明文から合成し、実在の話者を複製しない。
`src/jfd/speech/tts.py` の差し込み部分は、DeNA のモデルカード（MIT）の手順による。

## 原典についての未確認事項

原典の全 3,064 会話は、`generation_config` に生成モデルとして `anthropic/claude-haiku-5-5` を記録しています
（ツール委任 1,379 件も同じ）。JOSIE Labs がどのような条件で生成し、CC BY 4.0 で公開したかは公開資料から確認できません。
原典が Claude 製であることは、こちらが Claude で翻訳してよい根拠にはなりません。

訳文の品質確認（モデル選びと問題の発見）には Claude Code を使います。訳文は作らず、採点や指摘は公開データにも学習データにも入れません。

この点は公開後も未確認のままで、JOSIE Labs に問い合わせることを推奨します。両方の Dataset Card に、生成モデルの事実を記載しています。

## 公開しない項目

ツールの結果本文、プログラム、検索語、参照元の題名と URL。第三者のウェブ情報に由来する可能性があるためです。

## 依存コード

実行時に `uv.lock` の版を取得し、このリポジトリには含めません。Lumen の公式推論コードは読んで設定値
（貪欲法、再生成時の `repetition_penalty=1.3` と `frequency_penalty=0.5`）を参照しましたが、コードは取り込んでいません。
