# japanese-full-duplex-dataset

[![ci](https://github.com/ayutaz/japanese-full-duplex-dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/ayutaz/japanese-full-duplex-dataset/actions/workflows/ci.yml)
[![code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-green)](https://creativecommons.org/licenses/by/4.0/)

[JOSIE Labs](https://huggingface.co/josie-labs) の
[JOSIE-Live-0-Duplex-422H](https://huggingface.co/datasets/josie-labs/JOSIE-Live-0-Duplex-422H) を日本語に翻訳し、
相づち・割り込み・ターン交替の研究に使える**英日対訳テキスト**と、その訳文から合成した**日本語の対話音声**のデータセットを作るためのプログラムです。
JOSIE Labs とは無関係の非公式プロジェクトです。原典の英語音声は扱いません。

> **公開中のデータ**（どちらもダウンロードは手動承認制）。詳細は [docs/STATUS.md](docs/STATUS.md)。
> - テキスト版 v1.1: [tts-dataset/JOSIE-Live-Japanese-Text](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Text) — 全 3,064 会話を Gemma 4 31B（量子化なし）で翻訳
> - 音声版 v1.0: [tts-dataset/JOSIE-Live-Japanese-Speech](https://huggingface.co/datasets/tts-dataset/JOSIE-Live-Japanese-Speech) — 同じ会話の日本語の合成音声 597.5 時間（24kHz ステレオ、話者ごとに別チャンネル、語の時刻つき）

## 公開データを使う

どちらのページでも、利用を申請して承認されるとダウンロードできます。先に `hf auth login` でログインします。

```python
from datasets import load_dataset  # 音声版は pip install "datasets[audio]"

text = load_dataset("tts-dataset/JOSIE-Live-Japanese-Text", split="validation")
speech = load_dataset("tts-dataset/JOSIE-Live-Japanese-Speech", split="validation", streaming=True)  # 全体は 40.3GB
audio = next(iter(speech))["audio"].get_all_samples()  # audio.data は (2, サンプル数)。0 = 助手、1 = ユーザー
```

同じ会話は、両方の版で `conversation_id` と分割（train / validation / test）が同じです。

## 対象データ

原典（revision `39f5397514e2`）を再集計した値です。会話数とイベント件数は、すべて原典カードの記載と一致しました。

| 項目 | 件数 |
|---|---:|
| 会話 | 3,064（英語音声で約 422 時間） |
| 発話 | 101,522 |
| 相づち | 11,478 |
| 割り込み | 4,746 |
| ツール呼び出し | 1,379（うちエラー 166） |
| 静粛要求 | 308 |
| 待機中雑談 | 163 |
| 分割 | train 2,864 / validation 100 / test 100 |

テキスト版の 1 発話のイメージ（自作の例）:

```json
{"speaker": "user",
 "text_en": "Yesterday, I lost my job. So I need a cheap ticket.",
 "text_ja": "昨日、仕事をクビになって。だから安い切符が要るんだ。"}
{"type": "backchannel", "kind": "sympathy", "text_en": "Oh no.", "text_ja": "そんな…。",
 "anchor_prefix_ja": "昨日、仕事をクビになって。", "anchor_end_char_ja": 13}
```

## しくみ（テキスト版）

```
原典のテキスト取得（全ファイルをハッシュ照合、音声は取得しない）
 → 正規化（会話・発話・イベントを ID で対応付け）→ 重複検出・分割
 → 翻訳（公開重みモデル + vLLM、会話内は順番、会話間は並列）→ 構造検査・再生成・隔離
 → Parquet → 再読込検証 → dry-run → 公開
```

- 相づちの位置で発話を区切って訳すため、相づちは「その時点までに聞こえた日本語」の直後に必ず入ります。
- ID・参照・位置はコードが復元します。モデルには構造を書かせません。
- 訳文は SQLite に 1 バッチずつ保存され、強制終了しても続きから再開できます。

## 手元で試す（GPU・秘密情報は不要）

[uv](https://docs.astral.sh/uv/) が必要です。Python 3.12 は uv が用意します。

```bash
git clone https://github.com/ayutaz/japanese-full-duplex-dataset.git
cd japanese-full-duplex-dataset
uv sync
uv run pytest
uv run jfd download     # 約 1.3GB
uv run jfd prepare      # 正規化・再集計・分割
uv run jfd translate --model mock --run runs/mock --split test   # 模擬翻訳
```

## GPU で実行する（Linux、クラウドは問わない）

```bash
uv sync --frozen --group gpu
uv run jfd download && uv run jfd prepare
uv run jfd translate --model gemma-4-31b-it --run runs/trial --split validation --max-hours 1
uv run jfd estimate --run runs/trial --usd-per-hour 1.99
uv run jfd translate --model gemma-4-31b-it --run runs/full --max-hours 8
uv run jfd export --run runs/full --out runs/full/release
uv run jfd verify --release runs/full/release
uv run jfd release --release runs/full/release    # dry-run。--confirm を付けない限り送信しない
```

Mac から CloudRift を操作する手順は [docs/cloudrift.md](docs/cloudrift.md) にあります。

## 翻訳モデル

| モデル | ライセンス | 結果 |
|---|---|---|
| [Qwen-MT-Lumen](https://huggingface.co/ATH-MaaS/Qwen-MT-Lumen) | Apache-2.0 | 比較のみ |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) | Apache-2.0 | **採用**（量子化なし） |
| [Qingqiu-MT-9B](https://huggingface.co/WPS-Qingqiu/Qingqiu-MT-9B) | Apache-2.0 | 比較のみ |
| [LLM-jp-4.2-8B](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking) | Apache-2.0 | 比較のみ |

比較の方法と点数は [docs/comparison.md](docs/comparison.md) にあります。外部の翻訳・LLM API は使いません。採用しなかったモデルと理由は [docs/licensing.md](docs/licensing.md) にあります。

## 音声版

訳文を Irodori-TTS（DeNA の 4 ステップ版、MIT）で読み上げ、聞き直しと声の照合で検査し、不合格は作り直してから、
相づちと割り込みの位置を合わせてステレオに組み立てます。人がすべてを聴いて確かめたものではありません。
手順・使ったモデル・検査の結果は [docs/speech.md](docs/speech.md) にあります。

## Claude Code で開発する場合

このリポジトリを Claude Code で開くと、[CLAUDE.md](CLAUDE.md) と `.claude/` の設定が自動で働きます。
Claude Code を使わなくても、すべての処理は上のコマンドだけで実行できます。

| いつ | 何が動くか |
|---|---|
| 起動時 | `uv sync --frozen`、前処理と GPU ジョブの状況表示 |
| コマンドの前 | `pip install`、uv を通さない `python` の実行、`.env` の表示、秘密情報を含むコミットなどを拒否。push・公開・VM 操作は確認 |
| 編集後・終了前 | ruff / コードが変わっていればテスト |
| 作業に応じて | スキル `gpu-run`（GPU 実行）、`compare-models`（モデル比較）、`release-check`（公開前検査） |

## 文書

- [docs/schema.md](docs/schema.md) — 公開データの項目（テキスト版・音声版）
- [docs/speech.md](docs/speech.md) — 音声版の作り方と検査の結果
- [docs/STATUS.md](docs/STATUS.md) — 進捗、分かっている弱点、残りの作業
- [docs/cloudrift.md](docs/cloudrift.md) — Mac から GPU サーバーを操作する手順
- [docs/licensing.md](docs/licensing.md) — 原典・モデル・コードの権利
- [docs/comparison.md](docs/comparison.md) — モデル比較の方法と結果
- [docs/source-stats.json](docs/source-stats.json) — 原典の再集計結果
- [CONTRIBUTING.md](CONTRIBUTING.md) / [CHANGELOG.md](CHANGELOG.md)

## ライセンス

- **コード・プロンプト・設定・自作のテスト会話**: [Apache-2.0](LICENSE)
- **データセットと原典由来の集計**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)（原典の著者: JOSIE Labs）
