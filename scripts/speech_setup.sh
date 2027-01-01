#!/bin/sh
# GPU サーバーで音声版の環境を作る。リポジトリの直下で、scripts/remote sync のあとに実行する。
# Irodori-TTS は公式の lock のまま別の環境に入れ、検査と組み立てはこのリポジトリの環境で動かす。
set -eu
export PATH="$HOME/.local/bin:$PATH" UV_PYTHON_PREFERENCE=only-managed
IRODORI="${JFD_IRODORI:-$HOME/irodori-tts}"
REV=ee0d11b343646317a147f5ffc7afc01452ed309b
mkdir -p logs
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/0.11.19/install.sh | sh
(
  [ -d "$IRODORI" ] || git clone -q https://github.com/Aratako/Irodori-TTS "$IRODORI"
  git -C "$IRODORI" checkout -q "$REV"
  cd "$IRODORI" && uv sync -q --locked --python 3.12 --extra cu128
) & a=$!
uv sync -q --locked --python 3.12 --group speech & b=$!
# 重みの取得は環境を待たずに始める
# 取得した版が表と違えば止める（実行時はオフラインで、取得済みの main を読む）
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
get() { uvx -q --from huggingface-hub hf download "$1" --quiet --exclude "*.msgpack" --exclude "*.onnx" \
  --exclude "*fp32*" --exclude "samples/*" --exclude "flax*" --exclude "tf_*" \
  $([ "$1" = openai/whisper-large-v3 ] && echo "--exclude pytorch_model.bin") > "logs/dl-$(basename "$1").log" 2>&1
  [ "$2" = - ] || [ -d "$HUB/models--$(echo "$1" | sed 's|/|--|')/snapshots/$2" ] || { echo "版が違います: $1" >&2; return 1; }; }
pids=""
while read -r repo rev; do get "$repo" "$rev" & pids="$pids $!"; done <<LIST
Aratako/Irodori-TTS-v5-Small 041d283300abd513046421c706165700e0b2c1dd
Aratako/Semantic-DACVAE-Japanese-32dim 2ad9673b0a5e8c81a387e50fe5a83b5d9af97444
dena-ai/Irodori-TTS-v5-Small-PDD-4step a18e2a2f21398e3b870af86110804d551a6d216c
dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder 6f0939ff6f9b87319d0d813390e1b08f8cdf64b1
sony/silentcipher -
openai/whisper-large-v3 06f233fe06e710322aca913c1bc4249a0d71fce1
sbintuitions/kana-whisper 88ecb3d79c5846cb4fcf76f4107b84c8fa2acd82
Qwen/Qwen3-ForcedAligner-0.6B-hf c07281df297b9905d24a508279258cccf987a064
microsoft/wavlm-base-plus-sv feb593a6c23c1cc3d9510425c29b0a14d2b07b1e
alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech 7a28165f33e1dbb37adbce09c0a9afcd6095dd4d
LIST
for p in $a $b $pids; do wait "$p"; done
echo "setup ok"
