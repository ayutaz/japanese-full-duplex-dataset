#!/bin/sh
# 使い方: scripts/speech_run.sh <作業フォルダ>   （計画を作ったあとに実行。途中で止まっても続きから動く）
set -eu
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1
W=$(realpath "$1"); REPO=$(pwd); IRODORI="${JFD_IRODORI:-$HOME/irodori-tts}"
tts() { PYTHONPATH="$IRODORI:$REPO/src" uv run --no-sync --project "$IRODORI" python -m jfd.speech.tts "$@"; }
repo() { m=$1; shift; uv run --no-sync python -m "jfd.speech.$m" "$@"; }
for k in 0 1 2 3; do
  tts synth "$W" --attempt $k
  repo check asr "$W" --attempt $k
done
repo check align "$W"
repo build assemble "$W"
