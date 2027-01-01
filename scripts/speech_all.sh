#!/bin/sh
# 使い方: scripts/speech_all.sh <テキスト版のフォルダ> <決めた声のフォルダ> <出力先>
# 全会話を区画（parquet 1 つ）ごとに作る。先の区画の生成と、できた区画の検査・組み立てを同時に進める。
# 終わった区画には .done を置く。途中で止まっても、同じコマンドで続きから動く。
set -eu
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1
REL=$(realpath "$1"); VOICES=$(realpath "$2"); mkdir -p "$3"; OUT=$(realpath "$3")
REPO=$(pwd); IRODORI="${JFD_IRODORI:-$HOME/irodori-tts}"
PARTS=$(cd "$REL/data" && ls -S -r -- *.parquet | sed 's/-of-.*//')
for p in $PARTS; do
  w="$OUT/$p"; [ -e "$w/.planned" ] && continue
  mkdir -p "$w"; rm -f "$w/plan.jsonl" "$w/convs.jsonl"
  cp -R "$VOICES/voices" "$VOICES/voices.json" "$w/"
  uv run --no-sync python -m jfd.speech.build plan "$REL" "$w" --split "$p"
  touch "$w/.planned"
done
(
  for p in $PARTS; do
    [ -e "$OUT/$p/.synth0" ] && continue
    PYTHONPATH="$IRODORI:$REPO/src" uv run --no-sync --project "$IRODORI" \
      python -m jfd.speech.tts synth "$OUT/$p" --attempt 0 > "$OUT/$p/synth0.log" 2>&1
    touch "$OUT/$p/.synth0"
  done
) & ahead=$!
trap 'kill $ahead 2> /dev/null || true' EXIT
for p in $PARTS; do
  [ -e "$OUT/$p/.done" ] && continue
  while [ ! -e "$OUT/$p/.synth0" ]; do
    kill -0 $ahead 2> /dev/null || [ -e "$OUT/$p/.synth0" ] || { echo "生成が止まりました: $p" >&2; exit 1; }
    sleep 5
  done
  sh scripts/speech_run.sh "$OUT/$p" > "$OUT/$p/run.log" 2>&1
  touch "$OUT/$p/.done"; echo "$(date +%T) done $p"
done
wait $ahead
echo "all done"
