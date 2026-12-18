#!/usr/bin/env bash
# Run compact A-E prompts on GPU 0-3 (4 GPUs, CP=4) without overwriting baseline runs.
set -u

ROOT=/root/paddlejob/workspace/env_run/denos-s3/Vidu_S3_Avatar_Mini_test
CASES=("$@")
if [ ${#CASES[@]} -eq 0 ]; then CASES=(A B C D E); fi

cd "$ROOT/Vidu-S3" || exit 1
mkdir -p ../testcases/runs_compact

for c in "${CASES[@]}"; do
  case "$c" in
    A) IMG=../testcases/images/avatar_example.png ;;
    B) IMG=../testcases/images/半身女1.png ;;
    C) IMG=../testcases/images/半身男1.png ;;
    D) IMG=../testcases/images/半身男2.png ;;
    E) IMG=../testcases/images/半身女2.png ;;
    *) echo "unknown case $c"; continue ;;
  esac
  REF=()
  if [ "$c" = "E" ]; then
    REF=(--reference-timeline ../testcases/prompts/caseE.references.json)
  fi
  OUT=../testcases/runs_compact/case$c
  mkdir -p "$OUT"
  echo "=== compact case$c start $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=0,1,2,3 VIDU_NPROC=4 HF_HUB_OFFLINE=1 \
    PYTHON=../.venv-a800/bin/python timeout 2400 bash scripts/run_avatar.sh --variant mini \
    --model-root ../models \
    --image "$IMG" \
    --audio ../testcases/audio/case$c.wav \
    --prompt-file ../testcases/prompts_compact/case$c.json \
    "${REF[@]}" \
    --duration 30 \
    --output "$OUT/avatar.mp4" > "$OUT/run.log" 2>&1
  echo "=== compact case$c exit=$? $(date +%H:%M:%S)"
done
