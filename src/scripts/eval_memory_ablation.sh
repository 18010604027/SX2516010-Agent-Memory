#!/usr/bin/env bash
# Quick memory-ablation comparison for the HGMem/magmem agent.
#
# Trains memory on a few train games, freezes it, then evaluates the SAME magmem
# pipeline on the test games twice:
#   - Arm NOMEM: empty memory dir, read-only  (clean no-memory control)
#   - Arm MEM:   trained memory dir, read-only (memory module enabled)
# Only the retrieved memory content differs between arms, so the score/behavior
# gap isolates the memory module's contribution.
#
# Usage: bash scripts/eval_memory_ablation.sh [TAG] [MAX_STEPS]
set -euo pipefail

# If a proxy is needed for the API endpoint, configure ALL_PROXY/all_proxy in
# the shell before running this script. No local proxy address is hard-coded.
if [[ -n "${ALL_PROXY:-}" ]]; then
  export all_proxy="${ALL_PROXY}"
fi

TAG="${1:-abl}"
MAX_STEPS="${2:-30}"
MAX_TOKENS=1024
OUT="real_runs/${TAG}"
mkdir -p "${OUT}"

TRAIN=(data/complex_cooking_20/train/game_01.z8 data/complex_cooking_20/train/game_02.z8 data/complex_cooking_20/train/game_03.z8)
TEST=(data/complex_cooking_20/test/game_01.z8 data/complex_cooking_20/test/game_02.z8 data/complex_cooking_20/test/game_03.z8)

COMMON=(--agent magmem --planner-agent heuristic --critic-agent heuristic --max-tokens "${MAX_TOKENS}" --max-steps "${MAX_STEPS}")

echo "=== TRAIN (write memory on ${#TRAIN[@]} train games) $(date +%H:%M:%S) ==="
rm -rf "${OUT}/train_memory" "${OUT}/empty_memory"
python -B src/scripts/run_textworld_llm.py "${COMMON[@]}" \
  --games "${TRAIN[@]}" \
  --output "${OUT}/train.jsonl" \
  --memory-dir "${OUT}/train_memory"

echo "=== TEST arm NOMEM (empty memory, read-only) $(date +%H:%M:%S) ==="
python -B src/scripts/run_textworld_llm.py "${COMMON[@]}" \
  --games "${TEST[@]}" \
  --output "${OUT}/test_nomem.jsonl" \
  --memory-dir "${OUT}/empty_memory" \
  --read-only-memory

echo "=== TEST arm MEM (trained memory, read-only) $(date +%H:%M:%S) ==="
python -B src/scripts/run_textworld_llm.py "${COMMON[@]}" \
  --games "${TEST[@]}" \
  --output "${OUT}/test_mem.jsonl" \
  --memory-dir "${OUT}/train_memory" \
  --reuse-memory --read-only-memory

echo "=== SUMMARY $(date +%H:%M:%S) ==="
python -B src/scripts/summarize_ablation.py "${OUT}/test_nomem.jsonl" "${OUT}/test_mem.jsonl"
echo "=== DONE $(date +%H:%M:%S) ==="
