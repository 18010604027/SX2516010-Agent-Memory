#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/complex_cooking_20/train data/complex_cooking_20/test

for n in 0 1 2 3 4 5 6 7 8 9; do
  i="$(printf "%02d" "${n}")"
  tw-make tw-cooking \
    --recipe 3 \
    --take 3 \
    --go 9 \
    --open \
    --cook \
    --cut \
    --split train \
    --seed "$((2000 + n))" \
    --recipe-seed "$((3000 + n))" \
    --output "data/complex_cooking_20/train/game_${i}.z8" \
    --format z8 \
    -f \
    --silent

  tw-make tw-cooking \
    --recipe 3 \
    --take 3 \
    --go 9 \
    --open \
    --cook \
    --cut \
    --split test \
    --seed "$((4000 + n))" \
    --recipe-seed "$((5000 + n))" \
    --output "data/complex_cooking_20/test/game_${i}.z8" \
    --format z8 \
    -f \
    --silent
done
