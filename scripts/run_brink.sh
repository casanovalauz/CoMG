#!/usr/bin/env bash
set -euo pipefail

# Reproduce Table 1: BRINK IKGQA evaluation across 5 fixed seeds (13, 25, 42, 99, 123).
# Usage: bash scripts/run_brink.sh [DATASET] [BACKBONE]
# Example: bash scripts/run_brink.sh FB15k-237-Incomplete Qwen/Qwen3-8B

DATASET="${1:-FB15k-237-Incomplete}"
BACKBONE="${2:-Qwen/Qwen3-8B}"
SEEDS=(13 25 42 99 123)

if [[ "${DATASET}" == "Wikidata5m-Incomplete" ]]; then
  CFG="configs/wikidata5m.yaml"
else
  CFG="configs/brink_default.yaml"
fi

TAG="$(echo "${BACKBONE}" | tr '/.' '__')"
OUT_ROOT="outputs/brink_${DATASET}_${TAG}"

# Stage 1: Warm-Start SFT (pi_ref) and Seed Rule Bank (Psi_0)
python3 train_sft.py \
  --config "${CFG}" \
  --dataset_name "${DATASET}" \
  --dataset_dir "data/BRINK/${DATASET}" \
  --backbone "${BACKBONE}" \
  --output_dir "${OUT_ROOT}" \
  --seed 42

# Stage 2 & 3: GRPO Training + Frozen Test-Time Isolated Evaluation over 5 seeds
for SEED in "${SEEDS[@]}"; do
  python3 train_grpo.py \
    --config "${CFG}" \
    --dataset_name "${DATASET}" \
    --dataset_dir "data/BRINK/${DATASET}" \
    --backbone "${BACKBONE}" \
    --sft_adapter "${OUT_ROOT}/sft_warmstart/sft_adapter" \
    --seed_rules "${OUT_ROOT}/sft_warmstart/seed_rule_bank.json" \
    --output_dir "${OUT_ROOT}" \
    --seed "${SEED}"

  python3 evaluate.py \
    --config "${CFG}" \
    --dataset_name "${DATASET}" \
    --dataset_dir "data/BRINK/${DATASET}" \
    --backbone "${BACKBONE}" \
    --adapter "${OUT_ROOT}/seed_${SEED}/final_adapter" \
    --rule_bank "${OUT_ROOT}/seed_${SEED}/rule_bank.json" \
    --output_dir "${OUT_ROOT}/seed_${SEED}" \
    --seed "${SEED}" \
    --check_order_invariance
done
