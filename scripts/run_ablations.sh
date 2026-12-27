#!/usr/bin/env bash
set -euo pipefail

# Reproduce Figure 3 & Appendix E: Controlled Ablation Study on FB15k-237-Incomplete (Qwen3-8B).
# Usage: bash scripts/run_ablations.sh <SFT_ADAPTER_DIR> <SEED_RULE_BANK_JSON>

SFT_ADAPTER="${1:?Provide path to shared SFT warm-start adapter (pi_ref)}"
SEED_RULES="${2:?Provide path to shared seed_rule_bank.json (Psi_0)}"

ABLATIONS=(
  "wo_grpo"
  "wo_sem"
  "wo_logic"
  "wo_advantage_gating"
  "wo_epi_hard_mask"
  "wo_provenance_folding"
  "wo_multi_signal_rrf"
)

for ABL in "${ABLATIONS[@]}"; do
  echo ">>> Running controlled ablation: ${ABL}"
  OUT_DIR="outputs/ablation_${ABL}"

  python3 train_grpo.py \
    --config configs/brink_default.yaml \
    --dataset_name FB15k-237-Incomplete \
    --dataset_dir data/BRINK/FB15k-237-Incomplete \
    --backbone Qwen/Qwen3-8B \
    --sft_adapter "${SFT_ADAPTER}" \
    --seed_rules "${SEED_RULES}" \
    --ablation "${ABL}" \
    --output_dir "${OUT_DIR}" \
    --seed 42

  python3 evaluate.py \
    --config configs/brink_default.yaml \
    --dataset_name FB15k-237-Incomplete \
    --dataset_dir data/BRINK/FB15k-237-Incomplete \
    --backbone Qwen/Qwen3-8B \
    --adapter "${OUT_DIR}/seed_42/final_adapter" \
    --rule_bank "${OUT_DIR}/seed_42/rule_bank.json" \
    --ablation "${ABL}" \
    --output_dir "${OUT_DIR}/seed_42" \
    --seed 42
done
