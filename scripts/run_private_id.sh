#!/usr/bin/env bash
set -euo pipefail

# Reproduce Table 4: Structural Faithfulness under Entity Anonymization (Private ID)
# on FB15k-237-Incomplete.
# Usage: bash scripts/run_private_id.sh <ADAPTER_DIR> <RULE_BANK_JSON> <STD_HITS1> [BACKBONE]

ADAPTER="${1:?Provide path to FB15k-237-Incomplete trained adapter}"
RULE_BANK="${2:?Provide path to FB15k-237-Incomplete rule_bank.json}"
STD_HITS1="${3:-62.5}"
BACKBONE="${4:-Qwen/Qwen3-8B}"

python3 evaluate.py \
  --config configs/private_id.yaml \
  --dataset_name FB15k-237-Incomplete \
  --dataset_dir data/BRINK/FB15k-237-Incomplete \
  --backbone "${BACKBONE}" \
  --adapter "${ADAPTER}" \
  --rule_bank "${RULE_BANK}" \
  --private_id \
  --std_hits1_ref "${STD_HITS1}" \
  --output_dir "outputs/private_id_eval"
