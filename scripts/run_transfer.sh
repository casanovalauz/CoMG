#!/usr/bin/env bash
set -euo pipefail

# Reproduce Table 2 & Figure 4: Zero-shot cross-KG transfer from Wikidata5m-Incomplete
# to IKG-CWQ and IKG-WebQSP across 0%-80% crucial triple deletion with frozen (pi_theta, Psi).
# Usage: bash scripts/run_transfer.sh <ADAPTER_DIR> <RULE_BANK_JSON> [BACKBONE]

ADAPTER="${1:?Provide path to Wikidata5m-trained LoRA adapter}"
RULE_BANK="${2:?Provide path to Wikidata5m-trained rule_bank.json}"
BACKBONE="${3:-Qwen/Qwen3-8B}"

for DATASET in IKG-CWQ IKG-WebQSP; do
  for RATE in 0.0 0.2 0.4 0.6 0.8; do
    echo ">>> Zero-shot transfer: ${DATASET} @ deletion=${RATE}"
    python3 evaluate.py \
      --config configs/transfer_ikg.yaml \
      --dataset_name "${DATASET}" \
      --dataset_dir "data/${DATASET}" \
      --backbone "${BACKBONE}" \
      --adapter "${ADAPTER}" \
      --rule_bank "${RULE_BANK}" \
      --deletion_rate "${RATE}" \
      --output_dir "outputs/transfer_${DATASET}_${RATE}"
  done
done
