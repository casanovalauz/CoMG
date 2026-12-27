"""Stage 1 Entrypoint: Offline BFS Seed Rule Mining (Psi_0) and Warm-Start SFT (pi_ref)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from comg.data_utils.loaders import load_dataset
from comg.models.controller import UnifiedPolicyController
from comg.runtime import build_corpus_retriever, build_encoder, build_kg_backend, set_global_seed
from comg.training.sft_warmstart import (
    SFTWarmStartTrainer,
    mine_seed_rules_and_sft_data,
    save_sft_examples,
)
from configs.config import CoMGConfig, apply_ablation_preset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CoMG Warm-Start SFT and Seed Rule Bank Mining")
    parser.add_argument("--config", type=str, default="configs/brink_default.yaml")
    parser.add_argument("--backbone", type=str, default=None, help="Override backbone LLM name")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--ablation", type=str, default="full")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mine_only", action="store_true", help="Only mine Psi_0 and SFT data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CoMGConfig.from_yaml(args.config)
    cfg = apply_ablation_preset(cfg, args.ablation)
    if args.backbone:
        cfg.model.backbone_name = args.backbone
    if args.dataset_name:
        cfg.data.dataset_name = args.dataset_name
    if args.dataset_dir:
        cfg.data.dataset_dir = args.dataset_dir
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.seed is not None:
        cfg.seed = args.seed

    set_global_seed(cfg.seed)
    out_dir = Path(cfg.output_dir) / "sft_warmstart"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(out_dir / "config.yaml")

    encoder = build_encoder(cfg)
    kg_backend = build_kg_backend(cfg)
    corpus_retriever = build_corpus_retriever(cfg, encoder)
    train_samples = load_dataset(cfg.data.dataset_name, cfg.data.dataset_dir, split="train")

    print(
        f"[CoMG-SFT] Mining seed rule bank Psi_0 and trajectories on "
        f"{cfg.data.dataset_name} ({len(train_samples)} train queries, l <= {cfg.sft.offline_bfs_max_len})..."
    )
    seed_rule_bank, sft_examples = mine_seed_rules_and_sft_data(
        train_samples=train_samples,
        kg_backend=kg_backend,
        corpus_retriever=corpus_retriever,
        encoder=encoder,
        cfg=cfg,
    )
    seed_rule_bank.save(out_dir / "seed_rule_bank.json")
    save_sft_examples(sft_examples, out_dir / "sft_examples.jsonl")
    print(
        f"[CoMG-SFT] Mined {len(seed_rule_bank)} seed Horn rules (Psi_0) and "
        f"{len(sft_examples)} step-wise SFT demonstrations."
    )

    if args.mine_only:
        return

    controller = UnifiedPolicyController(
        model_cfg=cfg.model,
        lora_cfg=cfg.lora,
        load_for_training=True,
    )
    trainer = SFTWarmStartTrainer(controller=controller, cfg=cfg)
    metrics = trainer.train(sft_examples, save_dir=out_dir / "sft_adapter")
    with (out_dir / "sft_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[CoMG-SFT] Completed warm-start SFT. Saved pi_ref adapter to {out_dir / 'sft_adapter'}.")


if __name__ == "__main__":
    main()
