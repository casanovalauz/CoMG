"""Stage 2 Entrypoint: Critic-Free GRPO Policy Optimization & Slow-Path Rule Consolidation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from comg.data_utils.loaders import load_dataset
from comg.memory.substrate import RuleBank
from comg.models.controller import UnifiedPolicyController
from comg.runtime import (
    build_corpus_retriever,
    build_encoder,
    build_grounder,
    build_kg_backend,
    set_global_seed,
)
from comg.training.grpo_trainer import GRPOTrainer
from configs.config import CoMGConfig, apply_ablation_preset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CoMG Phase 1: Critic-Free GRPO Training & Advantage-Gated Rule Consolidation"
    )
    parser.add_argument("--config", type=str, default="configs/brink_default.yaml")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--sft_adapter", type=str, default=None, help="Path to SFT warm-start pi_ref adapter")
    parser.add_argument("--seed_rules", type=str, default=None, help="Path to seed_rule_bank.json (Psi_0)")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=[
            "full",
            "wo_grpo",
            "wo_sem",
            "wo_logic",
            "wo_advantage_gating",
            "wo_epi_hard_mask",
            "wo_provenance_folding",
            "wo_multi_signal_rrf",
        ],
    )
    parser.add_argument("--seed", type=int, default=None)
    # Hyperparameter sensitivity sweep overrides (Appendix F / Figure 6)
    parser.add_argument("--eta", type=float, default=None, help="External retrieval penalty eta")
    parser.add_argument("--t_max", type=int, default=None, help="Maximum reasoning depth T_max")
    parser.add_argument("--group_size", type=int, default=None, help="GRPO group size G")
    parser.add_argument("--budget_k", type=int, default=None, help="Unified retrieval budget K")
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
    if args.eta is not None:
        cfg.grpo.sem_penalty_eta = args.eta
    if args.t_max is not None:
        cfg.memory.max_reasoning_depth = args.t_max
    if args.group_size is not None:
        cfg.grpo.group_size = args.group_size
    if args.budget_k is not None:
        cfg.memory.retrieval_budget_k = args.budget_k

    set_global_seed(cfg.seed)
    out_dir = Path(cfg.output_dir) / f"seed_{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_yaml(out_dir / "config.yaml")

    encoder = build_encoder(cfg)
    kg_backend = build_kg_backend(cfg)
    corpus_retriever = build_corpus_retriever(cfg, encoder)
    grounder = build_grounder(cfg, kg_backend, encoder)

    if cfg.ablation.use_logic_view and args.seed_rules and Path(args.seed_rules).exists():
        rule_bank = RuleBank.load(args.seed_rules, encoder=encoder, freeze=False)
    else:
        rule_bank = RuleBank(min_active_conf=cfg.memory.min_active_rule_conf)

    train_samples = load_dataset(cfg.data.dataset_name, cfg.data.dataset_dir, split="train")
    try:
        val_samples = load_dataset(cfg.data.dataset_name, cfg.data.dataset_dir, split="val")
    except FileNotFoundError:
        val_samples = []

    controller = UnifiedPolicyController(
        model_cfg=cfg.model,
        lora_cfg=cfg.lora,
        adapter_path=args.sft_adapter,
        load_for_training=cfg.ablation.use_grpo,
    )

    trainer = GRPOTrainer(
        controller=controller,
        kg_backend=kg_backend,
        corpus_retriever=corpus_retriever,
        encoder=encoder,
        grounder=grounder,
        rule_bank=rule_bank,
        cfg=cfg,
    )
    print(
        f"[CoMG-GRPO] Starting training on {cfg.data.dataset_name} "
        f"(backbone={cfg.model.backbone_name}, ablation={args.ablation}, seed={cfg.seed}, "
        f"G={cfg.grpo.group_size}, eta={cfg.grpo.sem_penalty_eta}, T_max={cfg.memory.max_reasoning_depth}, "
        f"K={cfg.memory.retrieval_budget_k})..."
    )
    summary = trainer.train(
        train_samples=train_samples,
        val_samples=val_samples,
        output_dir=out_dir,
    )
    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[CoMG-GRPO] Finished: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
