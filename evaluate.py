"""Stage 3 Entrypoint: Phase 2 Test-Time Isolated Inference & Evaluation Suite.

Supports:
  - Standard BRINK evaluation (Hits@1, F1)
  - Zero-shot cross-KG transfer on IKG-CWQ & IKG-WebQSP across 0%-80% deletion (Table 2 & Fig. 4)
  - Entity Anonymization (Private ID) structural faithfulness & Ret.(%) (Table 4)
  - Efficiency benchmarking (tokens & wall-clock minutes on sampled queries, Table 3)
  - Knowledge-view routing proportion logging (TOPO / LOGIC / SEM, Fig. 5a)
  - Strict test-time order invariance verification across permutations (Appendix D)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

from comg.data_utils.loaders import apply_private_id_anonymization, load_dataset
from comg.env.kg_backend import LocalKGBackend
from comg.env.mdp_env import MultiAnchorInferenceEngine
from comg.eval.metrics import (
    compute_view_routing_proportions,
    evaluate_predictions,
    verify_order_invariance,
)
from comg.memory.substrate import RuleBank
from comg.models.controller import UnifiedPolicyController
from comg.runtime import (
    build_corpus_retriever,
    build_encoder,
    build_grounder,
    build_kg_backend,
    set_global_seed,
)
from configs.config import CoMGConfig, apply_ablation_preset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CoMG Phase 2: Order-Invariant Isolated Evaluation")
    parser.add_argument("--config", type=str, default="configs/brink_default.yaml")
    parser.add_argument("--adapter", type=str, required=True, help="Trained LoRA adapter directory")
    parser.add_argument("--rule_bank", type=str, default=None, help="Trained frozen rule_bank.json (Psi)")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--deletion_rate", type=float, default=None, help="0.0, 0.2, 0.4, 0.6, or 0.8")
    parser.add_argument("--private_id", action="store_true", help="Enable Private ID entity anonymization")
    parser.add_argument("--std_hits1_ref", type=float, default=None, help="Standard Hits@1 for Ret. (%%)")
    parser.add_argument("--ablation", type=str, default="full")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional random subset (e.g., 100 for efficiency)")
    parser.add_argument("--check_order_invariance", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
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
    if args.deletion_rate is not None:
        cfg.data.deletion_rate = args.deletion_rate
    if args.private_id:
        cfg.data.private_id_mode = True
    if args.output_dir:
        cfg.output_dir = args.output_dir
    cfg.seed = args.seed

    set_global_seed(cfg.seed)
    out_dir = Path(cfg.output_dir) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    encoder = build_encoder(cfg)
    kg_backend = build_kg_backend(cfg)
    samples = load_dataset(
        cfg.data.dataset_name,
        cfg.data.dataset_dir,
        split=args.split,
        deletion_rate=cfg.data.deletion_rate,
    )

    if cfg.data.private_id_mode:
        if not isinstance(kg_backend, LocalKGBackend):
            raise ValueError("Private ID entity anonymization requires the local in-memory KG backend.")
        kg_backend, samples, _ = apply_private_id_anonymization(kg_backend, samples)

    if args.max_samples is not None and args.max_samples < len(samples):
        rng = random.Random(cfg.seed)
        samples = rng.sample(samples, args.max_samples)

    corpus_retriever = build_corpus_retriever(cfg, encoder)
    grounder = build_grounder(cfg, kg_backend, encoder)

    # Strictly freeze RuleBank Psi at test time (Algorithm 1, Line 19)
    if cfg.ablation.use_logic_view and args.rule_bank and Path(args.rule_bank).exists():
        rule_bank = RuleBank.load(args.rule_bank, encoder=encoder, freeze=True)
    else:
        rule_bank = RuleBank(min_active_conf=cfg.memory.min_active_rule_conf)
        rule_bank.freeze()

    controller = UnifiedPolicyController(
        model_cfg=cfg.model,
        lora_cfg=cfg.lora,
        adapter_path=args.adapter,
        load_for_training=False,
    )
    controller.reset_telemetry()

    engine = MultiAnchorInferenceEngine(
        kg_backend=kg_backend,
        corpus_retriever=corpus_retriever,
        encoder=encoder,
        grounder=grounder,
        rule_bank=rule_bank,
        controller=controller,
        num_anchors=cfg.memory.num_anchors,
        retrieval_budget_k=cfg.memory.retrieval_budget_k,
        max_steps=cfg.memory.max_reasoning_depth,
        use_sem_view=cfg.ablation.use_sem_view,
        use_logic_view=cfg.ablation.use_logic_view,
        use_epi_hard_mask=cfg.ablation.use_epi_hard_mask,
        use_provenance_folding=cfg.ablation.use_provenance_folding,
        num_workers=cfg.num_workers,
    )

    pred_records: List[Dict[str, Any]] = []
    all_trajectories = []
    t0 = time.perf_counter()

    for sample in samples:
        deleted = sample.get("deleted_triples") or []
        if deleted:
            kg_backend.set_deleted_triples(deleted)
        else:
            kg_backend.clear_deleted_triples()

        res = engine.predict(
            query_id=str(sample["id"]),
            question=sample["question"],
            given_anchors=None if cfg.data.private_id_mode else (sample.get("topic_entities") or None),
        )
        all_trajectories.extend(res["trajectories"])
        pred_records.append(
            {
                "query_id": res["query_id"],
                "question": res["question"],
                "anchors": res["anchors"],
                "top1_prediction": res["top1_prediction"],
                "predicted_set": res["predicted_set"],
                "gold_answers": sample.get("answers", []),
                "total_tokens": res["total_tokens"],
            }
        )

    wall_sec = time.perf_counter() - t0
    metrics = evaluate_predictions(pred_records, std_hits1_reference=args.std_hits1_ref)
    routing_props = compute_view_routing_proportions(all_trajectories)
    telemetry = controller.get_telemetry()
    telemetry["wall_clock_sec"] = wall_sec
    telemetry["wall_clock_min"] = wall_sec / 60.0

    report: Dict[str, Any] = {
        "dataset": cfg.data.dataset_name,
        "deletion_rate": cfg.data.deletion_rate,
        "private_id_mode": cfg.data.private_id_mode,
        "ablation": args.ablation,
        "metrics": metrics,
        "view_routing_proportions_pct": routing_props,
        "efficiency": telemetry,
        "frozen_active_rules": len(rule_bank.active_rules()),
    }

    if args.check_order_invariance:
        subset = samples[: min(50, len(samples))]
        report["order_invariance"] = verify_order_invariance(engine, subset)

    preds_path = out_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for rec in pred_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report_path = out_dir / "eval_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print(f"CoMG Evaluation Report | Dataset: {cfg.data.dataset_name}")
    print(f"  Hits@1: {metrics['Hits@1']:.2f}% | F1: {metrics['F1']:.2f}%")
    if "Ret." in metrics:
        print(f"  Relative Retention (Private ID): {metrics['Ret.']:.2f}%")
    print(
        f"  View Routing (%): TOPO={routing_props['TOPO']:.1f}%, "
        f"LOGIC={routing_props['LOGIC']:.1f}%, SEM={routing_props['SEM']:.1f}%"
    )
    print(
        f"  Efficiency: {telemetry['total_tokens'] / 1000.0:.1f}k tokens | "
        f"{telemetry['wall_clock_min']:.2f} min"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()
