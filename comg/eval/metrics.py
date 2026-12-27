"""Quantitative Evaluation Suite matching Appendix B.2, Tables 1-4, and Figure 5."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from comg.env.mdp_env import normalize_answer
from comg.memory.evolution import TrajectoryRecord
from comg.training.reward import compute_set_f1


def compute_hits_at_1(
    top1_predictions: Sequence[Optional[str]],
    gold_sets: Sequence[Iterable[str]],
) -> float:
    """Hits@1 = (1/|Q|) * sum_q I(P_q != empty and a_q^(1) in Y_q) (Appendix B.2, in %)."""
    if not gold_sets:
        return 0.0
    hits = 0
    for pred, gold in zip(top1_predictions, gold_sets):
        if not pred:
            continue
        gold_norm = {normalize_answer(g) for g in gold if normalize_answer(g)}
        if normalize_answer(pred) in gold_norm:
            hits += 1
    return 100.0 * hits / float(len(gold_sets))


def compute_macro_f1(
    pred_sets: Sequence[Iterable[str]],
    gold_sets: Sequence[Iterable[str]],
) -> float:
    """Macro-averaged set-level F1-score (Appendix B.2, in %)."""
    if not gold_sets:
        return 0.0
    total_f1 = sum(compute_set_f1(p, g) for p, g in zip(pred_sets, gold_sets))
    return 100.0 * total_f1 / float(len(gold_sets))


def compute_relative_retention(hits1_anon: float, hits1_std: float) -> float:
    """Relative Retention Ret. (%) = (Hits@1_anon / Hits@1_std) * 100% (Table 4)."""
    if hits1_std <= 1e-12:
        return 0.0
    return 100.0 * (hits1_anon / hits1_std)


def compute_view_routing_proportions(
    trajectories: Sequence[TrajectoryRecord],
) -> Dict[str, float]:
    """Compute knowledge-view routing proportions (TOPO, LOGIC, SEM) matching Figure 5(a)."""
    counts = {"TOPO": 0, "LOGIC": 0, "SEM": 0}
    for traj in trajectories:
        for step in traj.steps:
            if step.action_type in counts:
                counts[step.action_type] += 1
    total = sum(counts.values())
    if total == 0:
        return {"TOPO": 0.0, "LOGIC": 0.0, "SEM": 0.0}
    return {k: 100.0 * v / float(total) for k, v in counts.items()}


def evaluate_predictions(
    records: Sequence[Dict[str, Any]],
    std_hits1_reference: Optional[float] = None,
) -> Dict[str, float]:
    """Compute full CoMG evaluation metrics from prediction logs."""
    top1_preds = [r.get("top1_prediction") for r in records]
    pred_sets = [r.get("predicted_set", []) for r in records]
    gold_sets = [r.get("gold_answers", []) for r in records]

    hits1 = compute_hits_at_1(top1_preds, gold_sets)
    macro_f1 = compute_macro_f1(pred_sets, gold_sets)
    metrics: Dict[str, float] = {
        "Hits@1": hits1,
        "F1": macro_f1,
        "num_queries": float(len(records)),
    }
    if std_hits1_reference is not None:
        metrics["Ret."] = compute_relative_retention(hits1, std_hits1_reference)
    return metrics


def summarize_multi_seed(seed_metrics: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate mean and sample std across the 5 random seeds [13, 25, 42, 99, 123] (Table 1)."""
    if not seed_metrics:
        return {}
    keys = [k for k in seed_metrics[0].keys() if isinstance(seed_metrics[0][k], (int, float))]
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(m[k]) for m in seed_metrics if k in m]
        mean = sum(vals) / float(len(vals))
        if len(vals) > 1:
            var = sum((v - mean) ** 2 for v in vals) / float(len(vals))
            std = math.sqrt(var)
        else:
            std = 0.0
        summary[k] = {"mean": mean, "std": std}
    return summary


def verify_order_invariance(
    inference_engine: Any,
    samples: Sequence[Dict[str, Any]],
    permutation_seeds: Sequence[int] = (13, 25, 42),
) -> Dict[str, Any]:
    """Verify strict 0.00% metric variance across randomized test-set orderings (Appendix D)."""
    baseline_outputs: Dict[str, Tuple[Any, Any]] = {}
    all_hits: List[float] = []
    all_f1: List[float] = []
    exact_identical = True

    for run_idx, seed in enumerate(permutation_seeds):
        permuted = list(samples)
        random.Random(seed).shuffle(permuted)
        records = []
        for sample in permuted:
            res = inference_engine.predict(
                query_id=str(sample["id"]),
                question=sample["question"],
                given_anchors=sample.get("topic_entities") or None,
            )
            qid = str(sample["id"])
            sig = (tuple(res["predicted_set"]), res["top1_prediction"])
            if run_idx == 0:
                baseline_outputs[qid] = sig
            elif baseline_outputs.get(qid) != sig:
                exact_identical = False
            records.append(
                {
                    "top1_prediction": res["top1_prediction"],
                    "predicted_set": res["predicted_set"],
                    "gold_answers": sample.get("answers", []),
                }
            )
        m = evaluate_predictions(records)
        all_hits.append(m["Hits@1"])
        all_f1.append(m["F1"])

    hits_var = max(all_hits) - min(all_hits) if all_hits else 0.0
    f1_var = max(all_f1) - min(all_f1) if all_f1 else 0.0
    return {
        "order_invariant": exact_identical and hits_var == 0.0 and f1_var == 0.0,
        "hits1_max_diff": hits_var,
        "f1_max_diff": f1_var,
    }
