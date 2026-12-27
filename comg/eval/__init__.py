"""Evaluation metrics, multi-seed aggregation, efficiency telemetry, and order-invariance check."""

from comg.eval.metrics import (
    compute_hits_at_1,
    compute_macro_f1,
    compute_relative_retention,
    compute_view_routing_proportions,
    evaluate_predictions,
    summarize_multi_seed,
    verify_order_invariance,
)

__all__ = [
    "compute_hits_at_1",
    "compute_macro_f1",
    "compute_relative_retention",
    "compute_view_routing_proportions",
    "evaluate_predictions",
    "summarize_multi_seed",
    "verify_order_invariance",
]
