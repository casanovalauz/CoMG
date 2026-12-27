"""Trajectory Utility Reward (Eq. 4) and Critic-Free Group Relative Advantages (Section 4.4)."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence

from comg.env.mdp_env import normalize_answer


def compute_exact_match(pred_set: Iterable[str], gold_set: Iterable[str]) -> float:
    """Exact set equality indicator I(P_q^(g) = Y_q)."""
    p_norm = {normalize_answer(x) for x in pred_set if normalize_answer(x)}
    g_norm = {normalize_answer(x) for x in gold_set if normalize_answer(x)}
    if not g_norm:
        return 0.0
    return 1.0 if p_norm == g_norm else 0.0


def compute_set_f1(pred_set: Iterable[str], gold_set: Iterable[str]) -> float:
    """Set-level harmonic mean F1 = 2 * |P n Y| / (|P| + |Y|) (Appendix B.2)."""
    p_norm = {normalize_answer(x) for x in pred_set if normalize_answer(x)}
    g_norm = {normalize_answer(x) for x in gold_set if normalize_answer(x)}
    if not p_norm or not g_norm:
        return 0.0
    overlap = len(p_norm & g_norm)
    if overlap == 0:
        return 0.0
    return (2.0 * overlap) / float(len(p_norm) + len(g_norm))


def compute_trajectory_reward(
    pred_set: Iterable[str],
    gold_set: Iterable[str],
    num_sem_calls: int,
    sem_penalty_eta: float = 0.1,
    use_sem_view: bool = True,
) -> float:
    """Compute trajectory-level utility reward R(tau_g) matching Eq. (4):

        R(tau_g) = 0.5 * (I(P_q^(g) = Y_q) + F1(P_q^(g), Y_q)) - eta * N_sem(tau_g)
    """
    em = compute_exact_match(pred_set, gold_set)
    f1 = compute_set_f1(pred_set, gold_set)
    penalty = (sem_penalty_eta * float(num_sem_calls)) if use_sem_view else 0.0
    return 0.5 * (em + f1) - penalty


def compute_group_advantages(
    rewards: Sequence[float],
    adv_eps: float = 1e-8,
) -> List[float]:
    """Critic-free Group Relative Advantage estimation (Section 4.4):

        A_hat^(g) = (R(tau_g) - mu_R) / (sigma_R + varepsilon_norm)
    """
    if not rewards:
        return []
    n = float(len(rewards))
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    denom = std_r + adv_eps
    return [(r - mean_r) / denom for r in rewards]
