"""Reward computation, SFT warm-start + seed rule mining, and critic-free GRPO training."""

from comg.training.reward import (
    compute_exact_match,
    compute_group_advantages,
    compute_set_f1,
    compute_trajectory_reward,
)
from comg.training.sft_warmstart import SFTExample, SFTWarmStartTrainer, mine_seed_rules_and_sft_data
from comg.training.grpo_trainer import GRPOTrainer

__all__ = [
    "compute_exact_match",
    "compute_set_f1",
    "compute_trajectory_reward",
    "compute_group_advantages",
    "SFTExample",
    "mine_seed_rules_and_sft_data",
    "SFTWarmStartTrainer",
    "GRPOTrainer",
]
