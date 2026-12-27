"""Critic-Free GRPO Policy Optimization Coupled with Slow-Path Rule Consolidation.

Implements Phase 1 of Algorithm 1 and Equations (4)-(5) of the paper:
  - Samples G trajectories per training query from pi_{theta_old}
  - Computes trajectory utility reward R(tau_g) with single SEM penalty eta (Eq. 4)
  - Computes critic-free group-relative advantages A_hat^(g) = (R - mu_R) / (sigma_R + eps)
  - Maximizes clipped KL-regularized GRPO objective J_GRPO(theta) (Eq. 5)
  - Executes dual-gated slow-path consolidation (A_hat^(g) > 0 and gold reachability) into Psi
  - Supports relation-stratified batch sampling over 800 steps for Wikidata5m-Incomplete
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from comg.env.mdp_env import CoMGEpisodeEnv, normalize_answer
from comg.memory.evolution import DualStreamMemoryManager, TrajectoryRecord
from comg.memory.substrate import RuleBank
from comg.training.reward import compute_group_advantages, compute_trajectory_reward
from configs.config import CoMGConfig


def _iter_query_batches(
    train_samples: Sequence[Dict[str, Any]],
    batch_size: int,
    epochs: int,
    max_steps: Optional[int],
    relation_stratified: bool,
    seed: int,
) -> Iterator[List[Dict[str, Any]]]:
    """Yield prompt batches using either standard epoch shuffling or relation-stratified sampling."""
    rng = random.Random(seed)

    if relation_stratified:
        by_rel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for item in train_samples:
            by_rel[str(item.get("target_relation", "__default__"))].append(item)
        rels = sorted(by_rel.keys())
        total_steps = max_steps if max_steps is not None else max(1, len(train_samples) // batch_size)
        for _step in range(total_steps):
            batch: List[Dict[str, Any]] = []
            for _ in range(batch_size):
                rel = rng.choice(rels)
                batch.append(rng.choice(by_rel[rel]))
            yield batch
        return

    step_idx = 0
    for _epoch in range(epochs):
        pool = list(train_samples)
        rng.shuffle(pool)
        for start in range(0, len(pool), batch_size):
            batch = pool[start : start + batch_size]
            if not batch:
                continue
            yield batch
            step_idx += 1
            if max_steps is not None and step_idx >= max_steps:
                return


class GRPOTrainer:
    """Critic-free GRPO trainer jointly optimizing routing policy pi_theta and RuleBank Psi."""

    def __init__(
        self,
        controller: Any,
        kg_backend: Any,
        corpus_retriever: Any,
        encoder: Any,
        grounder: Any,
        rule_bank: RuleBank,
        cfg: CoMGConfig,
    ) -> None:
        self.controller = controller
        self.kg_backend = kg_backend
        self.corpus_retriever = corpus_retriever
        self.encoder = encoder
        self.grounder = grounder
        self.rule_bank = rule_bank
        self.cfg = cfg

        self.env = CoMGEpisodeEnv(
            kg_backend=kg_backend,
            corpus_retriever=corpus_retriever,
            encoder=encoder,
            rule_bank=rule_bank,
            retrieval_budget_k=cfg.memory.retrieval_budget_k,
            max_steps=cfg.memory.max_reasoning_depth,
            use_sem_view=cfg.ablation.use_sem_view,
            use_logic_view=cfg.ablation.use_logic_view,
            use_epi_hard_mask=cfg.ablation.use_epi_hard_mask,
            use_provenance_folding=cfg.ablation.use_provenance_folding,
        )
        self.dual_stream = DualStreamMemoryManager(
            rule_bank=rule_bank,
            encoder=encoder,
            use_logic_view=cfg.ablation.use_logic_view,
            use_advantage_gating=cfg.ablation.use_advantage_gating,
            max_rule_len=cfg.sft.offline_bfs_max_len,
        )

    def rollout_group(self, sample: Dict[str, Any]) -> List[TrajectoryRecord]:
        """Algorithm 1, Lines 4-14: ground top-1 anchor v_0, sample G trajectories, score advantages."""
        qid = str(sample["id"])
        question = sample["question"]
        gold_answers = set(sample.get("answers", []))
        target_rel = sample.get("target_relation")

        # Ground V_anc via Eq. (1) and select top-1 anchor v_0 for training rollout
        given_anchors = sample.get("topic_entities")
        if given_anchors:
            v_0 = given_anchors[0]
        else:
            grounded = self.grounder.ground(question=question, top_m=self.cfg.memory.num_anchors)
            if not grounded:
                return []
            v_0 = grounded[0][0]

        trajectories: List[TrajectoryRecord] = []
        rewards: List[float] = []
        for _g in range(self.cfg.grpo.group_size):
            traj = self.env.run_episode(
                query_id=qid,
                question=question,
                anchor_entity=v_0,
                controller=self.controller,
                gold_answers=gold_answers,
                target_relation=target_rel,
                training=True,
            )
            r_g = compute_trajectory_reward(
                pred_set=traj.predicted_answers,
                gold_set=gold_answers,
                num_sem_calls=traj.num_sem_calls,
                sem_penalty_eta=self.cfg.grpo.sem_penalty_eta,
                use_sem_view=self.cfg.ablation.use_sem_view,
            )
            traj.reward = r_g
            trajectories.append(traj)
            rewards.append(r_g)

        advantages = compute_group_advantages(rewards, adv_eps=self.cfg.grpo.adv_eps)
        for traj, adv in zip(trajectories, advantages):
            traj.advantage = adv

        return trajectories

    def compute_grpo_loss_for_group(
        self,
        trajectories: Sequence[TrajectoryRecord],
        ref_model: Any,
    ) -> Tuple[Any, Dict[str, float]]:
        """Compute negative J_GRPO(theta) matching Eq. (5) for a trajectory group."""
        import torch

        device = next(self.controller.model.parameters()).device
        eps = self.cfg.grpo.clip_epsilon
        beta_kl = self.cfg.grpo.kl_beta

        group_objectives = []
        kl_values: List[float] = []
        ratio_values: List[float] = []

        for traj in trajectories:
            if not traj.steps:
                continue
            adv = float(traj.advantage)
            step_objs = []
            for step in traj.steps:
                new_lp, kl_div = self.controller.compute_sequence_logprob_and_kl(
                    user_prompt=step.prompt,
                    response_text=step.response_text,
                    ref_model=ref_model,
                )
                old_lp = torch.tensor(step.old_logprob, dtype=new_lp.dtype, device=device)
                # rho_{g,t} = pi_theta(a_{g,t}|s_{g,t}) / pi_{theta_old}(a_{g,t}|s_{g,t})
                ratio = torch.exp(torch.clamp(new_lp - old_lp, min=-20.0, max=20.0))
                clipped_ratio = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
                surr1 = ratio * adv
                surr2 = clipped_ratio * adv
                step_obj = torch.minimum(surr1, surr2) - beta_kl * kl_div
                step_objs.append(step_obj)
                kl_values.append(float(kl_div.detach().item()))
                ratio_values.append(float(ratio.detach().item()))

            if step_objs:
                group_objectives.append(torch.stack(step_objs).mean())

        if not group_objectives:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, {"loss": 0.0, "mean_kl": 0.0, "mean_ratio": 1.0}

        # Maximize J_GRPO => minimize -J_GRPO
        loss = -torch.stack(group_objectives).mean()
        metrics = {
            "loss": float(loss.detach().item()),
            "mean_kl": sum(kl_values) / max(len(kl_values), 1),
            "mean_ratio": sum(ratio_values) / max(len(ratio_values), 1),
        }
        return loss, metrics

    def train(
        self,
        train_samples: Sequence[Dict[str, Any]],
        val_samples: Optional[Sequence[Dict[str, Any]]] = None,
        output_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Run full GRPO policy optimization + slow-path rule consolidation (Algorithm 1, Phase 1)."""
        import torch
        from torch.optim import AdamW
        from transformers import get_cosine_schedule_with_warmup

        out_path = Path(output_dir or self.cfg.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        log_path = out_path / "grpo_training_log.jsonl"

        self.rule_bank.unfreeze()
        all_relations = self.kg_backend.get_all_relations()

        # Ablation: w/o GRPO -> skip RL optimization & online consolidation; freeze pi_ref + Psi_0
        if not self.cfg.ablation.use_grpo:
            self.controller.save_adapter(out_path / "final_adapter")
            self.rule_bank.save(out_path / "rule_bank.json")
            self.rule_bank.freeze()
            return {
                "steps": 0,
                "active_rules": len(self.rule_bank.active_rules()),
                "total_rules": len(self.rule_bank),
            }

        ref_model = self.controller.build_reference_model()
        trainable_params = [p for p in self.controller.model.parameters() if p.requires_grad]
        optimizer = AdamW(
            trainable_params,
            lr=self.cfg.grpo.learning_rate,
            betas=(self.cfg.grpo.adam_beta1, self.cfg.grpo.adam_beta2),
            weight_decay=self.cfg.grpo.weight_decay,
        )

        batches = list(
            _iter_query_batches(
                train_samples=train_samples,
                batch_size=self.cfg.grpo.prompt_batch_size,
                epochs=self.cfg.grpo.epochs,
                max_steps=self.cfg.grpo.max_steps,
                relation_stratified=self.cfg.grpo.relation_stratified,
                seed=self.cfg.seed,
            )
        )
        total_steps = max(1, len(batches))
        warmup_steps = int(total_steps * self.cfg.grpo.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        history: List[Dict[str, Any]] = []
        for step_idx, batch in enumerate(batches, start=1):
            # 1. Sample G trajectories per query in batch under pi_{theta_old}
            grouped_rollouts: List[List[TrajectoryRecord]] = []
            for sample in batch:
                group = self.rollout_group(sample)
                if group:
                    grouped_rollouts.append(group)

            if not grouped_rollouts:
                continue

            # 2. Policy gradient update maximizing Eq. (5)
            self.controller.model.train()
            step_losses: List[float] = []
            step_kls: List[float] = []
            for _inner in range(self.cfg.grpo.grpo_inner_epochs):
                optimizer.zero_grad()
                denom = float(len(grouped_rollouts))
                for group in grouped_rollouts:
                    loss, m = self.compute_grpo_loss_for_group(group, ref_model=ref_model)
                    (loss / denom).backward()
                    step_losses.append(m["loss"])
                    step_kls.append(m["mean_kl"])
                torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.grpo.max_grad_norm)
                optimizer.step()
            scheduler.step()

            # 3. Slow-path advantage-gated consolidation & empirical confidence refresh
            total_new_rules = 0
            for group in grouped_rollouts:
                c_stats = self.dual_stream.slow_path_consolidate_group(
                    trajectories=group,
                    all_relations=all_relations,
                    normalizer=normalize_answer,
                )
                total_new_rules += c_stats["newly_consolidated"]

            mean_reward = sum(t.reward for g in grouped_rollouts for t in g) / max(
                sum(len(g) for g in grouped_rollouts), 1
            )
            log_entry: Dict[str, Any] = {
                "step": step_idx,
                "loss": sum(step_losses) / max(len(step_losses), 1),
                "mean_kl": sum(step_kls) / max(len(step_kls), 1),
                "mean_reward": mean_reward,
                "newly_consolidated": total_new_rules,
                "active_rules": len(self.rule_bank.active_rules()),
                "total_rules": len(self.rule_bank),
            }

            if val_samples and (
                step_idx % self.cfg.grpo.eval_every_steps == 0 or step_idx == total_steps
            ):
                val_rule_metrics = self.dual_stream.evaluate_rule_bank_precision(
                    val_samples=val_samples,
                    kg_backend=self.kg_backend,
                    normalizer=normalize_answer,
                )
                log_entry.update(val_rule_metrics)

            history.append(log_entry)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

            if step_idx % self.cfg.grpo.save_every_steps == 0:
                ckpt_dir = out_path / f"checkpoint_{step_idx}"
                self.controller.save_adapter(ckpt_dir / "adapter")
                self.rule_bank.save(ckpt_dir / "rule_bank.json")

        # Save final policy adapter and frozen rule bank Psi
        self.controller.save_adapter(out_path / "final_adapter")
        self.rule_bank.save(out_path / "rule_bank.json")
        self.rule_bank.freeze()

        return {
            "steps": len(history),
            "active_rules": len(self.rule_bank.active_rules()),
            "total_rules": len(self.rule_bank),
            "log_path": str(log_path),
        }
