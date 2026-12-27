"""Warm-Start SFT Policy (pi_ref) and Seed Rule Bank (Psi_0) Construction (Appendix D)."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from comg.env.mdp_env import CoMGEpisodeEnv, normalize_answer
from comg.memory.substrate import RuleBank
from configs.config import CoMGConfig


@dataclass
class SFTExample:
    """Single step-wise supervised demonstration (prompt -> Thought + Action)."""

    prompt: str
    completion: str
    query_id: str
    action_type: str


def mine_seed_rules_and_sft_data(
    train_samples: Sequence[Dict[str, Any]],
    kg_backend: Any,
    corpus_retriever: Any,
    encoder: Any,
    cfg: CoMGConfig,
) -> Tuple[RuleBank, List[SFTExample]]:
    """Offline bounded bidirectional BFS (l <= 3) exclusively on training KG (Appendix D).

    1. Mines frequent verified multi-hop alternative paths into seed rule bank Psi_0.
    2. Serializes verified multi-hop trajectories, plus controlled BACKTRACK and SEM
       fallback demonstrations on unrecoverable training gaps, into SFT pairs.
    """
    rule_bank = RuleBank(min_active_conf=cfg.memory.min_active_rule_conf)
    rule_freq: Counter[Tuple[Tuple[str, ...], str]] = Counter()
    mined_paths_by_qid: Dict[str, List[List[Tuple[str, str, str]]]] = {}

    # Pass 1: Bounded bidirectional BFS (l <= 3) strictly on training split
    for sample in train_samples:
        qid = str(sample["id"])
        anchors = sample.get("topic_entities") or []
        gold_ids = set(sample.get("answer_ids") or sample.get("answers") or [])
        target_rel = sample.get("target_relation")
        if not anchors or not gold_ids:
            continue

        anchor = anchors[0]
        if hasattr(kg_backend, "bidirectional_bfs"):
            paths = kg_backend.bidirectional_bfs(
                start=anchor,
                targets=gold_ids,
                max_len=cfg.sft.offline_bfs_max_len,
                max_paths=cfg.sft.max_sft_examples_per_query,
            )
        else:
            paths = []

        if paths:
            mined_paths_by_qid[qid] = paths
            if target_rel and cfg.ablation.use_logic_view:
                for path in paths:
                    body = tuple(rel for _, rel, _ in path)
                    if len(body) == 1 and body[0] == target_rel:
                        continue
                    rule_freq[(body, target_rel)] += 1

    # Populate seed rule bank Psi_0 from frequent verified training paths
    if cfg.ablation.use_logic_view:
        for (body, head), count in rule_freq.most_common():
            if count >= cfg.sft.min_seed_rule_support:
                rule_bank.add_rule(body_relations=body, head_relation=head, encoder=encoder)

    # Pass 2: Serialize step-wise provenance-tagged SFT demonstrations
    sft_examples: List[SFTExample] = []
    env = CoMGEpisodeEnv(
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

    for sample in train_samples:
        qid = str(sample["id"])
        question = sample["question"]
        anchors = sample.get("topic_entities") or []
        gold_names = sample.get("answers") or []
        if not anchors or not gold_names:
            continue
        anchor = anchors[0]
        paths = mined_paths_by_qid.get(qid, [])

        if paths:
            path = paths[0]

            # Controlled dead-end BACKTRACK demonstration (Appendix D) on an isolated probe
            if cfg.sft.include_backtrack_demos:
                env.reset(question, anchor)
                _, _, legal0 = env.observe()
                gold_first_rel = path[0][1].split(" -> ")[0]
                distractor_rel = None
                for cand_rel in legal0.topo_relations:
                    if cand_rel == gold_first_rel:
                        continue
                    cand_edges = kg_backend.get_neighbors(anchor, cand_rel)
                    if len(cand_edges) == 1 and not kg_backend.get_outgoing_relations(cand_edges[0].tail):
                        distractor_rel = cand_rel
                        break
                if distractor_rel is not None:
                    env.step(f"Thought: Exploring {distractor_rel}.\nAction: TOPO[{distractor_rel}]")
                    if not env.done and env.active_entity != anchor:
                        bt_prompt, _, bt_legal = env.observe()
                        if bt_legal.backtrack_nodes:
                            anchor_lbl = kg_backend.get_entity_name(anchor)
                            bt_resp = (
                                "Thought: Current node has zero outgoing relations and cannot reach the answer; "
                                f"backtracking to prior frontier {anchor_lbl} while masking the dead end.\n"
                                f"Action: BACKTRACK[{anchor_lbl}]"
                            )
                            sft_examples.append(
                                SFTExample(
                                    prompt=bt_prompt,
                                    completion=bt_resp,
                                    query_id=qid,
                                    action_type="BACKTRACK",
                                )
                            )

            # Build verified TOPO / LOGIC -> FINISH trajectory from fresh reset
            env.reset(question, anchor)
            for u, rel, v in path:
                prompt, _, legal = env.observe()
                # Prefer a matching seed LOGIC rule on step 1 if available, otherwise TOPO
                chosen_action = None
                if env.step_idx == 1 and legal.logic_rules:
                    for rule in legal.logic_rules:
                        if rule.body_relations == tuple(r for _, r, _ in path):
                            chosen_action = (
                                f"Thought: A verified Horn rule {rule.rule_id} bridges the missing "
                                f"target relation directly from {kg_backend.get_entity_name(env.active_entity)}.\n"
                                f"Action: LOGIC[{rule.rule_id}]"
                            )
                            break
                if chosen_action is None:
                    base_rel = rel.split(" -> ")[0]
                    if base_rel in legal.topo_relations:
                        chosen_action = (
                            f"Thought: Expanding explicit relation {base_rel} advances along a "
                            f"grounded multi-hop path toward the answer.\n"
                            f"Action: TOPO[{base_rel}]"
                        )
                if chosen_action is None:
                    break
                sft_examples.append(
                    SFTExample(
                        prompt=prompt,
                        completion=chosen_action,
                        query_id=qid,
                        action_type="LOGIC" if "Action: LOGIC[" in chosen_action else "TOPO",
                    )
                )
                _, done = env.step(chosen_action)
                if done or "Action: LOGIC[" in chosen_action:
                    break

            if not env.done:
                prompt, _, _ = env.observe()
                ans_str = " | ".join(sorted(set(gold_names)))
                finish_resp = (
                    f"Thought: The linearized memory context contains grounded evidence supporting "
                    f"the complete answer set.\n"
                    f"Action: FINISH[{ans_str}]"
                )
                sft_examples.append(
                    SFTExample(
                        prompt=prompt,
                        completion=finish_resp,
                        query_id=qid,
                        action_type="FINISH",
                    )
                )
        elif cfg.sft.include_sem_fallback_demos and cfg.ablation.use_sem_view:
            # Unrecoverable training gap -> demonstrate SEM fallback -> FINISH
            env.reset(question, anchor)
            prompt, _, legal = env.observe()
            if legal.allow_sem:
                gap_q = f"{kg_backend.get_entity_name(anchor)} {question}"
                sem_resp = (
                    "Thought: Local graph neighborhoods lack a valid multi-hop path; "
                    "retrieving targeted external passages to bridge the structural gap.\n"
                    f"Action: SEM[{gap_q}]"
                )
                sft_examples.append(
                    SFTExample(prompt=prompt, completion=sem_resp, query_id=qid, action_type="SEM")
                )
                _, done = env.step(sem_resp)
                if not done:
                    prompt2, _, _ = env.observe()
                    ans_str = " | ".join(sorted(set(gold_names)))
                    finish_resp = (
                        "Thought: Mounted external passages provide sufficient evidence to emit the answer.\n"
                        f"Action: FINISH[{ans_str}]"
                    )
                    sft_examples.append(
                        SFTExample(
                            prompt=prompt2,
                            completion=finish_resp,
                            query_id=qid,
                            action_type="FINISH",
                        )
                    )

    return rule_bank, sft_examples


class SFTWarmStartTrainer:
    """Supervised fine-tuning trainer producing reference policy pi_ref (2 epochs, lr=2e-4)."""

    def __init__(self, controller: Any, cfg: CoMGConfig) -> None:
        self.controller = controller
        self.cfg = cfg

    def train(self, examples: Sequence[SFTExample], save_dir: str | Path) -> Dict[str, float]:
        import torch
        import torch.nn.functional as F
        from torch.optim import AdamW
        from transformers import get_cosine_schedule_with_warmup

        if not examples:
            self.controller.save_adapter(save_dir)
            return {"sft_loss": 0.0, "num_examples": 0.0}

        model = self.controller.model
        tokenizer = self.controller.tokenizer
        device = next(model.parameters()).device
        model.train()

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(
            trainable_params,
            lr=self.cfg.sft.learning_rate,
            weight_decay=self.cfg.sft.weight_decay,
        )

        steps_per_epoch = max(1, math.ceil(len(examples) / self.cfg.sft.batch_size))
        total_steps = steps_per_epoch * self.cfg.sft.epochs
        warmup_steps = int(total_steps * self.cfg.sft.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        running_loss = 0.0
        step_count = 0

        for _epoch in range(self.cfg.sft.epochs):
            optimizer.zero_grad()
            accum_loss = 0.0
            accum_items = 0

            for idx, ex in enumerate(examples):
                formatted_prompt = self.controller.format_chat_prompt(ex.prompt)
                prompt_ids = tokenizer(formatted_prompt, add_special_tokens=False)["input_ids"]
                comp_ids = tokenizer(ex.completion, add_special_tokens=False)["input_ids"]
                if tokenizer.eos_token_id is not None:
                    comp_ids = comp_ids + [tokenizer.eos_token_id]

                input_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
                labels = torch.tensor(
                    [[-100] * len(prompt_ids) + comp_ids], dtype=torch.long, device=device
                )

                out = model(input_ids=input_ids, labels=labels, use_cache=False)
                loss = out.loss / float(self.cfg.sft.batch_size)
                loss.backward()
                accum_loss += float(out.loss.item())
                accum_items += 1

                if accum_items == self.cfg.sft.batch_size or idx == len(examples) - 1:
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.sft.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    running_loss += accum_loss / max(accum_items, 1)
                    step_count += 1
                    accum_loss = 0.0
                    accum_items = 0

        self.controller.save_adapter(save_dir)
        return {
            "sft_loss": running_loss / max(step_count, 1),
            "num_examples": float(len(examples)),
        }


def save_sft_examples(examples: Sequence[SFTExample], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(
                json.dumps(
                    {
                        "query_id": ex.query_id,
                        "action_type": ex.action_type,
                        "prompt": ex.prompt,
                        "completion": ex.completion,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
