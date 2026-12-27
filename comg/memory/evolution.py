"""Dual-Stream Memory Evolution: Fast-Path EPI Masking & Advantage-Gated Slow-Path Consolidation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from comg.memory.substrate import MultiGraphMemory, RuleBank, _cosine_sim


@dataclass
class StepRecord:
    """Single MDP step transition (s_{g,t}, a_{g,t}) recorded along trajectory tau_g."""

    step: int
    prompt: str
    response_text: str
    action_type: str  # "TOPO", "LOGIC", "SEM", "BACKTRACK", "FINISH"
    action_arg: str
    active_entity: str
    old_logprob: float = 0.0
    invoked_rule_id: Optional[str] = None
    instantiated_entities: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class TrajectoryRecord:
    """Complete episodic rollout tau_g = ((s_{g,t}, a_{g,t}))_{t=1}^{|tau_g|}."""

    query_id: str
    question: str
    anchor_entity: str
    gold_answers: Set[str]
    target_relation: Optional[str] = None
    steps: List[StepRecord] = field(default_factory=list)
    predicted_answers: Set[str] = field(default_factory=set)
    entity_confidences: Dict[str, float] = field(default_factory=dict)
    detour_paths: List[List[Tuple[str, str, str]]] = field(default_factory=list)
    reward: float = 0.0
    advantage: float = 0.0

    @property
    def num_sem_calls(self) -> int:
        return sum(1 for s in self.steps if s.action_type == "SEM")

    @property
    def total_tokens(self) -> int:
        return sum(s.prompt_tokens + s.completion_tokens for s in self.steps)


class DualStreamMemoryManager:
    """Coordinates fast-path EPI updates and advantage-gated slow-path rule consolidation (Section 4.4)."""

    def __init__(
        self,
        rule_bank: RuleBank,
        encoder: Any = None,
        use_logic_view: bool = True,
        use_advantage_gating: bool = True,
        max_rule_len: int = 3,
    ) -> None:
        self.rule_bank = rule_bank
        self.encoder = encoder
        self.use_logic_view = use_logic_view
        self.use_advantage_gating = use_advantage_gating
        self.max_rule_len = max_rule_len

    def fast_path_mark_exhausted(
        self, memory: MultiGraphMemory, entity: str, relation: str
    ) -> None:
        """Zero-LLM-call fast-path update marking (v_t, r_sel) as exhausted in E_{dead, t+1}."""
        memory.mark_dead_end(entity=entity, relation=relation, reason="exhausted")

    def fast_path_mark_backtrack(
        self, memory: MultiGraphMemory, failed_entity: str, relation: Optional[str] = None
    ) -> None:
        """Zero-LLM-call fast-path update recording a falsified/backtracked branch."""
        memory.mark_dead_end(entity=failed_entity, relation=relation, reason="falsified")

    def fast_path_mark_zero_out_degree(self, memory: MultiGraphMemory, entity: str) -> None:
        """Zero-LLM-call fast-path update marking a zero-out-degree entity."""
        memory.mark_dead_end(entity=entity, relation=None, reason="zero_out_degree")

    def _infer_head_relation(
        self,
        question: str,
        target_relation: Optional[str],
        candidate_relations: Sequence[str],
    ) -> Optional[str]:
        """Anchor r_h to annotated target relation or argmax_{r in R} cos(e_r, q) (Section 4.4)."""
        if target_relation:
            return target_relation
        if not candidate_relations or self.encoder is None:
            return None
        q_emb = self.encoder.encode_text(question)
        best_rel = None
        best_sim = -1.0
        for rel in candidate_relations:
            sim = _cosine_sim(self.encoder.encode_relation(rel), q_emb)
            if sim > best_sim:
                best_sim = sim
                best_rel = rel
        return best_rel

    def slow_path_consolidate_group(
        self,
        trajectories: Sequence[TrajectoryRecord],
        all_relations: Optional[Sequence[str]] = None,
        normalizer: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, int]:
        """Execute slow-path rule consolidation and empirical confidence refresh (Algorithm 1, Lines 15-16).

        Dual gate for consolidating new detour paths:
          1. Positive GRPO advantage: A^(g) > 0 (unless ablated via `use_advantage_gating=False`)
          2. Gold entity reachability: detour path p_alt ends at v_l in Y_q

        Empirical confidence refresh:
          - Every invoked rule psi increments N_use(psi).
          - Instantiating a gold entity in Y_q within a qualifying trajectory increments N_hit(psi).
        """
        stats = {
            "newly_consolidated": 0,
            "rules_invoked": 0,
            "rules_hit_gold": 0,
            "active_rules": len(self.rule_bank.active_rules()),
            "total_rules": len(self.rule_bank),
        }
        if not self.use_logic_view or self.rule_bank.is_frozen:
            return stats

        norm = normalizer if normalizer is not None else (lambda s: s.strip().lower())

        for traj in trajectories:
            gold_norm = {norm(g) for g in traj.gold_answers}
            positive_adv = (traj.advantage > 0.0) if self.use_advantage_gating else True

            # 1. Refresh N_use(psi) and N_hit(psi) for invoked templates in this trajectory
            for step in traj.steps:
                if step.action_type == "LOGIC" and step.invoked_rule_id:
                    stats["rules_invoked"] += 1
                    inst_hit = any(norm(e) in gold_norm for e in step.instantiated_entities)
                    credit_hit = inst_hit and positive_adv
                    if credit_hit:
                        stats["rules_hit_gold"] += 1
                    self.rule_bank.record_usage(step.invoked_rule_id, hit_gold=credit_hit)

            # 2. Dual-gated consolidation of verified intra-graph detours p_alt into Psi
            if not positive_adv or not traj.detour_paths:
                continue

            head_rel = self._infer_head_relation(
                question=traj.question,
                target_relation=traj.target_relation,
                candidate_relations=all_relations or [],
            )
            if not head_rel:
                continue

            for path in traj.detour_paths:
                if not path or len(path) > self.max_rule_len:
                    continue
                end_entity = path[-1][2]
                if norm(end_entity) not in gold_norm:
                    continue
                body_rels = tuple(rel for _, rel, _ in path)
                # Skip trivial identity 1-hop rule (r_h => r_h)
                if len(body_rels) == 1 and body_rels[0] == head_rel:
                    continue
                _, is_new = self.rule_bank.add_rule(
                    body_relations=body_rels,
                    head_relation=head_rel,
                    encoder=self.encoder,
                    n_hit=1,
                    n_use=1,
                )
                if is_new:
                    stats["newly_consolidated"] += 1

        stats["active_rules"] = len(self.rule_bank.active_rules())
        stats["total_rules"] = len(self.rule_bank)
        return stats

    def evaluate_rule_bank_precision(
        self,
        val_samples: Sequence[Dict[str, Any]],
        kg_backend: Any,
        normalizer: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, float]:
        """Measure active rule count and validation rule precision (reproducing Figure 5b)."""
        active = self.rule_bank.active_rules()
        if not active or not val_samples:
            return {
                "active_rule_count": float(len(active)),
                "total_rule_count": float(len(self.rule_bank)),
                "val_rule_precision": 0.0,
            }

        norm = normalizer if normalizer is not None else (lambda s: s.strip().lower())
        total_instantiated = 0
        total_correct = 0

        for sample in val_samples:
            anchors = sample.get("topic_entities") or []
            gold = {norm(a) for a in sample.get("answers", [])}
            target_rel = sample.get("target_relation")
            if not anchors or not gold:
                continue

            matching_rules = (
                [r for r in active if r.head_relation == target_rel] if target_rel else active
            )
            for anchor in anchors[:1]:
                for rule in matching_rules:
                    results = self.rule_bank.instantiate_rule(
                        rule, anchor, kg_backend, self.encoder, max_targets=8
                    )
                    for target, _ in results:
                        total_instantiated += 1
                        label = kg_backend.get_entity_name(target)
                        if norm(target) in gold or norm(label) in gold:
                            total_correct += 1

        precision = (total_correct / total_instantiated) if total_instantiated > 0 else 0.0
        return {
            "active_rule_count": float(len(active)),
            "total_rule_count": float(len(self.rule_bank)),
            "val_rule_precision": precision,
        }
