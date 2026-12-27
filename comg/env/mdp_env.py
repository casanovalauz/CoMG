"""Finite-Horizon Multi-Graph MDP Environment & Parallel Multi-Anchor Inference Engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from comg.memory.evolution import DualStreamMemoryManager, StepRecord, TrajectoryRecord
from comg.memory.linearizer import ProvenanceLinearizer
from comg.memory.schema import HornRule
from comg.memory.substrate import MultiGraphMemory, RuleBank
from comg.models.encoder import cosine_similarity
from comg.prompts.controller_prompts import (
    ParsedAction,
    build_controller_prompt,
    parse_controller_output,
)


def normalize_answer(text: str) -> str:
    """Standard surface normalization for exact entity matching (Appendix B.2)."""
    return " ".join(text.strip().lower().split())


@dataclass
class StructuralSummary:
    """Domain-agnostic structural summary z_t observed by pi_theta (Section 4.2 & Appendix I)."""

    active_entity: str
    active_entity_label: str
    out_degree: int
    peak_rel_sim: float
    matchable_rules: int
    step: int
    max_steps: int

    @property
    def normalized_progress(self) -> float:
        return float(self.step) / float(max(self.max_steps, 1))

    def format_line(self) -> str:
        return (
            f"{self.active_entity_label} | "
            f"Explicit Out-Degree: {self.out_degree} | "
            f"Peak Local Rel Sim: {self.peak_rel_sim:.2f} | "
            f"Matchable Rules: {self.matchable_rules} | "
            f"Normalized Progress: {self.normalized_progress:.2f} ({self.step}/{self.max_steps})"
        )


@dataclass
class LegalActions:
    """Hard-masked legal action candidates A(s_t) <= A (Section 4.2 & Appendix I)."""

    topo_relations: List[str] = field(default_factory=list)
    masked_relations: List[str] = field(default_factory=list)
    logic_rules: List[HornRule] = field(default_factory=list)
    backtrack_nodes: List[Tuple[str, str]] = field(default_factory=list)  # (entity_id, label)
    allow_sem: bool = True
    allow_finish: bool = True

    def is_valid(self, parsed: ParsedAction) -> bool:
        if parsed.action_type == "TOPO":
            return parsed.arg in self.topo_relations
        if parsed.action_type == "LOGIC":
            return any(r.rule_id == parsed.arg for r in self.logic_rules)
        if parsed.action_type == "SEM":
            return self.allow_sem and bool(parsed.arg.strip())
        if parsed.action_type == "BACKTRACK":
            return any(eid == parsed.arg or lbl == parsed.arg for eid, lbl in self.backtrack_nodes)
        if parsed.action_type == "FINISH":
            return self.allow_finish
        return False


class CoMGEpisodeEnv:
    """Single-anchor finite-horizon MDP environment <S, A, T_env, R, gamma=1> (Section 3 & 4)."""

    def __init__(
        self,
        kg_backend: Any,
        corpus_retriever: Any,
        encoder: Any,
        rule_bank: RuleBank,
        retrieval_budget_k: int = 3,
        max_steps: int = 4,
        use_sem_view: bool = True,
        use_logic_view: bool = True,
        use_epi_hard_mask: bool = True,
        use_provenance_folding: bool = True,
    ) -> None:
        self.kg_backend = kg_backend
        self.corpus_retriever = corpus_retriever
        self.encoder = encoder
        self.rule_bank = rule_bank
        self.k = retrieval_budget_k
        self.max_steps = max_steps
        self.use_sem_view = use_sem_view
        self.use_logic_view = use_logic_view
        self.use_epi_hard_mask = use_epi_hard_mask

        self.linearizer = ProvenanceLinearizer(use_provenance_folding=use_provenance_folding)
        self.evolution = DualStreamMemoryManager(
            rule_bank=rule_bank,
            encoder=encoder,
            use_logic_view=use_logic_view,
        )

        # Episode state
        self.memory = MultiGraphMemory(rule_bank=rule_bank)
        self.question: str = ""
        self.query_emb: List[float] = []
        self.anchor_entity: str = ""
        self.active_entity: str = ""
        self.step_idx: int = 1
        self.done: bool = False
        self.predicted_answers: Set[str] = set()
        self.parent_map: Dict[str, Tuple[str, str]] = {}

    def reset(self, question: str, anchor_entity: str) -> Tuple[str, StructuralSummary, LegalActions]:
        """Initialize isolated (M_{sub, 1}, E_epi) at anchor v_1 = v_0."""
        self.question = question
        self.query_emb = self.encoder.encode_text(question)
        self.anchor_entity = anchor_entity
        self.active_entity = anchor_entity
        self.step_idx = 1
        self.done = False
        self.predicted_answers = set()
        self.parent_map = {}
        self.memory.reset(anchor_entity)
        return self.observe()

    def _compute_state_and_legal_actions(self) -> Tuple[StructuralSummary, LegalActions]:
        entity = self.active_entity
        all_rels = self.kg_backend.get_outgoing_relations(entity)

        if not all_rels and self.use_epi_hard_mask:
            self.evolution.fast_path_mark_zero_out_degree(self.memory, entity)

        # Rank relations by cos(e_r, q)
        rel_sims = [
            (cosine_similarity(self.encoder.encode_relation(r), self.query_emb), r)
            for r in all_rels
        ]
        rel_sims.sort(key=lambda x: (-x[0], x[1]))
        peak_sim = rel_sims[0][0] if rel_sims else 0.0

        # Deterministic Hard Action Mask from E_{dead, t} (Section 4.2)
        topo_candidates: List[str] = []
        masked_rels: List[str] = []
        for _, rel in rel_sims:
            if self.use_epi_hard_mask and self.memory.is_branch_masked(entity, rel):
                masked_rels.append(rel)
            else:
                topo_candidates.append(rel)
        topo_candidates = topo_candidates[: self.k]

        # LOGIC candidates ranked via Eq. (2) when N_R(v_t) != empty
        logic_candidates: List[HornRule] = []
        matchable_count = 0
        if self.use_logic_view and all_rels and len(self.rule_bank) > 0:
            ranked = self.rule_bank.rank_rules(
                local_relations=all_rels,
                query_emb=self.query_emb,
                encoder=self.encoder,
                top_k=self.k,
                active_only=True,
            )
            logic_candidates = [rule for rule, _, _ in ranked]
            matchable_count = self.rule_bank.count_matchable_rules(
                entity=entity,
                kg_backend=self.kg_backend,
                encoder=self.encoder,
                active_only=True,
            )

        # Backtrack candidates in V_{vis, t}
        bt_ids = self.memory.get_backtrack_candidates(entity)
        bt_nodes = [(eid, self.kg_backend.get_entity_name(eid)) for eid in bt_ids]

        summary = StructuralSummary(
            active_entity=entity,
            active_entity_label=self.kg_backend.get_entity_name(entity),
            out_degree=len(all_rels),
            peak_rel_sim=max(0.0, float(peak_sim)),
            matchable_rules=matchable_count,
            step=self.step_idx,
            max_steps=self.max_steps,
        )
        legal = LegalActions(
            topo_relations=topo_candidates,
            masked_relations=masked_rels,
            logic_rules=logic_candidates,
            backtrack_nodes=bt_nodes,
            allow_sem=self.use_sem_view,
            allow_finish=True,
        )
        return summary, legal

    def observe(self) -> Tuple[str, StructuralSummary, LegalActions]:
        """Compile C_t, structural summary z_t, legal actions A(s_t), and full prompt."""
        summary, legal = self._compute_state_and_legal_actions()
        context_c_t = self.linearizer.linearize(
            self.memory, entity_label_fn=self.kg_backend.get_entity_name
        )
        prompt = build_controller_prompt(
            question=self.question,
            summary_line=summary.format_line(),
            context_c_t=context_c_t,
            legal_actions=legal,
        )
        return prompt, summary, legal

    def _enforce_hard_mask_fallback(self, parsed: ParsedAction, legal: LegalActions) -> ParsedAction:
        """If model output violates A(s_t), deterministically project onto legal action set."""
        if legal.is_valid(parsed):
            return parsed
        if parsed.action_type == "TOPO" and legal.topo_relations:
            return ParsedAction(action_type="TOPO", arg=legal.topo_relations[0], thought=parsed.thought)
        if parsed.action_type == "LOGIC" and legal.logic_rules:
            return ParsedAction(action_type="LOGIC", arg=legal.logic_rules[0].rule_id, thought=parsed.thought)
        if parsed.action_type == "BACKTRACK" and legal.backtrack_nodes:
            return ParsedAction(action_type="BACKTRACK", arg=legal.backtrack_nodes[-1][0], thought=parsed.thought)
        if legal.allow_sem and parsed.action_type == "SEM":
            return ParsedAction(action_type="SEM", arg=self.question, thought=parsed.thought)
        if legal.topo_relations:
            return ParsedAction(action_type="TOPO", arg=legal.topo_relations[0], thought=parsed.thought)
        if legal.logic_rules:
            return ParsedAction(action_type="LOGIC", arg=legal.logic_rules[0].rule_id, thought=parsed.thought)
        if legal.allow_sem:
            return ParsedAction(action_type="SEM", arg=f"{self.kg_backend.get_entity_name(self.active_entity)} {self.question}", thought=parsed.thought)
        return ParsedAction(action_type="FINISH", arg="", thought=parsed.thought)

    def step(
        self,
        raw_response: str,
        cached_obs: Optional[Tuple[str, StructuralSummary, LegalActions]] = None,
    ) -> Tuple[StepRecord, bool]:
        """Execute one MDP transition with zero-LLM-call fast-path memory updates."""
        prompt, _, legal = cached_obs if cached_obs is not None else self.observe()
        parsed = parse_controller_output(raw_response)
        if self.use_epi_hard_mask or not legal.is_valid(parsed):
            parsed = self._enforce_hard_mask_fallback(parsed, legal)

        invoked_rule_id: Optional[str] = None
        instantiated_entities: List[str] = []
        curr_entity = self.active_entity

        if parsed.action_type == "TOPO":
            rel = parsed.arg
            edges = self.kg_backend.get_neighbors(curr_entity, rel)
            targets: List[str] = []
            for edge in edges:
                self.memory.add_topo_edge(
                    head=edge.head,
                    relation=edge.relation,
                    tail=edge.tail,
                    is_cvt_folded=edge.is_cvt_folded,
                    cvt_attributes=edge.cvt_attributes,
                    raw_cvt_edges=edge.raw_cvt_edges,
                )
                targets.append(edge.tail)
                if edge.tail not in self.parent_map:
                    self.parent_map[edge.tail] = (curr_entity, rel)

            # Fast path: mark (v_t, r_sel) as exhausted in E_{dead, t+1}
            self.evolution.fast_path_mark_exhausted(self.memory, curr_entity, rel)

            # Section 4.2 transition rule:
            # v_{t+1} advances on single-target hops and stays at hub v_t on multi-entity expansions
            unique_targets = list(dict.fromkeys(targets))
            if len(unique_targets) == 1:
                self.active_entity = unique_targets[0]
                self.memory.mark_visited(self.active_entity)

        elif parsed.action_type == "LOGIC":
            rule = self.rule_bank.get(parsed.arg)
            if rule is not None:
                invoked_rule_id = rule.rule_id
                instantiations = self.rule_bank.instantiate_rule(
                    rule=rule,
                    start_entity=curr_entity,
                    kg_backend=self.kg_backend,
                    encoder=self.encoder,
                )
                for target, body_path in instantiations:
                    self.memory.add_logic_edge(
                        head=curr_entity,
                        rule=rule,
                        tail=target,
                        body_path=body_path,
                    )
                    instantiated_entities.append(self.kg_backend.get_entity_name(target))
                    instantiated_entities.append(target)
                if len(instantiations) == 1:
                    self.active_entity = instantiations[0][0]
                    self.memory.mark_visited(self.active_entity)

        elif parsed.action_type == "SEM":
            gap_query = parsed.arg.strip() or self.question
            passages = (
                self.corpus_retriever.retrieve(gap_query, top_k=self.k)
                if self.corpus_retriever is not None
                else []
            )
            for psg in passages:
                self.memory.add_sem_edge(
                    gap_entity=curr_entity,
                    passage_id=psg.passage_id,
                    passage_text=psg.text,
                    cosine_similarity=psg.score,
                )

        elif parsed.action_type == "BACKTRACK":
            # Resolve entity_id from ID or label
            target_prev = parsed.arg
            for eid, lbl in legal.backtrack_nodes:
                if target_prev in (eid, lbl):
                    target_prev = eid
                    break
            parent_info = self.parent_map.get(curr_entity)
            if parent_info is not None:
                self.evolution.fast_path_mark_backtrack(
                    self.memory, failed_entity=parent_info[0], relation=parent_info[1]
                )
            self.evolution.fast_path_mark_backtrack(self.memory, failed_entity=curr_entity, relation=None)
            if target_prev in self.memory.visited_entities:
                self.active_entity = target_prev

        elif parsed.action_type == "FINISH":
            raw_items = [x.strip() for x in parsed.arg.split("|") if x.strip()]
            self.predicted_answers = set(raw_items)
            self.done = True

        record = StepRecord(
            step=self.step_idx,
            prompt=prompt,
            response_text=raw_response,
            action_type=parsed.action_type,
            action_arg=parsed.arg,
            active_entity=curr_entity,
            invoked_rule_id=invoked_rule_id,
            instantiated_entities=list(dict.fromkeys(instantiated_entities)),
        )

        self.step_idx += 1
        if self.step_idx > self.max_steps and not self.done:
            self.done = True

        return record, self.done

    def run_episode(
        self,
        query_id: str,
        question: str,
        anchor_entity: str,
        controller: Any,
        gold_answers: Optional[Set[str]] = None,
        target_relation: Optional[str] = None,
        training: bool = False,
    ) -> TrajectoryRecord:
        """Execute a complete trajectory up to T_max steps (Algorithm 1, Lines 6-12)."""
        self.reset(question, anchor_entity)
        traj = TrajectoryRecord(
            query_id=query_id,
            question=question,
            anchor_entity=anchor_entity,
            gold_answers=set(gold_answers or set()),
            target_relation=target_relation,
        )

        while not self.done:
            obs = self.observe()
            prompt = obs[0]
            gen = controller.generate_action(prompt, training=training)
            step_rec, _ = self.step(gen.text, cached_obs=obs)
            step_rec.old_logprob = gen.sequence_logprob
            step_rec.prompt_tokens = gen.prompt_tokens
            step_rec.completion_tokens = gen.completion_tokens
            traj.steps.append(step_rec)

        traj.predicted_answers = set(self.predicted_answers)
        # Store supporting view confidences for deterministic Hits@1 ranking
        for ans in traj.predicted_answers:
            traj.entity_confidences[ans] = self.memory.get_entity_confidence(
                ans, normalizer=normalize_answer
            )

        # Extract concrete intra-graph detour paths to gold answers for slow-path consolidation
        if training and gold_answers:
            # Map both entity IDs and surface names matching gold answers
            gold_norm = {normalize_answer(g) for g in gold_answers}
            matched_ids: Set[str] = set()
            for edge in self.memory.topo_edges:
                if normalize_answer(edge.tail) in gold_norm or normalize_answer(
                    self.kg_backend.get_entity_name(edge.tail)
                ) in gold_norm:
                    matched_ids.add(edge.tail)
            if matched_ids:
                traj.detour_paths = self.memory.extract_detour_paths(
                    start_entity=anchor_entity,
                    target_entities=matched_ids,
                    max_len=3,
                )

        return traj


class MultiAnchorInferenceEngine:
    """Phase 2: Test-Time Isolated Parallel Multi-Anchor Inference (Algorithm 1, Lines 18-23)."""

    def __init__(
        self,
        kg_backend: Any,
        corpus_retriever: Any,
        encoder: Any,
        grounder: Any,
        rule_bank: RuleBank,
        controller: Any,
        num_anchors: int = 3,
        retrieval_budget_k: int = 3,
        max_steps: int = 4,
        use_sem_view: bool = True,
        use_logic_view: bool = True,
        use_epi_hard_mask: bool = True,
        use_provenance_folding: bool = True,
        num_workers: int = 3,
    ) -> None:
        self.kg_backend = kg_backend
        self.corpus_retriever = corpus_retriever
        self.encoder = encoder
        self.grounder = grounder
        self.rule_bank = rule_bank
        self.controller = controller
        self.num_anchors = num_anchors
        self.retrieval_budget_k = retrieval_budget_k
        self.max_steps = max_steps
        self.use_sem_view = use_sem_view
        self.use_logic_view = use_logic_view
        self.use_epi_hard_mask = use_epi_hard_mask
        self.use_provenance_folding = use_provenance_folding
        self.num_workers = num_workers

    def _run_single_anchor(
        self, query_id: str, question: str, anchor: str
    ) -> TrajectoryRecord:
        env = CoMGEpisodeEnv(
            kg_backend=self.kg_backend,
            corpus_retriever=self.corpus_retriever,
            encoder=self.encoder,
            rule_bank=self.rule_bank,
            retrieval_budget_k=self.retrieval_budget_k,
            max_steps=self.max_steps,
            use_sem_view=self.use_sem_view,
            use_logic_view=self.use_logic_view,
            use_epi_hard_mask=self.use_epi_hard_mask,
            use_provenance_folding=self.use_provenance_folding,
        )
        return env.run_episode(
            query_id=query_id,
            question=question,
            anchor_entity=anchor,
            controller=self.controller,
            training=False,
        )

    def aggregate_predictions(
        self,
        question: str,
        trajectories: Sequence[TrajectoryRecord],
    ) -> Tuple[Set[str], Optional[str], List[Tuple[str, float, int, float]]]:
        """Set-union aggregation P_q = U P_q(v_0) + deterministic Hits@1 tie-breaking (Section 4.4).

        Ranking priority for top-1 prediction a_q^(1):
          1. Highest supporting view confidence across anchors
          2. Cross-anchor support count
          3. Cosine similarity cos(e_v, q)
          4. Lexicographic fallback
        """
        canon_to_surface: Dict[str, str] = {}
        max_conf: Dict[str, float] = {}
        support_count: Dict[str, int] = {}

        for traj in trajectories:
            seen_in_traj: Set[str] = set()
            for ans in traj.predicted_answers:
                key = normalize_answer(ans)
                if not key:
                    continue
                if key not in canon_to_surface or ans < canon_to_surface[key]:
                    canon_to_surface[key] = ans
                conf = traj.entity_confidences.get(ans, 0.0)
                max_conf[key] = max(max_conf.get(key, 0.0), conf)
                if key not in seen_in_traj:
                    seen_in_traj.add(key)
                    support_count[key] = support_count.get(key, 0) + 1

        if not canon_to_surface:
            return set(), None, []

        q_emb = self.encoder.encode_text(question)
        ranked: List[Tuple[str, float, int, float]] = []
        for key, surface in canon_to_surface.items():
            sim = cosine_similarity(self.encoder.encode_text(surface), q_emb)
            ranked.append((surface, max_conf[key], support_count[key], sim))

        ranked.sort(key=lambda item: (-item[1], -item[2], -item[3], item[0].lower()))
        pred_set = {item[0] for item in ranked}
        top1 = ranked[0][0]
        return pred_set, top1, ranked

    def predict(
        self,
        query_id: str,
        question: str,
        candidate_entities: Optional[Sequence[str]] = None,
        given_anchors: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Run order-invariant isolated inference with frozen (pi_theta, Psi)."""
        if not self.rule_bank.is_frozen:
            self.rule_bank.freeze()

        if given_anchors:
            anchors = list(given_anchors)[: self.num_anchors]
        else:
            grounded = self.grounder.ground(
                question=question,
                top_m=self.num_anchors,
                candidate_entities=candidate_entities,
            )
            anchors = [eid for eid, _ in grounded]

        if not anchors:
            return {
                "query_id": query_id,
                "question": question,
                "anchors": [],
                "predicted_set": [],
                "top1_prediction": None,
                "trajectories": [],
                "total_tokens": 0,
            }

        if self.num_workers > 1 and len(anchors) > 1:
            with ThreadPoolExecutor(max_workers=min(self.num_workers, len(anchors))) as pool:
                futures = [
                    pool.submit(self._run_single_anchor, query_id, question, anc)
                    for anc in anchors
                ]
                trajectories = [f.result() for f in futures]
        else:
            trajectories = [self._run_single_anchor(query_id, question, anc) for anc in anchors]

        pred_set, top1, ranked = self.aggregate_predictions(question, trajectories)
        return {
            "query_id": query_id,
            "question": question,
            "anchors": anchors,
            "predicted_set": sorted(pred_set),
            "top1_prediction": top1,
            "ranked_predictions": ranked,
            "trajectories": trajectories,
            "total_tokens": sum(t.total_tokens for t in trajectories),
        }
