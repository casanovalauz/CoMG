"""Orthogonal Four-View Memory Substrate (TOPO, LOGIC, SEM, EPI) and Horn Rule Bank Psi."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from comg.memory.schema import DeadEndRecord, HornRule, MemoryEdge, ViewType


def _cosine_sim(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity safely for numpy arrays or Python sequences."""
    try:
        import numpy as np

        a = np.asarray(vec_a, dtype=float)
        b = np.asarray(vec_b, dtype=float)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / denom)
    except ImportError:
        dot = sum(x * y for x, y in zip(vec_a, vec_b))
        na = sum(x * x for x in vec_a) ** 0.5
        nb = sum(y * y for y in vec_b) ** 0.5
        denom = na * nb
        return (dot / denom) if denom > 1e-12 else 0.0


class RuleBank:
    """Logical Entailment Rule Bank Psi (Section 4.1, 4.2, and 4.4).

    Maintains delexicalized Horn templates with cached relation embeddings,
    parameter-free semantic soft alignment (Eq. 2), and strict test-time freezing.
    """

    def __init__(self, min_active_conf: float = 0.5) -> None:
        self.min_active_conf = min_active_conf
        self._rules_by_id: Dict[str, HornRule] = {}
        self._id_by_sig: Dict[Tuple[Tuple[str, ...], str], str] = {}
        self._next_idx: int = 1
        self._frozen: bool = False

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        """Freeze Psi for test-time order-invariant inference (Algorithm 1, Line 19)."""
        self._frozen = True

    def unfreeze(self) -> None:
        self._frozen = False

    def __len__(self) -> int:
        return len(self._rules_by_id)

    def get(self, rule_id: str) -> Optional[HornRule]:
        return self._rules_by_id.get(rule_id)

    def all_rules(self) -> List[HornRule]:
        return list(self._rules_by_id.values())

    def active_rules(self, min_conf: Optional[float] = None) -> List[HornRule]:
        threshold = self.min_active_conf if min_conf is None else min_conf
        return [r for r in self._rules_by_id.values() if r.confidence > threshold]

    def _ensure_embeddings(self, rule: HornRule, encoder: Any) -> None:
        if encoder is None:
            return
        if rule.head_embedding is None:
            rule.head_embedding = encoder.encode_relation(rule.head_relation)
        if rule.body_embeddings is None:
            rule.body_embeddings = [encoder.encode_relation(rel) for rel in rule.body_relations]

    def add_rule(
        self,
        body_relations: Sequence[str],
        head_relation: str,
        encoder: Any = None,
        n_hit: int = 1,
        n_use: int = 1,
    ) -> Tuple[HornRule, bool]:
        """Add or retrieve a Horn rule template. Returns (rule, is_new).

        Raises RuntimeError if write-back is attempted while Psi is frozen.
        """
        if self._frozen:
            raise RuntimeError("RuleBank Psi is frozen; cross-query write-back is prohibited at inference.")

        sig = (tuple(body_relations), head_relation)
        if sig in self._id_by_sig:
            existing = self._rules_by_id[self._id_by_sig[sig]]
            self._ensure_embeddings(existing, encoder)
            return existing, False

        rule_id = f"psi_{self._next_idx:03d}"
        self._next_idx += 1
        rule = HornRule(
            rule_id=rule_id,
            body_relations=tuple(body_relations),
            head_relation=head_relation,
            n_hit=n_hit,
            n_use=n_use,
        )
        self._ensure_embeddings(rule, encoder)
        self._rules_by_id[rule_id] = rule
        self._id_by_sig[sig] = rule_id
        return rule, True

    def record_usage(self, rule_id: str, hit_gold: bool) -> None:
        """Update N_use(psi) and conditionally N_hit(psi) during training."""
        if self._frozen:
            raise RuntimeError("RuleBank Psi is frozen; confidence updates are disabled at inference.")
        rule = self._rules_by_id.get(rule_id)
        if rule is None:
            return
        rule.n_use += 1
        if hit_gold:
            rule.n_hit += 1

    def score_rule(
        self,
        rule: HornRule,
        local_relations: Sequence[str],
        query_emb: Sequence[float],
        encoder: Any,
    ) -> Tuple[float, Optional[str]]:
        """Compute parameter-free soft alignment score matching Eq. (2):

            Score(psi | v_t, q) = c_psi * cos(e_{r_h}, q) * max_{r in N_R(v_t)} cos(e_{r_1}, e_r)

        Returns (score, best_first_hop_relation).
        """
        if not local_relations or not rule.body_relations:
            return 0.0, None

        self._ensure_embeddings(rule, encoder)
        head_sim = max(0.0, _cosine_sim(rule.head_embedding, query_emb))

        r1_name = rule.body_relations[0]
        r1_emb = rule.body_embeddings[0]
        best_rel: Optional[str] = None
        best_sim = -1.0
        for rel in local_relations:
            if rel == r1_name:
                # Exact in-domain first-hop match attains 1.0 (Section 4.2)
                best_sim = 1.0
                best_rel = rel
                break
            rel_emb = encoder.encode_relation(rel)
            sim = _cosine_sim(r1_emb, rel_emb)
            if sim > best_sim:
                best_sim = sim
                best_rel = rel

        align_factor = max(0.0, best_sim)
        score = rule.confidence * head_sim * align_factor
        return score, best_rel

    def rank_rules(
        self,
        local_relations: Sequence[str],
        query_emb: Sequence[float],
        encoder: Any,
        top_k: int = 3,
        active_only: bool = True,
    ) -> List[Tuple[HornRule, float, Optional[str]]]:
        """Rank candidate rules in Psi via Eq. (2) and return Top-K."""
        if not local_relations:
            return []
        pool = self.active_rules() if active_only else self.all_rules()
        scored: List[Tuple[HornRule, float, Optional[str]]] = []
        for rule in pool:
            score, best_r1 = self.score_rule(rule, local_relations, query_emb, encoder)
            if score > 0.0 and best_r1 is not None:
                scored.append((rule, score, best_r1))
        scored.sort(key=lambda item: (-item[1], item[0].rule_id))
        return scored[:top_k]

    def instantiate_rule(
        self,
        rule: HornRule,
        start_entity: str,
        kg_backend: Any,
        encoder: Any,
        min_rel_sim: float = 0.25,
        max_targets: int = 16,
    ) -> List[Tuple[str, List[Tuple[str, str, str]]]]:
        """Greedily align body relations r_1, ..., r_l hop-by-hop in G_0 (Section 4.2).

        At each hop i, selects the observed relation maximizing cos(e_{r_i}, e_r)
        (with exact match = 1.0) and expands neighbors along that relation.
        Returns a list of (target_entity, concrete_body_path) tuples.
        """
        self._ensure_embeddings(rule, encoder)
        frontier: List[Tuple[str, List[Tuple[str, str, str]]]] = [(start_entity, [])]

        for hop_idx, template_rel in enumerate(rule.body_relations):
            template_emb = rule.body_embeddings[hop_idx] if rule.body_embeddings else None
            next_frontier: List[Tuple[str, List[Tuple[str, str, str]]]] = []
            seen_nodes: Set[str] = set()

            for curr_node, path_so_far in frontier:
                obs_rels = kg_backend.get_outgoing_relations(curr_node)
                if not obs_rels:
                    continue

                # Exact match first; otherwise greedy semantic alignment
                chosen_rel: Optional[str] = None
                best_sim = -1.0
                if template_rel in obs_rels:
                    chosen_rel = template_rel
                    best_sim = 1.0
                elif template_emb is not None and encoder is not None:
                    for rel in obs_rels:
                        sim = _cosine_sim(template_emb, encoder.encode_relation(rel))
                        if sim > best_sim:
                            best_sim = sim
                            chosen_rel = rel

                if chosen_rel is None or best_sim < min_rel_sim:
                    continue

                neighbors = kg_backend.get_neighbors(curr_node, chosen_rel)
                for nb in neighbors:
                    target = nb.target if hasattr(nb, "target") else nb
                    if target == start_entity or target in seen_nodes:
                        continue
                    seen_nodes.add(target)
                    next_frontier.append((target, path_so_far + [(curr_node, chosen_rel, target)]))
                    if len(next_frontier) >= max_targets:
                        break
                if len(next_frontier) >= max_targets:
                    break

            frontier = next_frontier
            if not frontier:
                return []

        return frontier

    def count_matchable_rules(
        self,
        entity: str,
        kg_backend: Any,
        encoder: Any,
        active_only: bool = True,
    ) -> int:
        """Count templates in Psi yielding at least one valid body path from entity (Section 4.2)."""
        local_rels = kg_backend.get_outgoing_relations(entity)
        if not local_rels:
            return 0
        pool = self.active_rules() if active_only else self.all_rules()
        count = 0
        for rule in pool:
            inst = self.instantiate_rule(rule, entity, kg_backend, encoder, max_targets=1)
            if inst:
                count += 1
        return count

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "min_active_conf": self.min_active_conf,
            "next_idx": self._next_idx,
            "rules": [r.to_dict() for r in self._rules_by_id.values()],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path, encoder: Any = None, freeze: bool = False) -> "RuleBank":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        bank = cls(min_active_conf=float(payload.get("min_active_conf", 0.5)))
        bank._next_idx = int(payload.get("next_idx", 1))
        for item in payload.get("rules", []):
            rule = HornRule.from_dict(item)
            bank._ensure_embeddings(rule, encoder)
            bank._rules_by_id[rule.rule_id] = rule
            bank._id_by_sig[rule.signature] = rule.rule_id
            # Keep _next_idx strictly above loaded rule numbers
            try:
                num = int(rule.rule_id.split("_")[-1])
                bank._next_idx = max(bank._next_idx, num + 1)
            except ValueError:
                pass
        if freeze:
            bank.freeze()
        return bank


class MultiGraphMemory:
    """Intra-query four-view memory substrate M_t = (V_t, E_t) (Section 4.1).

    Partitions accumulated evidence into:
      - E_topo: observed KG triples & CVT relays (c_e = 1.0)
      - E_logic: Horn-rule-entailed shortcut edges (c_e = c_psi)
      - E_sem: directly mounted external passages (c_e = max(0, cos(Enc(u_text), q_gap)))
      - E_epi: intra-query visited entities V_{vis, t} and dead-end branches E_{dead, t}
    """

    def __init__(self, rule_bank: Optional[RuleBank] = None) -> None:
        self.rule_bank = rule_bank if rule_bank is not None else RuleBank()
        self.topo_edges: List[MemoryEdge] = []
        self.logic_edges: List[MemoryEdge] = []
        self.sem_edges: List[MemoryEdge] = []

        # Episodic trajectory view E_epi (fast path, reset per query)
        self.visited_entities: List[str] = []
        self._visited_set: Set[str] = set()
        self.dead_ends: List[DeadEndRecord] = []
        self._dead_branch_set: Set[Tuple[str, str]] = set()
        self._dead_entity_set: Set[str] = set()

        # Indexing helpers
        self._edge_keys: Set[Tuple[Any, ...]] = set()
        self.entity_hop_dist: Dict[str, int] = {}
        self.entity_max_conf: Dict[str, float] = {}
        self.anchor_entity: Optional[str] = None
        self._derivation_counter: int = 0

    def reset(self, anchor_entity: str) -> None:
        """Reset intra-query working memory (M_sub, E_epi) without mutating RuleBank Psi."""
        self.topo_edges.clear()
        self.logic_edges.clear()
        self.sem_edges.clear()
        self.visited_entities.clear()
        self._visited_set.clear()
        self.dead_ends.clear()
        self._dead_branch_set.clear()
        self._dead_entity_set.clear()
        self._edge_keys.clear()
        self.entity_hop_dist = {anchor_entity: 0}
        self.entity_max_conf = {anchor_entity: 1.0}
        self.anchor_entity = anchor_entity
        self._derivation_counter = 0
        self.mark_visited(anchor_entity)

    def _next_order(self) -> int:
        self._derivation_counter += 1
        return self._derivation_counter

    def mark_visited(self, entity: str) -> None:
        if entity not in self._visited_set:
            self._visited_set.add(entity)
            self.visited_entities.append(entity)

    def mark_dead_end(
        self,
        entity: str,
        relation: Optional[str] = None,
        reason: str = "exhausted",
    ) -> None:
        """Zero-LLM-call fast-path update to E_{dead, t}."""
        if relation is not None:
            key = (entity, relation)
            if key in self._dead_branch_set:
                return
            self._dead_branch_set.add(key)
        else:
            if entity in self._dead_entity_set:
                return
            self._dead_entity_set.add(entity)
        self.dead_ends.append(DeadEndRecord(entity=entity, relation=relation, reason=reason))

    def is_branch_masked(self, entity: str, relation: str) -> bool:
        return (entity, relation) in self._dead_branch_set or entity in self._dead_entity_set

    def is_entity_dead(self, entity: str) -> bool:
        return entity in self._dead_entity_set

    def get_backtrack_candidates(self, active_entity: str) -> List[str]:
        """Return prior valid visited frontier nodes in V_{vis, t} excluding active/dead nodes."""
        return [
            e
            for e in self.visited_entities
            if e != active_entity and e not in self._dead_entity_set
        ]

    def _update_entity_meta(self, head: str, tail: str, confidence: float) -> int:
        head_hop = self.entity_hop_dist.get(head, 0)
        tail_hop = min(self.entity_hop_dist.get(tail, head_hop + 1), head_hop + 1)
        self.entity_hop_dist[tail] = tail_hop
        self.entity_max_conf[tail] = max(self.entity_max_conf.get(tail, 0.0), confidence)
        return head_hop

    def add_topo_edge(
        self,
        head: str,
        relation: str,
        tail: str,
        is_cvt_folded: bool = False,
        cvt_attributes: Optional[Dict[str, str]] = None,
        raw_cvt_edges: Optional[List[Tuple[str, str, str]]] = None,
    ) -> Optional[MemoryEdge]:
        """Add an observed triple (or auto-folded CVT edge) to E_topo at c_e = 1.0."""
        hop = self._update_entity_meta(head, tail, 1.0)
        edge = MemoryEdge(
            head=head,
            relation=relation,
            tail=tail,
            view=ViewType.TOPO,
            confidence=1.0,
            hop_distance=hop,
            derivation_order=self._next_order(),
            source_anchor=self.anchor_entity,
            is_cvt_folded=is_cvt_folded,
            cvt_attributes=dict(cvt_attributes or {}),
            raw_cvt_edges=list(raw_cvt_edges or []),
        )
        key = edge.dedup_key()
        if key in self._edge_keys:
            return None
        self._edge_keys.add(key)
        self.topo_edges.append(edge)
        return edge

    def add_logic_edge(
        self,
        head: str,
        rule: HornRule,
        tail: str,
        body_path: Sequence[Tuple[str, str, str]],
    ) -> Optional[MemoryEdge]:
        """Instantiate an entailed shortcut (u, r_h^logic, v) in E_logic at c_e = c_psi."""
        conf = rule.confidence
        # Record concrete supporting body path triples into E_topo for premise ordering if absent
        for bu, br, bv in body_path:
            self.add_topo_edge(bu, br, bv)

        hop = self._update_entity_meta(head, tail, conf)
        edge = MemoryEdge(
            head=head,
            relation=f"{rule.head_relation}^logic",
            tail=tail,
            view=ViewType.LOGIC,
            confidence=conf,
            hop_distance=hop,
            derivation_order=self._next_order(),
            source_anchor=self.anchor_entity,
            rule_id=rule.rule_id,
            body_path=list(body_path),
        )
        key = edge.dedup_key()
        if key in self._edge_keys:
            return None
        self._edge_keys.add(key)
        self.logic_edges.append(edge)
        return edge

    def add_sem_edge(
        self,
        gap_entity: str,
        passage_id: str,
        passage_text: str,
        cosine_similarity: float,
    ) -> Optional[MemoryEdge]:
        """Mount retrieved passage directly onto gap entity u in E_sem (Section 4.1).

        c_e = max(0, cos(Enc(u_text), q_gap))
        """
        conf = max(0.0, min(1.0, float(cosine_similarity)))
        hop = self.entity_hop_dist.get(gap_entity, 0)
        edge = MemoryEdge(
            head=gap_entity,
            relation="r_sem",
            tail=passage_id,
            view=ViewType.SEM,
            confidence=conf,
            hop_distance=hop,
            derivation_order=self._next_order(),
            source_anchor=self.anchor_entity,
            passage_id=passage_id,
            passage_text=passage_text,
        )
        key = edge.dedup_key()
        if key in self._edge_keys:
            return None
        self._edge_keys.add(key)
        self.sem_edges.append(edge)
        return edge

    def all_knowledge_edges(self) -> List[MemoryEdge]:
        return self.topo_edges + self.logic_edges + self.sem_edges

    def get_entity_confidence(self, entity_surface: str, normalizer: Optional[Any] = None) -> float:
        """Retrieve highest supporting view confidence for a predicted entity.

        Checks explicit/logical graph entities first, then mounted SEM passage mentions.
        """
        if entity_surface in self.entity_max_conf:
            return self.entity_max_conf[entity_surface]

        norm_fn = normalizer if normalizer is not None else (lambda s: s.strip().lower())
        target_norm = norm_fn(entity_surface)
        best_conf = 0.0
        for ent, conf in self.entity_max_conf.items():
            if norm_fn(ent) == target_norm:
                best_conf = max(best_conf, conf)

        # Check mounted SEM passages for textual grounding confidence
        for edge in self.sem_edges:
            if edge.passage_text and target_norm and target_norm in norm_fn(edge.passage_text):
                best_conf = max(best_conf, edge.confidence)
        return best_conf

    def extract_detour_paths(
        self,
        start_entity: str,
        target_entities: Iterable[str],
        max_len: int = 3,
    ) -> List[List[Tuple[str, str, str]]]:
        """Extract intra-graph detour paths p_alt: v_0 -> ... -> v_l in E_topo reaching gold targets."""
        target_set = set(target_entities)
        if not target_set:
            return []

        adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for edge in self.topo_edges:
            if edge.is_cvt_folded and edge.raw_cvt_edges:
                for u, r, v in edge.raw_cvt_edges:
                    adj[u].append((r, v))
            else:
                adj[edge.head].append((edge.relation, edge.tail))

        paths: List[List[Tuple[str, str, str]]] = []
        queue: deque[Tuple[str, List[Tuple[str, str, str]], Set[str]]] = deque(
            [(start_entity, [], {start_entity})]
        )

        while queue:
            curr, path, visited = queue.popleft()
            if len(path) >= max_len:
                continue
            for rel, nxt in adj.get(curr, []):
                if nxt in visited:
                    continue
                new_path = path + [(curr, rel, nxt)]
                if nxt in target_set:
                    paths.append(new_path)
                if len(new_path) < max_len:
                    queue.append((nxt, new_path, visited | {nxt}))
        return paths
