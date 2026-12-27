"""Provenance-Aware Topological Linearization and CVT/Dead-End Folding (Section 4.3)."""

from __future__ import annotations

from typing import Callable, List, Optional

from comg.memory.schema import MemoryEdge, ViewType
from comg.memory.substrate import MultiGraphMemory


_VIEW_DERIVATION_PRIORITY = {
    ViewType.TOPO: 0,  # Premises first
    ViewType.LOGIC: 1,  # Entailed shortcuts after premises
    ViewType.SEM: 2,  # External compensation passages after intra-graph edges
}


class ProvenanceLinearizer:
    """Compiles accumulated multi-view subgraph M_{sub, t} into prompt context C_t.

    Implements the three stages of Section 4.3:
      1. Causal Topological Ordering: TopoSort by hop distance & derivation order.
      2. Provenance-Tagged Scaffolding (Eq. 3): <view:...> <conf:...> content(e).
      3. CVT and Dead-End Folding: inline CVT attributes + single-line E_{dead, t} summary.

    When `use_provenance_folding=False`, faithfully implements the
    `w/o Provenance & Folding` ablation (Appendix E).
    """

    def __init__(
        self,
        use_provenance_folding: bool = True,
        max_passage_chars: int = 420,
        max_dead_end_items: int = 6,
    ) -> None:
        self.use_provenance_folding = use_provenance_folding
        self.max_passage_chars = max_passage_chars
        self.max_dead_end_items = max_dead_end_items

    def topo_sort_edges(self, edges: List[MemoryEdge]) -> List[MemoryEdge]:
        """Causal topological ordering placing lower-hop premises before entailed heads."""
        return sorted(
            edges,
            key=lambda e: (
                e.hop_distance,
                _VIEW_DERIVATION_PRIORITY.get(e.view, 99),
                e.derivation_order,
            ),
        )

    def _verbalize_edge(
        self,
        edge: MemoryEdge,
        entity_label_fn: Optional[Callable[[str], str]] = None,
    ) -> List[str]:
        """Render edge content(e), applying CVT folding when enabled."""
        lbl = entity_label_fn if entity_label_fn is not None else (lambda x: x)

        if edge.view == ViewType.TOPO:
            if edge.is_cvt_folded and not self.use_provenance_folding and edge.raw_cvt_edges:
                # Ablation (w/o Provenance & Folding): render raw uncollapsed 2-hop CVT triples
                return [f"({lbl(u)}, {r}, {lbl(v)})" for u, r, v in edge.raw_cvt_edges]
            head_str = lbl(edge.head)
            tail_str = lbl(edge.tail)
            if edge.is_cvt_folded and edge.cvt_attributes:
                attrs = ", ".join(f"{k}={lbl(v)}" for k, v in edge.cvt_attributes.items())
                return [f"({head_str}, {edge.relation}, {tail_str} | {attrs})"]
            return [f"({head_str}, {edge.relation}, {tail_str})"]

        if edge.view == ViewType.LOGIC:
            head_str = lbl(edge.head)
            tail_str = lbl(edge.tail)
            suffix = f" [via {edge.rule_id}]" if (edge.rule_id and self.use_provenance_folding) else ""
            return [f"({head_str}, {edge.relation}, {tail_str}){suffix}"]

        if edge.view == ViewType.SEM:
            head_str = lbl(edge.head)
            snippet = (edge.passage_text or "").replace("\n", " ").strip()
            if len(snippet) > self.max_passage_chars:
                snippet = snippet[: self.max_passage_chars].rstrip() + "..."
            return [f'({head_str}, r_sem, "{snippet}")']

        return [f"({lbl(edge.head)}, {edge.relation}, {lbl(edge.tail)})"]

    def linearize(
        self,
        memory: MultiGraphMemory,
        entity_label_fn: Optional[Callable[[str], str]] = None,
    ) -> str:
        """Serialize M_{sub, t} into context string C_t matching Eq. (3) and Appendix I."""
        ordered_edges = self.topo_sort_edges(memory.all_knowledge_edges())
        lines: List[str] = []

        for edge in ordered_edges:
            contents = self._verbalize_edge(edge, entity_label_fn=entity_label_fn)
            for content in contents:
                if self.use_provenance_folding:
                    lines.append(f"<view:{edge.view.value}> <conf:{edge.confidence:.2f}> {content}")
                else:
                    # Flat concatenation without <view:> or <conf:> provenance tags
                    lines.append(content)

        # Stage 3: Single-line deterministic dead-end summary from E_{dead, t}
        if self.use_provenance_folding and memory.dead_ends:
            lbl = entity_label_fn if entity_label_fn is not None else (lambda x: x)
            rendered = []
            for rec in memory.dead_ends[-self.max_dead_end_items :]:
                if rec.relation is not None:
                    rendered.append(f"({lbl(rec.entity)}, {rec.relation}) -> {rec.reason} branch masked")
                else:
                    rendered.append(f"({lbl(rec.entity)}) -> {rec.reason} node masked")
            summary = "; ".join(rendered)
            lines.append(f"[Pruned EPI]: {summary} (pruned: {len(memory.dead_ends)})")

        if not lines:
            return "(No evidence gathered yet.)"
        return "\n".join(lines)
