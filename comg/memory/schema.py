"""Typed data structures for CoMG's orthogonal four-view memory substrate."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ViewType(str, Enum):
    """Four orthogonal memory views (Section 4.1)."""

    TOPO = "TOPO"
    LOGIC = "LOGIC"
    SEM = "SEM"
    EPI = "EPI"


@dataclass
class MemoryEdge:
    """A provenance-tagged edge in M_t = (V_t, E_t) with confidence c_e in [0, 1]."""

    head: str
    relation: str
    tail: str
    view: ViewType
    confidence: float
    hop_distance: int = 0
    derivation_order: int = 0
    source_anchor: Optional[str] = None

    # Optional CVT folding metadata (Section 4.3)
    is_cvt_folded: bool = False
    cvt_attributes: Dict[str, str] = field(default_factory=dict)
    raw_cvt_edges: List[Tuple[str, str, str]] = field(default_factory=list)

    # Optional LOGIC view metadata
    rule_id: Optional[str] = None
    body_path: List[Tuple[str, str, str]] = field(default_factory=list)

    # Optional SEM view metadata (direct passage mounting onto gap entity u)
    passage_id: Optional[str] = None
    passage_text: Optional[str] = None

    def dedup_key(self) -> Tuple[Any, ...]:
        if self.view == ViewType.SEM:
            return (self.view.value, self.head, self.passage_id or self.tail)
        return (self.view.value, self.head, self.relation, self.tail)


@dataclass(frozen=True)
class DeadEndRecord:
    """Intra-query dead-end entry logged in E_{dead, t} (Section 4.1 & 4.2)."""

    entity: str
    relation: Optional[str] = None  # None indicates entity-level dead end / zero-out-degree
    reason: str = "exhausted"  # "exhausted", "falsified", "zero_out_degree", "backtracked"

    def format_short(self) -> str:
        if self.relation is not None:
            return f"({self.entity}, {self.relation}) -> {self.reason} branch masked"
        return f"({self.entity}) -> {self.reason} node masked"


@dataclass
class HornRule:
    """Delexicalized Horn rule template psi: r_1(X, Z_1) ^ ... ^ r_l(Z_{l-1}, Y) => r_h(X, Y).

    Empirical confidence uses Laplace smoothing (Section 4.1):
        c_psi = (N_hit(psi) + 1) / (N_use(psi) + 2)
    Initialized at N_hit = N_use = 1 upon consolidation so c_psi = 2/3 > 0.5.
    """

    rule_id: str
    body_relations: Tuple[str, ...]
    head_relation: str
    n_hit: int = 1
    n_use: int = 1
    # Cached dense relation embeddings (list of float lists or numpy arrays)
    body_embeddings: Optional[List[Any]] = field(default=None, repr=False)
    head_embedding: Optional[Any] = field(default=None, repr=False)

    @property
    def confidence(self) -> float:
        """Laplace-smoothed empirical confidence c_psi in (0, 1)."""
        return float(self.n_hit + 1) / float(self.n_use + 2)

    @property
    def signature(self) -> Tuple[Tuple[str, ...], str]:
        return (tuple(self.body_relations), self.head_relation)

    @property
    def length(self) -> int:
        return len(self.body_relations)

    def format_template(self) -> str:
        """Format rule matching Appendix I prompt serialization."""
        l = len(self.body_relations)
        if l == 1:
            body_str = f"{self.body_relations[0]}(X, Y)"
        elif l == 2:
            body_str = f"{self.body_relations[0]}(X, Z) ^ {self.body_relations[1]}(Z, Y)"
        else:
            atoms: List[str] = []
            for idx, rel in enumerate(self.body_relations):
                lhs = "X" if idx == 0 else f"Z{idx}"
                rhs = "Y" if idx == l - 1 else f"Z{idx + 1}"
                atoms.append(f"{rel}({lhs}, {rhs})")
            body_str = " ^ ".join(atoms)
        return f"{self.rule_id}: {body_str} => {self.head_relation}(X, Y) [conf: {self.confidence:.2f}]"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "body_relations": list(self.body_relations),
            "head_relation": self.head_relation,
            "n_hit": self.n_hit,
            "n_use": self.n_use,
            "confidence": round(self.confidence, 6),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HornRule":
        return cls(
            rule_id=data["rule_id"],
            body_relations=tuple(data["body_relations"]),
            head_relation=data["head_relation"],
            n_hit=int(data.get("n_hit", 1)),
            n_use=int(data.get("n_use", 1)),
        )
