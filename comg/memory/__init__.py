"""Orthogonal four-view memory substrate, topological linearization, and dual-stream evolution."""

from comg.memory.schema import DeadEndRecord, HornRule, MemoryEdge, ViewType
from comg.memory.substrate import MultiGraphMemory, RuleBank
from comg.memory.linearizer import ProvenanceLinearizer
from comg.memory.evolution import DualStreamMemoryManager, TrajectoryRecord

__all__ = [
    "ViewType",
    "MemoryEdge",
    "DeadEndRecord",
    "HornRule",
    "RuleBank",
    "MultiGraphMemory",
    "ProvenanceLinearizer",
    "DualStreamMemoryManager",
    "TrajectoryRecord",
]
