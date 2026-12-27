"""Unified Knowledge Graph Backends: In-Memory Local Graph & OpenLink Virtuoso SPARQL.

Supports:
  - BRINK local triple graphs (Family-Incomplete, FB15k-237-Incomplete, Wikidata5m-Incomplete)
  - Entity Anonymization (Private ID) deterministic surface mapping
  - Freebase / Wikidata Virtuoso SPARQL endpoint with LRU caching
  - Automatic 2-hop Compound Value Type (CVT) relay traversal & attribute folding
  - Per-query crucial-triple deletion masks (IKG-CWQ & IKG-WebQSP at 0%-80% deletion)
  - Bounded bidirectional BFS (l <= 3) on training graphs for SFT warm-start and Psi_0
"""

from __future__ import annotations

import abc
import threading
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass
class NeighborEdge:
    """Resolved outgoing edge from entity `head`, optionally folding an intermediate CVT relay."""

    head: str
    relation: str
    tail: str
    is_cvt_folded: bool = False
    cvt_attributes: Dict[str, str] = field(default_factory=dict)
    raw_cvt_edges: List[Tuple[str, str, str]] = field(default_factory=list)

    @property
    def target(self) -> str:
        return self.tail


class BaseKGBackend(abc.ABC):
    """Abstract interface over local in-memory and Virtuoso SPARQL knowledge graphs."""

    @abc.abstractmethod
    def get_outgoing_relations(self, entity: str) -> List[str]:
        """Return observed outgoing relation labels N_R(entity)."""

    @abc.abstractmethod
    def get_neighbors(self, entity: str, relation: str) -> List[NeighborEdge]:
        """Return resolved neighbors along `relation`, auto-traversing CVT relays."""

    @abc.abstractmethod
    def get_entity_name(self, entity_id: str) -> str:
        """Map an entity identifier to its readable (or anonymized Private ID) label."""

    @abc.abstractmethod
    def get_all_entities(self) -> List[str]:
        """Return known entity IDs (for local indexing / grounding)."""

    @abc.abstractmethod
    def get_all_relations(self) -> List[str]:
        """Return all observed relation labels R."""

    def set_deleted_triples(self, triples: Iterable[Tuple[str, str, str]]) -> None:
        """Register per-query deleted crucial triples (for IKG-CWQ / IKG-WebQSP)."""
        self._deleted_triples: Set[Tuple[str, str, str]] = set(triples)

    def clear_deleted_triples(self) -> None:
        self._deleted_triples = set()


class LocalKGBackend(BaseKGBackend):
    """In-memory triple-store KG backend with automatic CVT folding and bounded BFS."""

    def __init__(
        self,
        triples: Optional[Sequence[Tuple[str, str, str]]] = None,
        entity_names: Optional[Dict[str, str]] = None,
        cvt_entities: Optional[Set[str]] = None,
        private_id_map: Optional[Dict[str, str]] = None,
        add_reverse_edges: bool = False,
    ) -> None:
        self._adj: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        self._rev_adj: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        self._entities: Set[str] = set()
        self._relations: Set[str] = set()
        self._entity_names: Dict[str, str] = dict(entity_names or {})
        self._cvt_entities: Set[str] = set(cvt_entities or set())
        self._private_id_map: Dict[str, str] = dict(private_id_map or {})
        self._deleted_triples: Set[Tuple[str, str, str]] = set()
        self._add_reverse_edges = add_reverse_edges

        if triples:
            for h, r, t in triples:
                self.add_triple(h, r, t)

    def add_triple(self, head: str, relation: str, tail: str) -> None:
        self._entities.add(head)
        self._entities.add(tail)
        self._relations.add(relation)
        if tail not in self._adj[head][relation]:
            self._adj[head][relation].append(tail)
        if head not in self._rev_adj[tail][relation]:
            self._rev_adj[tail][relation].append(head)
        if self._add_reverse_edges:
            inv_rel = f"inv:{relation}"
            self._relations.add(inv_rel)
            if head not in self._adj[tail][inv_rel]:
                self._adj[tail][inv_rel].append(head)
            if tail not in self._rev_adj[head][inv_rel]:
                self._rev_adj[head][inv_rel].append(tail)

    def mark_cvt(self, entity_id: str) -> None:
        self._cvt_entities.add(entity_id)

    def is_cvt_node(self, entity_id: str) -> bool:
        if entity_id in self._cvt_entities:
            return True
        # Heuristic: Freebase MID with no surface name in entity_names table
        if entity_id.startswith(("m.", "g.")) and self._entity_names and entity_id not in self._entity_names:
            return True
        return False

    def _is_deleted(self, h: str, r: str, t: str) -> bool:
        return (h, r, t) in self._deleted_triples

    def get_entity_name(self, entity_id: str) -> str:
        if self._private_id_map and entity_id in self._private_id_map:
            return self._private_id_map[entity_id]
        return self._entity_names.get(entity_id, entity_id)

    def get_all_entities(self) -> List[str]:
        return sorted(self._entities - self._cvt_entities)

    def get_all_relations(self) -> List[str]:
        return sorted(self._relations)

    def get_outgoing_relations(self, entity: str) -> List[str]:
        rels: List[str] = []
        for rel, tails in self._adj.get(entity, {}).items():
            if any(not self._is_deleted(entity, rel, t) for t in tails):
                rels.append(rel)
        return rels

    def get_neighbors(self, entity: str, relation: str) -> List[NeighborEdge]:
        """Expand along `relation` and automatically fold 2-hop CVT relays (Section 4.2 & 4.3)."""
        raw_tails = [
            t for t in self._adj.get(entity, {}).get(relation, []) if not self._is_deleted(entity, relation, t)
        ]
        resolved: List[NeighborEdge] = []
        seen_targets: Set[Tuple[str, str]] = set()

        for tail in raw_tails:
            if not self.is_cvt_node(tail):
                key = (relation, tail)
                if key not in seen_targets:
                    seen_targets.add(key)
                    resolved.append(NeighborEdge(head=entity, relation=relation, tail=tail))
                continue

            # Auto-traverse 2-hop CVT relay: entity --r1--> cvt --r2--> target
            cvt_edges = self._adj.get(tail, {})
            # Collect auxiliary scalar/context attributes on the CVT node
            cvt_attrs: Dict[str, str] = {}
            relay_targets: List[Tuple[str, str]] = []
            for r2, next_nodes in cvt_edges.items():
                for nxt in next_nodes:
                    if nxt == entity or self._is_deleted(tail, r2, nxt):
                        continue
                    if len(self._adj.get(nxt, {})) == 0 and nxt not in self._entity_names:
                        cvt_attrs[r2] = nxt
                    else:
                        relay_targets.append((r2, nxt))

            if not relay_targets:
                # Fallback: keep all outgoing CVT links as targets if no entity target separated
                for r2, next_nodes in cvt_edges.items():
                    for nxt in next_nodes:
                        if nxt != entity and not self._is_deleted(tail, r2, nxt):
                            relay_targets.append((r2, nxt))

            for r2, nxt in relay_targets:
                folded_rel = f"{relation} -> {r2}"
                key = (folded_rel, nxt)
                if key in seen_targets:
                    continue
                seen_targets.add(key)
                resolved.append(
                    NeighborEdge(
                        head=entity,
                        relation=folded_rel,
                        tail=nxt,
                        is_cvt_folded=True,
                        cvt_attributes=dict(cvt_attrs),
                        raw_cvt_edges=[(entity, relation, tail), (tail, r2, nxt)],
                    )
                )
        return resolved

    def bidirectional_bfs(
        self,
        start: str,
        targets: Set[str],
        max_len: int = 3,
        max_paths: int = 8,
    ) -> List[List[Tuple[str, str, str]]]:
        """Bounded bidirectional BFS (l <= 3) over observed graph for SFT & seed Psi_0 (Appendix D)."""
        if not targets or start not in self._entities:
            return []
        valid_targets = [t for t in targets if t in self._entities]
        if not valid_targets:
            return []

        half_f = (max_len + 1) // 2
        half_b = max_len - half_f

        # Forward expansion from `start`: node -> list of paths from start
        fwd_paths: Dict[str, List[List[Tuple[str, str, str]]]] = defaultdict(list)
        fwd_paths[start].append([])
        fwd_queue: deque[Tuple[str, List[Tuple[str, str, str]]]] = deque([(start, [])])
        while fwd_queue:
            curr, path = fwd_queue.popleft()
            if len(path) >= half_f:
                continue
            for rel in self.get_outgoing_relations(curr):
                for edge in self.get_neighbors(curr, rel):
                    nxt = edge.tail
                    if nxt == start or any(u == nxt for u, _, _ in path):
                        continue
                    new_path = path + [(curr, edge.relation, nxt)]
                    if len(fwd_paths[nxt]) < max_paths:
                        fwd_paths[nxt].append(new_path)
                        if len(new_path) < half_f:
                            fwd_queue.append((nxt, new_path))

        # Collect direct hits found during forward pass
        found: List[List[Tuple[str, str, str]]] = []
        seen_sigs: Set[Tuple[Tuple[str, str, str], ...]] = set()
        for tgt in valid_targets:
            for p in fwd_paths.get(tgt, []):
                if p and len(p) <= max_len:
                    sig = tuple(p)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        found.append(p)

        if half_b == 0 or len(found) >= max_paths:
            return found[:max_paths]

        # Backward expansion from `valid_targets`
        for tgt in valid_targets:
            bwd_queue: deque[Tuple[str, List[Tuple[str, str, str]]]] = deque([(tgt, [])])
            while bwd_queue and len(found) < max_paths:
                curr, rev_path = bwd_queue.popleft()
                if len(rev_path) >= half_b:
                    continue
                for rel, heads in self._rev_adj.get(curr, {}).items():
                    for h in heads:
                        if self._is_deleted(h, rel, curr):
                            continue
                        if h == tgt or any(v == h for _, _, v in rev_path):
                            continue
                        step_path = [(h, rel, curr)] + rev_path
                        if h in fwd_paths:
                            for fp in fwd_paths[h]:
                                full = fp + step_path
                                if 1 <= len(full) <= max_len:
                                    sig = tuple(full)
                                    if sig not in seen_sigs:
                                        seen_sigs.add(sig)
                                        found.append(full)
                                        if len(found) >= max_paths:
                                            break
                        if len(step_path) < half_b and len(found) < max_paths:
                            bwd_queue.append((h, step_path))

        return found[:max_paths]

    @classmethod
    def from_tsv(
        cls,
        triples_path: str | Path,
        entity_names_path: Optional[str | Path] = None,
        delimiter: str = "\t",
        add_reverse_edges: bool = False,
    ) -> "LocalKGBackend":
        """Load a TSV/space-delimited triple file (standard BRINK / FB15k-237 / Family format)."""
        entity_names: Dict[str, str] = {}
        if entity_names_path and Path(entity_names_path).exists():
            with Path(entity_names_path).open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        entity_names[parts[0].strip()] = parts[1].strip()

        triples: List[Tuple[str, str, str]] = []
        with Path(triples_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(delimiter) if delimiter in line else line.split()
                if len(parts) >= 3:
                    triples.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))

        return cls(
            triples=triples,
            entity_names=entity_names,
            add_reverse_edges=add_reverse_edges,
        )


class VirtuosoSPARQLBackend(BaseKGBackend):
    """OpenLink Virtuoso SPARQL backend with LRU neighborhood cache and CVT auto-traversal."""

    FREEBASE_PREFIX = "http://rdf.freebase.com/ns/"
    IGNORED_REL_PREFIXES = (
        "type.object.",
        "common.topic.",
        "kg.object_profile.",
        "freebase.",
    )

    def __init__(
        self,
        endpoint_url: str = "http://localhost:8890/sparql",
        lru_cache_size: int = 100_000,
        timeout: int = 15,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.lru_cache_size = lru_cache_size
        self.timeout = timeout
        self._deleted_triples: Set[Tuple[str, str, str]] = set()
        self._lock = threading.Lock()
        self._rel_cache: OrderedDict[str, List[str]] = OrderedDict()
        self._nbr_cache: OrderedDict[Tuple[str, str], List[NeighborEdge]] = OrderedDict()
        self._name_cache: OrderedDict[str, str] = OrderedDict()
        self._known_relations: Set[str] = set()

    def _query_sparql(self, query: str) -> List[Dict[str, Any]]:
        from SPARQLWrapper import JSON, SPARQLWrapper

        sparql = SPARQLWrapper(self.endpoint_url)
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        sparql.setTimeout(self.timeout)
        res = sparql.query().convert()
        return res.get("results", {}).get("bindings", [])

    def _strip_ns(self, uri: str) -> str:
        if uri.startswith(self.FREEBASE_PREFIX):
            return uri[len(self.FREEBASE_PREFIX) :]
        return uri

    def _lru_get(self, cache: OrderedDict[Any, Any], key: Any) -> Any:
        with self._lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            return None

    def _lru_put(self, cache: OrderedDict[Any, Any], key: Any, val: Any) -> None:
        with self._lock:
            cache[key] = val
            cache.move_to_end(key)
            if len(cache) > self.lru_cache_size:
                cache.popitem(last=False)

    def get_entity_name(self, entity_id: str) -> str:
        cached = self._lru_get(self._name_cache, entity_id)
        if cached is not None:
            return cached
        if not entity_id.startswith(("m.", "g.")):
            return entity_id
        q = (
            "PREFIX ns: <http://rdf.freebase.com/ns/>\n"
            f"SELECT ?name WHERE {{ ns:{entity_id} ns:type.object.name ?name . "
            "FILTER (langMatches(lang(?name), 'en')) } LIMIT 1"
        )
        try:
            rows = self._query_sparql(q)
            name = rows[0]["name"]["value"] if rows else entity_id
        except Exception:
            name = entity_id
        self._lru_put(self._name_cache, entity_id, name)
        return name

    def _is_cvt_mid(self, mid: str) -> bool:
        if not mid.startswith(("m.", "g.")):
            return False
        return self.get_entity_name(mid) == mid

    def get_outgoing_relations(self, entity: str) -> List[str]:
        cached = self._lru_get(self._rel_cache, entity)
        if cached is None:
            q = (
                "PREFIX ns: <http://rdf.freebase.com/ns/>\n"
                f"SELECT DISTINCT ?r WHERE {{ ns:{entity} ?r ?o . }} LIMIT 200"
            )
            try:
                rows = self._query_sparql(q)
            except Exception:
                rows = []
            rels = []
            for row in rows:
                r = self._strip_ns(row["r"]["value"])
                if not r.startswith(self.IGNORED_REL_PREFIXES):
                    rels.append(r)
                    self._known_relations.add(r)
            cached = sorted(set(rels))
            self._lru_put(self._rel_cache, entity, cached)

        if not self._deleted_triples:
            return list(cached)
        # Filter out relations where all outgoing targets were deleted for this query
        filtered = []
        for rel in cached:
            if self.get_neighbors(entity, rel):
                filtered.append(rel)
        return filtered

    def get_neighbors(self, entity: str, relation: str) -> List[NeighborEdge]:
        cache_key = (entity, relation)
        cached = self._lru_get(self._nbr_cache, cache_key)
        if cached is None:
            q = (
                "PREFIX ns: <http://rdf.freebase.com/ns/>\n"
                f"SELECT DISTINCT ?o WHERE {{ ns:{entity} ns:{relation} ?o . }} LIMIT 100"
            )
            try:
                rows = self._query_sparql(q)
            except Exception:
                rows = []

            edges: List[NeighborEdge] = []
            for row in rows:
                tail = self._strip_ns(row["o"]["value"])
                if self._is_cvt_mid(tail):
                    # Auto-traverse 2-hop CVT node
                    q2 = (
                        "PREFIX ns: <http://rdf.freebase.com/ns/>\n"
                        f"SELECT DISTINCT ?r2 ?o2 WHERE {{ ns:{tail} ?r2 ?o2 . }} LIMIT 50"
                    )
                    try:
                        rows2 = self._query_sparql(q2)
                    except Exception:
                        rows2 = []
                    for r2_row in rows2:
                        r2 = self._strip_ns(r2_row["r2"]["value"])
                        o2 = self._strip_ns(r2_row["o2"]["value"])
                        if r2.startswith(self.IGNORED_REL_PREFIXES) or o2 == entity:
                            continue
                        edges.append(
                            NeighborEdge(
                                head=entity,
                                relation=f"{relation} -> {r2}",
                                tail=o2,
                                is_cvt_folded=True,
                                raw_cvt_edges=[(entity, relation, tail), (tail, r2, o2)],
                            )
                        )
                else:
                    edges.append(NeighborEdge(head=entity, relation=relation, tail=tail))
            cached = edges
            self._lru_put(self._nbr_cache, cache_key, cached)

        if not self._deleted_triples:
            return list(cached)

        valid: List[NeighborEdge] = []
        for edge in cached:
            if edge.is_cvt_folded and edge.raw_cvt_edges:
                if any(t in self._deleted_triples for t in edge.raw_cvt_edges):
                    continue
            elif (edge.head, edge.relation, edge.tail) in self._deleted_triples:
                continue
            valid.append(edge)
        return valid

    def get_all_entities(self) -> List[str]:
        return list(self._name_cache.keys())

    def get_all_relations(self) -> List[str]:
        return sorted(self._known_relations)
