"""Parameter-Free Multi-Signal RRF Grounding (Section 4.2, Eq. 1).

Combines up to three ranking modalities:
  1. Dense semantic rank r_vec(v) via cos(e_v, q) (automatically dropped under Private ID)
  2. Sparse lexical rank r_lex(v) via BM25 keyword / exact identifier overlap
  3. Local topological rank r_struct(v) via s_struct(v) = (1/K) sum_{r in Top-K(N_R(v))} cos(e_r, q)

Fused via Reciprocal Rank Fusion (Eq. 1):
    S_anc(v) = sum_{m in I_mod} 1 / (kappa + r_m(v))
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from comg.models.encoder import cosine_similarity

_OPAQUE_ID_PATTERN = re.compile(
    r"^(?:ENT|ENTITY|ANON|PRIV|NODE|ID|E)[_\-]?\d+$|^[mg]\.[0-9a-z_]+$|^Q\d+$",
    re.IGNORECASE,
)


def is_opaque_identifier(label: str) -> bool:
    """Detect anonymized / Private ID entity strings where surface semantics are uninformative."""
    return bool(_OPAQUE_ID_PATTERN.match(label.strip()))


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class _SimpleBM25:
    """Self-contained Okapi BM25 scorer (used when rank_bm25 is not installed)."""

    def __init__(self, corpus_tokens: Sequence[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        df: Counter[str] = Counter()
        total_len = 0

        for toks in corpus_tokens:
            counts = Counter(toks)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(toks))
            total_len += len(toks)
            for term in counts:
                df[term] += 1

        self.avgdl = (total_len / self.corpus_size) if self.corpus_size > 0 else 1.0
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query_tokens: Sequence[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        for idx in range(self.corpus_size):
            freqs = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            score = 0.0
            for qtok in query_tokens:
                tf = freqs.get(qtok, 0)
                if tf == 0:
                    continue
                score += self.idf.get(qtok, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            scores[idx] = score
        return scores


class MultiSignalRRFGrounder:
    """Parameter-free RRF multi-anchor entity grounder (Eq. 1)."""

    def __init__(
        self,
        kg_backend: Any,
        encoder: Any,
        kappa: int = 60,
        retrieval_budget_k: int = 3,
        use_multi_signal_rrf: bool = True,
        private_id_mode: bool = False,
        faiss_index_path: Optional[str] = None,
        entity_ids: Optional[Sequence[str]] = None,
    ) -> None:
        self.kg_backend = kg_backend
        self.encoder = encoder
        self.kappa = kappa
        self.retrieval_budget_k = retrieval_budget_k
        self.use_multi_signal_rrf = use_multi_signal_rrf
        self.private_id_mode = private_id_mode

        self.entity_ids: List[str] = list(entity_ids) if entity_ids is not None else kg_backend.get_all_entities()
        self.entity_labels: List[str] = [kg_backend.get_entity_name(eid) for eid in self.entity_ids]
        self._label_to_ids: Dict[str, List[str]] = {}
        for eid, lbl in zip(self.entity_ids, self.entity_labels):
            self._label_to_ids.setdefault(lbl.lower(), []).append(eid)

        self._faiss_index: Any = None
        self._entity_embeddings: List[List[float]] = []
        self._bm25: Any = None
        self._build_indices(faiss_index_path)

    def _build_indices(self, faiss_index_path: Optional[str]) -> None:
        if not self.entity_ids:
            return
        # 1. Sparse lexical BM25 index (r_lex)
        tokenized_docs = [_tokenize(lbl) for lbl in self.entity_labels]
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(tokenized_docs)
        except ImportError:
            self._bm25 = _SimpleBM25(tokenized_docs)

        # 2. Dense semantic index (r_vec)
        if faiss_index_path:
            import faiss

            self._faiss_index = faiss.read_index(faiss_index_path)
        elif not self.private_id_mode:
            self._entity_embeddings = self.encoder.encode_batch(self.entity_labels)

    def _should_drop_dense(self, question: str) -> bool:
        """Auto-drop dense r_vec under Private ID / opaque identifiers (Section 4.2 & Appendix D)."""
        if not self.use_multi_signal_rrf:
            # Ablation (w/o Multi-Signal RRF): strictly dense r_vec only
            return False
        if self.private_id_mode:
            return True
        if self.entity_labels:
            sample = self.entity_labels[: min(50, len(self.entity_labels))]
            opaque_ratio = sum(1 for lbl in sample if is_opaque_identifier(lbl)) / len(sample)
            if opaque_ratio >= 0.8:
                return True
        return False

    def _dense_ranks(
        self, query_emb: Sequence[float], candidate_pool: Sequence[str], top_n: int
    ) -> Dict[str, int]:
        if self._faiss_index is not None:
            import numpy as np

            q_vec = np.asarray([query_emb], dtype="float32")
            _, indices = self._faiss_index.search(q_vec, min(top_n, len(self.entity_ids)))
            ranks: Dict[str, int] = {}
            for rank_pos, idx in enumerate(indices[0], start=1):
                if 0 <= idx < len(self.entity_ids):
                    ranks[self.entity_ids[int(idx)]] = rank_pos
            return ranks

        scored: List[Tuple[float, str]] = []
        id_to_idx = {eid: i for i, eid in enumerate(self.entity_ids)}
        for eid in candidate_pool:
            idx = id_to_idx.get(eid)
            if idx is not None and idx < len(self._entity_embeddings):
                emb = self._entity_embeddings[idx]
            else:
                emb = self.encoder.encode_text(self.kg_backend.get_entity_name(eid))
            scored.append((cosine_similarity(emb, query_emb), eid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return {eid: rank for rank, (_, eid) in enumerate(scored[:top_n], start=1)}

    def _lexical_ranks(
        self, question: str, candidate_pool: Sequence[str], top_n: int
    ) -> Dict[str, int]:
        q_lower = question.lower()
        q_tokens = _tokenize(question)
        id_to_idx = {eid: i for i, eid in enumerate(self.entity_ids)}

        bm25_scores: Sequence[float] = (
            self._bm25.get_scores(q_tokens) if (self._bm25 is not None and self.entity_ids) else []
        )

        scored: List[Tuple[float, str]] = []
        for eid in candidate_pool:
            label = self.kg_backend.get_entity_name(eid)
            lbl_lower = label.lower()
            idx = id_to_idx.get(eid)
            score = float(bm25_scores[idx]) if (idx is not None and idx < len(bm25_scores)) else 0.0
            # Exact identifier / surface mention match boost (critical for Private ID & exact names)
            if lbl_lower and re.search(rf"(?<![a-z0-9_]){re.escape(lbl_lower)}(?![a-z0-9_])", q_lower):
                score += 10.0
            elif eid.lower() in q_lower:
                score += 10.0
            if score > 0.0:
                scored.append((score, eid))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return {eid: rank for rank, (_, eid) in enumerate(scored[:top_n], start=1)}

    def _structural_ranks(
        self, query_emb: Sequence[float], candidate_pool: Sequence[str], top_n: int
    ) -> Dict[str, int]:
        """Compute local topological signature score s_struct(v) (Section 4.2):

            s_struct(v) = (1 / K) * sum_{r in Top-K(N_R(v))} cos(e_r, q)
        """
        k = self.retrieval_budget_k
        scored: List[Tuple[float, str]] = []
        for eid in candidate_pool:
            rels = self.kg_backend.get_outgoing_relations(eid)
            if not rels:
                scored.append((0.0, eid))
                continue
            sims = sorted(
                (max(0.0, cosine_similarity(self.encoder.encode_relation(r), query_emb)) for r in rels),
                reverse=True,
            )
            top_sims = sims[:k]
            s_struct = sum(top_sims) / float(k)
            if s_struct > 0.0:
                scored.append((s_struct, eid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return {eid: rank for rank, (_, eid) in enumerate(scored[:top_n], start=1)}

    def ground(
        self,
        question: str,
        top_m: int = 3,
        candidate_entities: Optional[Sequence[str]] = None,
        candidate_pool_size: int = 64,
    ) -> List[Tuple[str, float]]:
        """Return top-M grounded anchor entities [(entity_id, rrf_score), ...] via Eq. (1)."""
        pool = list(candidate_entities) if candidate_entities is not None else list(self.entity_ids)
        if not pool:
            return []

        query_emb = self.encoder.encode_text(question)
        drop_dense = self._should_drop_dense(question)

        # Ablation: w/o Multi-Signal RRF (dense r_vec only)
        if not self.use_multi_signal_rrf:
            r_vec = self._dense_ranks(query_emb, pool, top_n=min(len(pool), max(top_m, candidate_pool_size)))
            fused = [(eid, 1.0 / (self.kappa + rank)) for eid, rank in r_vec.items()]
            fused.sort(key=lambda x: (-x[1], x[0]))
            return fused[:top_m]

        top_n = min(len(pool), max(top_m * 4, candidate_pool_size))
        r_lex = self._lexical_ranks(question, pool, top_n=top_n)
        r_vec = {} if drop_dense else self._dense_ranks(query_emb, pool, top_n=top_n)

        # Evaluate local structural signature on shortlisted candidates for efficiency
        shortlist = list(dict.fromkeys(list(r_lex.keys()) + list(r_vec.keys())))
        if not shortlist:
            shortlist = pool[:top_n]
        r_struct = self._structural_ranks(query_emb, shortlist, top_n=len(shortlist))

        active_modalities: List[Dict[str, int]] = [r_lex, r_struct]
        if not drop_dense:
            active_modalities.append(r_vec)

        scores: List[Tuple[str, float]] = []
        for eid in shortlist:
            s_anc = sum(
                1.0 / float(self.kappa + mod_ranks[eid])
                for mod_ranks in active_modalities
                if eid in mod_ranks
            )
            scores.append((eid, s_anc))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_m]
