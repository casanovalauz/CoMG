"""External Wikipedia Corpus Retriever D for Semantic Compensation View (E_sem)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from comg.models.encoder import cosine_similarity


@dataclass
class Passage:
    """A 500-token chunk retrieved from external corpus D."""

    passage_id: str
    text: str
    score: float  # cos(Enc(u_text), q_gap)
    title: str = ""


class CorpusRetriever:
    """Dense passage retriever over external corpus D using shared encoder Enc(.) and FAISS.

    Supports:
      - Pre-built FAISS inner-product index over L2-normalized SBERT passage embeddings
      - Lightweight in-memory corpus (JSONL / Python list) for closed-domain or unit tests
    """

    def __init__(
        self,
        encoder: Any,
        passages: Optional[Sequence[Dict[str, str]]] = None,
        faiss_index_path: Optional[str | Path] = None,
        passages_path: Optional[str | Path] = None,
    ) -> None:
        self.encoder = encoder
        self._passages: List[Dict[str, str]] = []
        self._embeddings: List[List[float]] = []
        self._faiss_index: Any = None

        if passages_path and Path(passages_path).exists():
            self._load_passages_jsonl(passages_path)
        elif passages:
            self._passages = [dict(p) for p in passages]

        if faiss_index_path and Path(faiss_index_path).exists():
            import faiss

            self._faiss_index = faiss.read_index(str(faiss_index_path))
        elif self._passages:
            self._build_in_memory_index()

    def _load_passages_jsonl(self, path: str | Path) -> None:
        with Path(path).open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                self._passages.append(
                    {
                        "id": str(obj.get("id", f"wiki_{idx}")),
                        "title": str(obj.get("title", "")),
                        "text": str(obj.get("text", obj.get("contents", ""))),
                    }
                )

    def _build_in_memory_index(self) -> None:
        texts = [p.get("text", "") for p in self._passages]
        self._embeddings = self.encoder.encode_batch(texts)

    def is_empty(self) -> bool:
        return len(self._passages) == 0

    def retrieve(self, gap_query: str, top_k: int = 3) -> List[Passage]:
        """Retrieve Top-K passages from D ranked by cos(Enc(u_text), q_gap)."""
        if not self._passages or not gap_query.strip():
            return []

        q_emb = self.encoder.encode_text(gap_query)

        if self._faiss_index is not None:
            import numpy as np

            q_vec = np.asarray([q_emb], dtype="float32")
            scores, indices = self._faiss_index.search(q_vec, min(top_k, len(self._passages)))
            results: List[Passage] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._passages):
                    continue
                rec = self._passages[int(idx)]
                results.append(
                    Passage(
                        passage_id=rec.get("id", f"wiki_{idx}"),
                        title=rec.get("title", ""),
                        text=rec.get("text", ""),
                        score=max(0.0, float(score)),
                    )
                )
            return results

        scored: List[Passage] = []
        for idx, (rec, emb) in enumerate(zip(self._passages, self._embeddings)):
            sim = max(0.0, cosine_similarity(emb, q_emb))
            scored.append(
                Passage(
                    passage_id=rec.get("id", f"wiki_{idx}"),
                    title=rec.get("title", ""),
                    text=rec.get("text", ""),
                    score=sim,
                )
            )
        scored.sort(key=lambda p: (-p.score, p.passage_id))
        return scored[:top_k]
