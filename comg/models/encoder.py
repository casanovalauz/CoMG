"""Shared Semantic Encoder Enc(.) using SBERT (all-MiniLM-L6-v2, d=384) and FAISS."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Cosine similarity for already normalized or unnormalized vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    denom = na * nb
    return (dot / denom) if denom > 1e-12 else 0.0


def _verbalize_relation(relation: str) -> str:
    """Convert raw KG relation URI/dot notation into readable phrase for SBERT."""
    cleaned = relation.split("/")[-1]
    cleaned = cleaned.replace(".", " ").replace("_", " ").replace("-", " ")
    return " ".join(cleaned.split())


class SharedSemanticEncoder:
    """Shared encoder Enc(.) deployed across all four memory views (Appendix D).

    Uses `sentence-transformers/all-MiniLM-L6-v2` (d = 384) producing L2-normalized
    embeddings for inner-product FAISS search and cosine similarity scoring.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        cache_size: int = 100_000,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.cache_size = cache_size
        self._model: Any = None
        self._lock = threading.Lock()
        self._text_cache: OrderedDict[str, List[float]] = OrderedDict()
        self._rel_cache: OrderedDict[str, List[float]] = OrderedDict()
        self.embedding_dim = 384

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            dim = self._model.get_sentence_embedding_dimension()
            if dim is not None:
                self.embedding_dim = int(dim)
        return self._model

    def _cache_get(self, cache: OrderedDict[str, List[float]], key: str) -> Optional[List[float]]:
        with self._lock:
            val = cache.get(key)
            if val is not None:
                cache.move_to_end(key)
            return val

    def _cache_put(self, cache: OrderedDict[str, List[float]], key: str, vec: List[float]) -> None:
        with self._lock:
            cache[key] = vec
            cache.move_to_end(key)
            if len(cache) > self.cache_size:
                cache.popitem(last=False)

    def encode_batch(self, texts: Sequence[str], batch_size: int = 256) -> List[List[float]]:
        """Encode a batch of strings into L2-normalized dense embeddings."""
        if not texts:
            return []
        results: List[Optional[List[float]]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for idx, text in enumerate(texts):
            cached = self._cache_get(self._text_cache, text)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            model = self._load_model()
            embs = model.encode(
                missing_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for idx, text, vec in zip(missing_indices, missing_texts, embs):
                vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
                self._cache_put(self._text_cache, text, vec_list)
                results[idx] = vec_list

        return [r for r in results if r is not None]

    def encode_text(self, text: str) -> List[float]:
        cached = self._cache_get(self._text_cache, text)
        if cached is not None:
            return cached
        return self.encode_batch([text])[0]

    def encode_relation(self, relation: str) -> List[float]:
        cached = self._cache_get(self._rel_cache, relation)
        if cached is not None:
            return cached
        vec = self.encode_text(_verbalize_relation(relation))
        self._cache_put(self._rel_cache, relation, vec)
        return vec

    def similarity(self, text_a: str, text_b: str) -> float:
        return cosine_similarity(self.encode_text(text_a), self.encode_text(text_b))


class HashedSemanticEncoder:
    """Deterministic lightweight token/char-ngram embedding encoder for offline unit testing.

    Provides exact cosine similarity over lexical/subword features without requiring
    network downloads of SentenceTransformer weights during CI or offline smoke tests.
    """

    def __init__(self, embedding_dim: int = 384) -> None:
        self.embedding_dim = embedding_dim
        self._cache: Dict[str, List[float]] = {}

    def _featurize(self, text: str) -> List[float]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        vec = [0.0] * self.embedding_dim
        features: List[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i:i+3]}")
        if not features:
            return vec
        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.embedding_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 2.0 if feat.startswith("w:") else 0.5
            vec[idx] += sign * weight
        return _l2_normalize(vec)

    def encode_text(self, text: str) -> List[float]:
        if text not in self._cache:
            self._cache[text] = self._featurize(text)
        return self._cache[text]

    def encode_batch(self, texts: Sequence[str], batch_size: int = 256) -> List[List[float]]:
        return [self.encode_text(t) for t in texts]

    def encode_relation(self, relation: str) -> List[float]:
        return self.encode_text(_verbalize_relation(relation))

    def similarity(self, text_a: str, text_b: str) -> float:
        return cosine_similarity(self.encode_text(text_a), self.encode_text(text_b))
