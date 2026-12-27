"""Shared runtime builders for seeding, KG backends, external corpus, and RRF grounding."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, List, Optional

from comg.env.corpus_retriever import CorpusRetriever
from comg.env.grounding import MultiSignalRRFGrounder
from comg.env.kg_backend import BaseKGBackend, LocalKGBackend, VirtuosoSPARQLBackend
from comg.models.encoder import SharedSemanticEncoder
from configs.config import CoMGConfig


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for reproducible multi-seed runs."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_encoder(cfg: CoMGConfig) -> SharedSemanticEncoder:
    return SharedSemanticEncoder(
        model_name=cfg.memory.encoder_model,
        cache_size=cfg.memory.lru_cache_size,
    )


def build_kg_backend(cfg: CoMGConfig) -> BaseKGBackend:
    if cfg.data.kg_backend == "sparql":
        return VirtuosoSPARQLBackend(
            endpoint_url=cfg.data.sparql_endpoint,
            lru_cache_size=cfg.memory.lru_cache_size,
        )

    triples_path = cfg.data.triples_path
    if not triples_path:
        base = Path(cfg.data.dataset_dir)
        for cand in ("graph_incomplete.tsv", "triples.tsv", "train_graph.tsv", "kb.txt"):
            if (base / cand).exists():
                triples_path = str(base / cand)
                break

    if not triples_path or not Path(triples_path).exists():
        raise FileNotFoundError(
            f"Local KG triple file not found for '{cfg.data.dataset_name}'. "
            f"Specify `data.triples_path` or place `graph_incomplete.tsv` inside '{cfg.data.dataset_dir}'."
        )

    entity_names_path = cfg.data.entity_names_path
    if not entity_names_path:
        cand = Path(cfg.data.dataset_dir) / "entity_names.tsv"
        if cand.exists():
            entity_names_path = str(cand)

    return LocalKGBackend.from_tsv(
        triples_path=triples_path,
        entity_names_path=entity_names_path,
    )


def build_corpus_retriever(cfg: CoMGConfig, encoder: Any) -> Optional[CorpusRetriever]:
    if not cfg.ablation.use_sem_view:
        return None
    return CorpusRetriever(
        encoder=encoder,
        faiss_index_path=cfg.data.wiki_faiss_index,
        passages_path=cfg.data.wiki_passages_path,
    )


def build_grounder(
    cfg: CoMGConfig, kg_backend: BaseKGBackend, encoder: Any
) -> MultiSignalRRFGrounder:
    entity_ids: Optional[List[str]] = None
    if cfg.data.faiss_entity_meta and Path(cfg.data.faiss_entity_meta).exists():
        with Path(cfg.data.faiss_entity_meta).open("r", encoding="utf-8") as f:
            meta = json.load(f)
            entity_ids = meta.get("entity_ids")

    return MultiSignalRRFGrounder(
        kg_backend=kg_backend,
        encoder=encoder,
        kappa=cfg.memory.rrf_kappa,
        retrieval_budget_k=cfg.memory.retrieval_budget_k,
        use_multi_signal_rrf=cfg.ablation.use_multi_signal_rrf,
        private_id_mode=cfg.data.private_id_mode,
        faiss_index_path=cfg.data.faiss_entity_index,
        entity_ids=entity_ids,
    )
