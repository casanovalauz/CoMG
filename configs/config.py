"""Central configuration dataclasses for CoMG (Consolidated Multi-Graph Memory).

All default hyperparameters strictly mirror Table 5 and Appendix D-E of the paper.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    """Backbone LLM and decoding configuration (Appendix D)."""

    backbone_name: str = "Qwen/Qwen3-8B"
    # Supported backbones evaluated in Table 1:
    # - meta-llama/Llama-3.1-8B-Instruct
    # - Qwen/Qwen2.5-7B-Instruct
    # - Qwen/Qwen3-4B
    # - Qwen/Qwen3-8B
    torch_dtype: str = "bfloat16"
    use_kv_cache: bool = True
    enable_thinking: bool = False  # Explicitly disabled for Qwen3 models (Appendix D)
    max_new_tokens: int = 256
    train_temperature: float = 0.7
    train_top_p: float = 0.95
    eval_temperature: float = 0.0
    device_map: str = "auto"
    use_vllm_server: bool = False
    api_base_url: Optional[str] = None
    api_key: str = "EMPTY"


@dataclass
class MemoryGroundingConfig:
    """Four-view memory substrate and multi-signal RRF grounding settings."""

    encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    rrf_kappa: int = 60  # Eq. (1) smoothing constant
    num_anchors: int = 3  # M: initial anchor count
    retrieval_budget_k: int = 3  # K: unified budget for TOPO, LOGIC, SEM, and s_struct
    max_reasoning_depth: int = 4  # T_max: finite MDP horizon
    wiki_chunk_tokens: int = 500
    min_active_rule_conf: float = 0.5  # Active rule threshold c_psi > 0.5 (Fig. 5b)
    lru_cache_size: int = 100_000


@dataclass
class LoRAConfig:
    """LoRA adapter configuration shared across SFT warm-start and GRPO."""

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class SFTConfig:
    """Warm-start SFT and seed rule bank (Psi_0) configuration."""

    offline_bfs_max_len: int = 3  # l <= 3 on incomplete training KG only
    epochs: int = 2
    learning_rate: float = 2e-4
    batch_size: int = 16
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    min_seed_rule_support: int = 2
    max_sft_examples_per_query: int = 2
    include_backtrack_demos: bool = True
    include_sem_fallback_demos: bool = True


@dataclass
class GRPOConfig:
    """Critic-free GRPO policy optimization configuration (Eq. 4-5 & Table 5)."""

    group_size: int = 4  # G: trajectories per training query
    sem_penalty_eta: float = 0.1  # eta: external retrieval penalty in Eq. (4)
    clip_epsilon: float = 0.2  # epsilon: PPO/GRPO clipping threshold in Eq. (5)
    kl_beta: float = 0.05  # beta_KL: KL regularization weight against pi_ref
    adv_eps: float = 1e-8  # varepsilon_norm: advantage stability constant
    learning_rate: float = 1e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    prompt_batch_size: int = 16  # queries per optimization step
    epochs: int = 2  # Used for Family-Incomplete and FB15k-237-Incomplete
    max_steps: Optional[int] = None  # Set to 800 for Wikidata5m-Incomplete
    relation_stratified: bool = False  # True for Wikidata5m-Incomplete (800 steps)
    grpo_inner_epochs: int = 1
    eval_every_steps: int = 100
    save_every_steps: int = 200


@dataclass
class AblationConfig:
    """Seven controlled ablation toggles matching Appendix E (Figure 3)."""

    use_grpo: bool = True  # False => w/o GRPO (evaluate pi_ref + Psi_0 directly)
    use_sem_view: bool = True  # False => w/o SEM View (disable SEM action & corpus D)
    use_logic_view: bool = True  # False => w/o LOGIC View (disable LOGIC, Psi_0, write-back)
    use_advantage_gating: bool = True  # False => w/o Advantage Gating (remove A^(g) > 0 gate)
    use_epi_hard_mask: bool = True  # False => w/o EPI Hard Mask (allow revisiting E_dead)
    use_provenance_folding: bool = True  # False => w/o Provenance & Folding (flat text)
    use_multi_signal_rrf: bool = True  # False => w/o Multi-Signal RRF (dense r_vec only)


@dataclass
class DataBackendConfig:
    """KG backend, external Wikipedia corpus, and dataset paths."""

    dataset_name: str = "FB15k-237-Incomplete"
    dataset_dir: str = "data/BRINK/FB15k-237-Incomplete"
    kg_backend: str = "local"  # "local" (in-memory triples) or "sparql" (Virtuoso)
    sparql_endpoint: str = "http://localhost:8890/sparql"
    triples_path: Optional[str] = None
    entity_names_path: Optional[str] = None
    faiss_entity_index: Optional[str] = None
    faiss_entity_meta: Optional[str] = None
    wiki_faiss_index: Optional[str] = None
    wiki_passages_path: Optional[str] = None
    private_id_mode: bool = False  # True => deterministic entity anonymization (Table 4)
    deletion_rate: float = 0.0  # For IKG-CWQ / IKG-WebQSP (0.0, 0.2, 0.4, 0.6, 0.8)


@dataclass
class CoMGConfig:
    """Top-level configuration container for CoMG."""

    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryGroundingConfig = field(default_factory=MemoryGroundingConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    data: DataBackendConfig = field(default_factory=DataBackendConfig)

    output_dir: str = "outputs/default"
    seed: int = 42
    eval_seeds: List[int] = field(default_factory=lambda: [13, 25, 42, 99, 123])
    num_workers: int = 3  # Parallel multi-anchor rollout workers at inference

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        import yaml

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CoMGConfig":
        import yaml

        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "CoMGConfig":
        cfg = cls()
        section_map = {
            "model": ModelConfig,
            "memory": MemoryGroundingConfig,
            "lora": LoRAConfig,
            "sft": SFTConfig,
            "grpo": GRPOConfig,
            "ablation": AblationConfig,
            "data": DataBackendConfig,
        }
        for key, value in raw.items():
            if key in section_map and isinstance(value, dict):
                sub_cls = section_map[key]
                current = asdict(getattr(cfg, key))
                current.update(value)
                setattr(cfg, key, sub_cls(**current))
            elif hasattr(cfg, key):
                setattr(cfg, key, copy.deepcopy(value))
        return cfg


def apply_ablation_preset(cfg: CoMGConfig, ablation_name: str) -> CoMGConfig:
    """Apply one of the seven named ablation presets from Appendix E."""
    cfg = copy.deepcopy(cfg)
    preset = ablation_name.strip().lower()
    if preset in ("none", "full", ""):
        return cfg
    if preset == "wo_grpo":
        cfg.ablation.use_grpo = False
    elif preset == "wo_sem":
        cfg.ablation.use_sem_view = False
    elif preset == "wo_logic":
        cfg.ablation.use_logic_view = False
    elif preset == "wo_advantage_gating":
        cfg.ablation.use_advantage_gating = False
    elif preset == "wo_epi_hard_mask":
        cfg.ablation.use_epi_hard_mask = False
    elif preset == "wo_provenance_folding":
        cfg.ablation.use_provenance_folding = False
    elif preset == "wo_multi_signal_rrf":
        cfg.ablation.use_multi_signal_rrf = False
    else:
        raise ValueError(
            f"Unknown ablation preset '{ablation_name}'. Expected one of: "
            "full, wo_grpo, wo_sem, wo_logic, wo_advantage_gating, "
            "wo_epi_hard_mask, wo_provenance_folding, wo_multi_signal_rrf."
        )
    return cfg
