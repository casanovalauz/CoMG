# Learning to Consolidate: Policy-Guided Multi-Graph Memory for Reasoning under Incomplete Knowledge Graphs (CoMG)

Anonymous repository accompanying the submission **"Learning to Consolidate: Policy-Guided Multi-Graph Memory for Reasoning under Incomplete Knowledge Graphs"**.

## Overview

**CoMG** (**Co**nsolidated **M**ulti-**G**raph Memory) couples an orthogonal four-view memory substrate with critic-free Group Relative Policy Optimization (GRPO) for Incomplete Knowledge Graph Question Answering (IKGQA):

1. **Orthogonal Four-View Memory Substrate (`comg/memory/substrate.py`)**:
   - **Topological View (`TOPO`)**: Observed KG triples (*u*, *r*, *v*) ∈ *T*<sub>0</sub> and auto-folded *n*-ary Compound Value Type (CVT) relays (*c*<sub>e</sub> = 1.0).
   - **Logical Entailment View (`LOGIC`)**: Delexicalized Horn rule bank Ψ with Laplace-smoothed empirical confidence *c*<sub>ψ</sub> = (*N*<sub>hit</sub>(ψ) + 1) / (*N*<sub>use</sub>(ψ) + 2) and parameter-free semantic soft alignment (Eq. 2).
   - **Semantic Compensation View (`SEM`)**: Direct mounting of retrieved Wikipedia passages onto gap entities (*c*<sub>e</sub> = max(0, cos(Enc(*u*<sub>text</sub>), **q**<sub>gap</sub>))), avoiding online triple extraction and entity-linking cascades.
   - **Episodic Trajectory View (`EPI`)**: Intra-query working memory logging visited entities *V*<sub>vis,t</sub> and falsified/exhausted/zero-out-degree branches *E*<sub>dead,t</sub> for zero-LLM-call deterministic Hard Action Masking.
2. **Parameter-Free Multi-Signal RRF Grounding (`comg/env/grounding.py`)**: Fuses dense semantic rank (*r*<sub>vec</sub>, auto-dropped under Private ID), BM25 lexical/identifier rank (*r*<sub>lex</sub>), and local relational signature rank (*r*<sub>struct</sub>) via Eq. (1).
3. **Provenance-Aware Topological Linearization (`comg/memory/linearizer.py`)**: Causal topological ordering, provenance/confidence scaffolding (`<view:...> <conf:...>`, Eq. 3), inline CVT folding, and single-line dead-end summaries.
4. **Dual-Stream Evolution & Critic-Free GRPO (`comg/memory/evolution.py`, `comg/training/grpo_trainer.py`)**:
   - **Fast Path**: Deterministic *E*<sub>epi</sub> updates per action (zero LLM calls, reset per query).
   - **Slow Path**: Training-only dual-gated (*Â*<sup>(*g*)</sup> > 0 ∧ *v*<sub>*l*</sub> ∈ *Y*<sub>*q*</sub>) delexicalization of verified intra-graph detours into Ψ, with strict freezing of (π<sub>θ</sub>, Ψ) at inference for exact order invariance.

---

## Repository Structure

```text
CoMG/
├── configs/
│   ├── config.py                # Dataclass configs & 7 controlled ablation presets (Table 5 & Appendix E)
│   ├── brink_default.yaml       # Family-Incomplete / FB15k-237-Incomplete training & eval config
│   ├── wikidata5m.yaml          # Wikidata5m-Incomplete (800 relation-stratified GRPO steps)
│   ├── transfer_ikg.yaml        # Zero-shot transfer to IKG-CWQ / IKG-WebQSP (0%–80% deletion)
│   └── private_id.yaml          # Entity anonymization (Private ID) evaluation config
├── comg/
│   ├── memory/
│   │   ├── schema.py            # MemoryEdge, DeadEndRecord, HornRule (Laplace smoothing)
│   │   ├── substrate.py         # MultiGraphMemory & RuleBank (Eq. 2 soft alignment & instantiation)
│   │   ├── linearizer.py        # Causal TopoSort, Eq. 3 provenance tags, CVT & dead-end folding
│   │   └── evolution.py         # Fast-path EPI updates & dual-gated slow-path consolidation
│   ├── env/
│   │   ├── kg_backend.py        # LocalKGBackend (with BFS & CVT folding) & VirtuosoSPARQLBackend
│   │   ├── corpus_retriever.py  # External Wikipedia corpus D retriever (SBERT + FAISS)
│   │   ├── grounding.py         # Multi-signal RRF grounding (Eq. 1; auto Private ID backoff)
│   │   └── mdp_env.py           # Finite-horizon MDP, Hard Action Mask, parallel multi-anchor inference
│   ├── models/
│   │   ├── encoder.py           # Shared SBERT encoder Enc(.) (all-MiniLM-L6-v2, d=384)
│   │   └── controller.py        # Unified LoRA controller pi_theta (Qwen3 thinking-off, GRPO logprobs/KL)
│   ├── prompts/
│   │   └── controller_prompts.py# Unified controller prompt specification & action parser (Appendix I)
│   ├── training/
│   │   ├── reward.py            # Eq. 4 trajectory utility reward & critic-free group advantages
│   │   ├── sft_warmstart.py     # Offline BFS (l <= 3) seed rule mining (Psi_0) & warm-start SFT (pi_ref)
│   │   └── grpo_trainer.py      # Eq. 5 clipped KL-regularized GRPO trainer + slow-path write-back
│   ├── data_utils/
│   │   ├── loaders.py           # BRINK, IKG-CWQ, IKG-WebQSP loaders + Private ID anonymizer
│   │   └── preprocess.py        # Offline FAISS index builder for KG entities & 500-token Wiki chunks
│   ├── eval/
│   │   └── metrics.py           # Hits@1, Macro F1, Ret.(%), view routing stats, order invariance check
│   └── runtime.py               # Shared seeding and component factories
├── train_sft.py                 # Stage 1: Seed rule bank Psi_0 mining & warm-start SFT (pi_ref)
├── train_grpo.py                # Stage 2: Critic-free GRPO & slow-path consolidation (Algorithm 1 Phase 1)
├── evaluate.py                  # Stage 3: Frozen parallel multi-anchor evaluation (Algorithm 1 Phase 2)
├── scripts/
│   ├── run_brink.sh             # Table 1 reproduction across 5 fixed seeds (13, 25, 42, 99, 123)
│   ├── run_transfer.sh          # Table 2 & Figure 4 zero-shot transfer (0%–80% deletion)
│   ├── run_private_id.sh        # Table 4 entity anonymization faithfulness evaluation
│   └── run_ablations.sh         # Figure 3 & Appendix E seven controlled ablations
├── data/README.md               # Dataset downloads, Virtuoso setup, and FAISS indexing instructions
└── tests/test_comg_pipeline.py  # Self-contained offline verification suite (no GPU/API required)
```

---

## Installation

```bash
pip install -r requirements.txt
```

### Quick Offline Verification (No GPU or External Data Required)

Verify all core equations (Eq. 1–5), four-view memory transitions, CVT folding, Private ID grounding, advantage-gated slow-path consolidation, deterministic Hits@1 tie-breaking, and strict test-time order invariance:

```bash
python3 -m unittest discover -s tests -v
```

---

## Reproducing Paper Results

1. **Prepare Data & Indices**: Follow [`data/README.md`](data/README.md) to place BRINK, IKG-CWQ, IKG-WebQSP, and build FAISS indices.
2. **BRINK Main Experiments (Table 1, 5 Seeds)**:
   ```bash
   bash scripts/run_brink.sh FB15k-237-Incomplete Qwen/Qwen3-8B
   bash scripts/run_brink.sh Family-Incomplete Qwen/Qwen3-8B
   bash scripts/run_brink.sh Wikidata5m-Incomplete Qwen/Qwen3-8B
   ```
3. **Zero-Shot Cross-KG Transfer & Sparsity Robustness (Table 2 & Figure 4)**:
   ```bash
   bash scripts/run_transfer.sh \
     outputs/brink_Wikidata5m-Incomplete_Qwen_Qwen3-8B/seed_42/final_adapter \
     outputs/brink_Wikidata5m-Incomplete_Qwen_Qwen3-8B/seed_42/rule_bank.json \
     Qwen/Qwen3-8B
   ```
4. **Structural Faithfulness under Entity Anonymization (Table 4)**:
   ```bash
   bash scripts/run_private_id.sh \
     outputs/brink_FB15k-237-Incomplete_Qwen_Qwen3-8B/seed_42/final_adapter \
     outputs/brink_FB15k-237-Incomplete_Qwen_Qwen3-8B/seed_42/rule_bank.json \
     62.5 \
     Qwen/Qwen3-8B
   ```
5. **Controlled Ablation Study (Figure 3 & Appendix E)**:
   ```bash
   bash scripts/run_ablations.sh \
     outputs/brink_FB15k-237-Incomplete_Qwen_Qwen3-8B/sft_warmstart/sft_adapter \
     outputs/brink_FB15k-237-Incomplete_Qwen_Qwen3-8B/sft_warmstart/seed_rule_bank.json
   ```
6. **Hyperparameter Sensitivity Sweeps (Appendix F / Figure 6)**:
   Override `--eta`, `--t_max`, `--group_size`, or `--budget_k` directly in `train_grpo.py`.

---

## Default Hyperparameters

All defaults in `configs/config.py` match Table 5 of the paper:
- Encoder: `sentence-transformers/all-MiniLM-L6-v2` (*d* = 384)
- Grounding & MDP: κ = 60, *M* = 3, *K* = 3, *T*<sub>max</sub> = 4
- SFT & LoRA: BFS bound *l* ≤ 3, 2 epochs, lr = 2 × 10<sup>-4</sup>, LoRA *r* = 16, α = 32, dropout = 0.05 on (*W*<sub>q</sub>, *W*<sub>k</sub>, *W*<sub>v</sub>, *W*<sub>o</sub>)
- GRPO: *G* = 4, η = 0.1, ε = 0.2, β<sub>KL</sub> = 0.05, ε<sub>norm</sub> = 10<sup>-8</sup>, lr = 1 × 10<sup>-5</sup>, batch size = 16
- Decoding: `bfloat16`, `enable_thinking=False` for Qwen3, train *T* = 0.7 / top-*p* = 0.95, eval greedy *T* = 0.0
- Random seeds: `13, 25, 42, 99, 123`
