# Datasets & External Knowledge Infrastructure

CoMG is evaluated on two complementary Incomplete KGQA benchmark suites plus an external Wikipedia passage corpus $\mathcal{D}$.

## 1. Benchmark Datasets

### A. BRINK Benchmarks
Source: [BRINK Dataset Suite](https://huggingface.co/ZDZR/datasets)

Place the official Train/Val/Test splits and incomplete triple files under `data/BRINK/`:
```text
data/BRINK/
├── Family-Incomplete/
│   ├── graph_incomplete.tsv      # tab-separated (head, relation, tail)
│   ├── train.jsonl               # 1,749 queries
│   ├── val.jsonl                 # 218 queries
│   └── test.jsonl                # 198 queries
├── FB15k-237-Incomplete/
│   ├── graph_incomplete.tsv      # 198,183 triples
│   ├── entity_names.tsv          # entity_id \t readable_name
│   ├── train.jsonl               # 4,374 queries
│   ├── val.jsonl                 # 535 queries
│   └── test.jsonl                # 540 queries
└── Wikidata5m-Incomplete/
    ├── entity_names.tsv
    ├── train.jsonl               # 27,720 queries
    ├── val.jsonl                 # 3,466 queries
    └── test.jsonl                # 3,465 queries
```

Entity anonymization (**Private ID**, Table 4) is generated deterministically at evaluation time via `comg/data_utils/loaders.py::apply_private_id_anonymization` (pass `--private_id` to `evaluate.py`).

### B. IKG-CWQ and IKG-WebQSP (Zero-Shot Cross-KG Transfer)
Source: [GoG Benchmark Releases](https://github.com/YaooXu/GoG)

All 0%–80% crucial-triple deletion splits are included directly under `data/`:
```text
data/
├── IKG-CWQ/
│   ├── cwq_0.json
│   ├── cwq_0.2.json
│   ├── cwq_0.4.json
│   ├── cwq_0.6.json
│   └── cwq_0.8.json
└── IKG-WebQSP/
    ├── web_0.json
    ├── web_0.2.json
    ├── web_0.4.json
    ├── web_0.6.json
    └── web_0.8.json
```

## 2. Knowledge Graph Server (Virtuoso) & FAISS Indices

For large Freebase / Wikidata KGs, host the cleaned RDF triples on OpenLink Virtuoso (`http://localhost:8890/sparql`) and build L2-normalized SBERT (`all-MiniLM-L6-v2`) FAISS inner-product indices for KG entities and 500-token Wikipedia chunks:

```bash
# Build dense entity FAISS index (r_vec)
python3 -m comg.data_utils.preprocess \
  --mode entities \
  --input_path data/BRINK/FB15k-237-Incomplete/entity_names.tsv \
  --output_index data/indices/fb15k237_entities.faiss \
  --output_meta data/indices/fb15k237_entities_meta.json

# Build 500-token Wikipedia passage FAISS index (D)
python3 -m comg.data_utils.preprocess \
  --mode wikipedia \
  --input_path data/wikipedia/wiki_articles.jsonl \
  --output_index data/indices/wiki_500tok.faiss \
  --output_meta data/indices/wiki_500tok.jsonl \
  --chunk_tokens 500
```
