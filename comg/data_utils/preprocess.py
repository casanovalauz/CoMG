"""Offline FAISS Inner-Product Index Builder for KG Entities and 500-Token Wikipedia Chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from comg.models.encoder import SharedSemanticEncoder


def chunk_text_by_tokens(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Segment Wikipedia articles into 500-token chunks (Appendix D & Table 5)."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()] if text.strip() else []
    chunks: List[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        seg = " ".join(words[start : start + chunk_size]).strip()
        if seg:
            chunks.append(seg)
        if start + chunk_size >= len(words):
            break
    return chunks


def build_faiss_ip_index(
    texts: List[str],
    encoder: SharedSemanticEncoder,
    output_index_path: str | Path,
    batch_size: int = 512,
) -> None:
    """Encode texts into L2-normalized SBERT vectors and save a FAISS IndexFlatIP index."""
    import faiss
    import numpy as np

    vectors = np.asarray(encoder.encode_batch(texts, batch_size=batch_size), dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    out_path = Path(output_index_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build SBERT (all-MiniLM-L6-v2) FAISS indices for CoMG entities or Wikipedia."
    )
    parser.add_argument("--mode", choices=["entities", "wikipedia"], required=True)
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_index", type=str, required=True)
    parser.add_argument("--output_meta", type=str, required=True)
    parser.add_argument("--encoder_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--chunk_tokens", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()

    encoder = SharedSemanticEncoder(model_name=args.encoder_model)
    meta_out = Path(args.output_meta)
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "entities":
        # Input TSV: entity_id \t entity_surface_name
        entity_ids: List[str] = []
        names: List[str] = []
        with Path(args.input_path).open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    entity_ids.append(parts[0].strip())
                    names.append(parts[1].strip())
        build_faiss_ip_index(names, encoder, args.output_index, batch_size=args.batch_size)
        with meta_out.open("w", encoding="utf-8") as f:
            json.dump({"entity_ids": entity_ids, "entity_names": names}, f, ensure_ascii=False)
    else:
        # Input JSONL: {"id": ..., "title": ..., "text": ...}
        chunks_meta: List[Dict[str, str]] = []
        texts: List[str] = []
        with Path(args.input_path).open("r", encoding="utf-8") as f:
            for doc_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                title = str(obj.get("title", ""))
                body = str(obj.get("text", obj.get("contents", "")))
                for c_idx, chunk in enumerate(chunk_text_by_tokens(body, chunk_size=args.chunk_tokens)):
                    cid = f"{obj.get('id', doc_idx)}_{c_idx}"
                    full_text = f"{title}: {chunk}" if title else chunk
                    chunks_meta.append({"id": cid, "title": title, "text": full_text})
                    texts.append(full_text)
        build_faiss_ip_index(texts, encoder, args.output_index, batch_size=args.batch_size)
        with meta_out.open("w", encoding="utf-8") as f:
            for item in chunks_meta:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
