"""Unified Dataset Loaders for BRINK, IKG-CWQ, IKG-WebQSP, and Private ID Anonymization."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from comg.env.kg_backend import LocalKGBackend


def _read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("Questions", data.get("data", []))


def load_brink_split(dataset_dir: str | Path, split: str = "test") -> List[Dict[str, Any]]:
    """Load official Train/Val/Test split for BRINK benchmarks (Table 2).

    Supports standard BRINK JSON/JSONL files (`{split}.jsonl` or `{split}.json`).
    """
    base = Path(dataset_dir)
    candidates = [
        base / f"{split}.jsonl",
        base / f"{split}.json",
        base / f"{split}_incomplete.jsonl",
        base / f"{split}_incomplete.json",
    ]
    file_path = next((p for p in candidates if p.exists()), None)
    if file_path is None:
        raise FileNotFoundError(
            f"Could not find BRINK split '{split}' under '{base}'. "
            f"Checked: {[str(c) for c in candidates]}"
        )

    raw_rows = _read_json_or_jsonl(file_path)
    normalized: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        qid = str(row.get("id", row.get("question_id", f"{split}_{idx}")))
        question = str(row.get("question", row.get("query", "")))

        # Topic/anchor entities
        raw_topic = row.get("topic_entities", row.get("topic_entity", row.get("head_entity")))
        if isinstance(raw_topic, dict):
            topic_entities = list(raw_topic.keys())
        elif isinstance(raw_topic, list):
            topic_entities = [str(x) for x in raw_topic]
        elif isinstance(raw_topic, str) and raw_topic:
            topic_entities = [raw_topic]
        else:
            topic_entities = []

        # Gold answers (surface names and optional entity IDs)
        raw_ans = row.get("answers", row.get("answer", row.get("tail_entities", [])))
        if isinstance(raw_ans, str):
            answers = [raw_ans]
        else:
            answers = [str(a) for a in raw_ans]

        raw_ans_ids = row.get("answer_ids", row.get("tail_ids", answers))
        answer_ids = [raw_ans_ids] if isinstance(raw_ans_ids, str) else [str(a) for a in raw_ans_ids]

        target_rel = row.get("target_relation", row.get("head_relation", row.get("relation")))
        normalized.append(
            {
                "id": qid,
                "question": question,
                "topic_entities": topic_entities,
                "answers": answers,
                "answer_ids": answer_ids,
                "target_relation": target_rel,
                "deleted_triples": [],
            }
        )
    return normalized


def load_ikg_cwq(file_path: str | Path) -> List[Dict[str, Any]]:
    """Load GoG / IDLC formatted IKG-CWQ split (`cwq_0.json` .. `cwq_0.8.json`)."""
    rows = _read_json_or_jsonl(Path(file_path))
    samples: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        topic_map = row.get("topic_entity") or {}
        topic_entities = list(topic_map.keys()) if isinstance(topic_map, dict) else list(topic_map)
        raw_ans = row.get("answer", [])
        answers = [raw_ans] if isinstance(raw_ans, str) else [str(a) for a in raw_ans]
        crucial = row.get("mid_crucial_triples") or row.get("crucial_triples") or []
        deleted = [
            (str(t[0]), str(t[1]), str(t[2]))
            for t in crucial
            if isinstance(t, (list, tuple)) and len(t) >= 3
        ]
        samples.append(
            {
                "id": str(row.get("ID", f"cwq_{idx}")),
                "question": str(row.get("question", "")),
                "topic_entities": topic_entities,
                "answers": answers,
                "answer_ids": answers,
                "target_relation": None,
                "deleted_triples": deleted,
            }
        )
    return samples


def load_ikg_webqsp(file_path: str | Path) -> List[Dict[str, Any]]:
    """Load GoG / IDLC formatted IKG-WebQSP split (`web_0.json` .. `web_0.8.json`)."""
    rows = _read_json_or_jsonl(Path(file_path))
    samples: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        parses = row.get("Parses") or []
        topic_entities: List[str] = []
        answers: List[str] = []
        answer_ids: List[str] = []

        if parses:
            first = parses[0]
            mid = first.get("TopicEntityMid")
            if mid:
                topic_entities.append(str(mid))
            for ans_obj in first.get("Answers") or []:
                ent_name = ans_obj.get("EntityName") or ans_obj.get("AnswerArgument")
                ent_id = ans_obj.get("AnswerArgument") or ent_name
                if ent_name:
                    answers.append(str(ent_name))
                if ent_id:
                    answer_ids.append(str(ent_id))
        else:
            raw_topic = row.get("topic_entity") or {}
            topic_entities = list(raw_topic.keys()) if isinstance(raw_topic, dict) else list(raw_topic)
            raw_ans = row.get("answer", [])
            answers = [raw_ans] if isinstance(raw_ans, str) else [str(a) for a in raw_ans]
            answer_ids = list(answers)

        crucial = row.get("mid_crucial_triples") or row.get("crucial_triples") or []
        deleted = [
            (str(t[0]), str(t[1]), str(t[2]))
            for t in crucial
            if isinstance(t, (list, tuple)) and len(t) >= 3
        ]
        samples.append(
            {
                "id": str(row.get("QuestionId", row.get("ID", f"webqsp_{idx}"))),
                "question": str(row.get("RawQuestion", row.get("question", ""))),
                "topic_entities": topic_entities,
                "answers": answers,
                "answer_ids": answer_ids,
                "target_relation": None,
                "deleted_triples": deleted,
            }
        )
    return samples


def load_dataset(
    dataset_name: str,
    dataset_dir: str | Path,
    split: str = "test",
    deletion_rate: float = 0.0,
) -> List[Dict[str, Any]]:
    """Route dataset loading across BRINK, IKG-CWQ, and IKG-WebQSP."""
    name_low = dataset_name.lower()
    base = Path(dataset_dir)
    rate_str = "0" if deletion_rate == 0.0 else f"{deletion_rate:g}"

    if "cwq" in name_low:
        path = base / f"cwq_{rate_str}.json"
        return load_ikg_cwq(path)
    if "webqsp" in name_low or "web" in name_low:
        path = base / f"web_{rate_str}.json"
        return load_ikg_webqsp(path)
    return load_brink_split(base, split=split)


def apply_private_id_anonymization(
    kg_backend: LocalKGBackend,
    samples: Sequence[Dict[str, Any]],
    prefix: str = "ENT",
) -> Tuple[LocalKGBackend, List[Dict[str, Any]], Dict[str, str]]:
    """Deterministically anonymize all entity surface names into Private IDs (Appendix B.1).

    Replaces readable entity strings in both KG and queries/answers with opaque IDs
    (`ENT_000001`, ...) while leaving graph topology and relation labels strictly untouched.
    """
    all_entities = sorted(kg_backend._entities)
    id_to_private: Dict[str, str] = {}
    surface_to_private: Dict[str, str] = {}

    for idx, eid in enumerate(all_entities, start=1):
        priv = f"{prefix}_{idx:06d}"
        id_to_private[eid] = priv
        orig_name = kg_backend.get_entity_name(eid)
        surface_to_private[orig_name] = priv
        surface_to_private[eid] = priv

    # Clone KG with Private ID surface mapping while preserving edges & relations intact
    anon_kg = LocalKGBackend(
        entity_names=dict(id_to_private),
        cvt_entities=set(kg_backend._cvt_entities),
        private_id_map=dict(id_to_private),
    )
    for h, rel_map in kg_backend._adj.items():
        for r, tails in rel_map.items():
            for t in tails:
                anon_kg.add_triple(h, r, t)

    # Sort surfaces longest-first to avoid partial substring replacement collisions
    ordered_surfaces = sorted(
        [(surf, priv) for surf, priv in surface_to_private.items() if surf],
        key=lambda x: -len(x[0]),
    )

    anon_samples: List[Dict[str, Any]] = []
    for sample in samples:
        item = copy.deepcopy(sample)
        q_text = item["question"]
        for surf, priv in ordered_surfaces:
            if surf in q_text:
                q_text = re.sub(
                    rf"(?<![A-Za-z0-9_]){re.escape(surf)}(?![A-Za-z0-9_])",
                    priv,
                    q_text,
                )
        item["question"] = q_text
        item["answers"] = [
            surface_to_private.get(a, id_to_private.get(a, a)) for a in item.get("answers", [])
        ]
        item["answer_ids"] = list(item.get("answer_ids", item["answers"]))
        anon_samples.append(item)

    return anon_kg, anon_samples, id_to_private
