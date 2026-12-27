"""Self-contained unit and end-to-end verification suite for CoMG.

Runs completely offline (no GPU, API key, or external dataset downloads required) to verify:
  - Eq. (1): Multi-signal RRF grounding & automatic Private ID dense backoff
  - Eq. (2): Soft-aligned Horn rule scoring, Laplace confidence, and cross-schema instantiation
  - Eq. (3): Provenance-aware topological linearization, CVT folding, and dead-end folding
  - Eq. (4): Trajectory utility reward with SEM penalty and critic-free group advantages
  - Dual-stream evolution: fast-path EPI hard masking & advantage-gated slow-path consolidation
  - Phase 2 isolated parallel multi-anchor inference, deterministic Hits@1 tie-breaking,
    and strict 0.00% variance test-time order invariance
  - Qualitative Cases 1 & 2 (Appendix H, Table 6) end-to-end
  - All 7 controlled ablation toggles (Appendix E) & offline BFS seed rule mining
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

from comg.data_utils.loaders import (
    apply_private_id_anonymization,
    load_ikg_cwq,
    load_ikg_webqsp,
)
from comg.env.corpus_retriever import CorpusRetriever
from comg.env.grounding import MultiSignalRRFGrounder, is_opaque_identifier
from comg.env.kg_backend import LocalKGBackend
from comg.env.mdp_env import CoMGEpisodeEnv, MultiAnchorInferenceEngine, normalize_answer
from comg.eval.metrics import (
    compute_hits_at_1,
    compute_macro_f1,
    compute_relative_retention,
    compute_view_routing_proportions,
    summarize_multi_seed,
    verify_order_invariance,
)
from comg.memory.evolution import DualStreamMemoryManager, StepRecord, TrajectoryRecord
from comg.memory.linearizer import ProvenanceLinearizer
from comg.memory.substrate import MultiGraphMemory, RuleBank
from comg.models.controller import GenerationResult
from comg.models.encoder import HashedSemanticEncoder
from comg.prompts.controller_prompts import parse_controller_output
from comg.training.reward import (
    compute_exact_match,
    compute_group_advantages,
    compute_set_f1,
    compute_trajectory_reward,
)
from comg.training.sft_warmstart import mine_seed_rules_and_sft_data
from configs.config import CoMGConfig, apply_ablation_preset


class ScriptedController:
    """Deterministic test double emitting scripted Thought/Action responses."""

    def __init__(self, script_fn) -> None:
        self.script_fn = script_fn
        self.calls = 0

    def generate_action(self, prompt: str, training: bool = False) -> GenerationResult:
        self.calls += 1
        text = self.script_fn(prompt)
        return GenerationResult(
            text=text,
            sequence_logprob=-0.5,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
        )


def _build_case_study_kg_and_corpus():
    """Construct the exact mini-KG and corpus reproducing Cases 1 & 2 (Appendix H, Table 6)."""
    triples = [
        # Case 1: Ramble Elementary School <-> m.0b6xs_g (CVT) <-> Bill Clinton
        # (Bill Clinton, vice_president, Al Gore) is deleted!
        ("e_ramble", "education.institution_cvt", "m.0b6xs_g"),
        ("m.0b6xs_g", "education.student", "e_clinton"),
        ("m.0b6xs_g", "education.year", "1956"),
        ("e_clinton", "education.attended", "e_ramble"),
        # Case 2: Central America -> contains -> {Panama, Guatemala}; Guatemala -> borders -> El Salvador
        # (Central America, contains, El Salvador) and currency edges are deleted!
        ("e_ca", "contains", "e_panama"),
        ("e_ca", "contains", "e_guatemala"),
        ("e_guatemala", "borders", "e_elsalvador"),
        ("e_ca", "located_in", "e_americas"),
    ]
    entity_names = {
        "e_ramble": "Ramble Elementary School",
        "e_clinton": "Bill Clinton",
        "e_ca": "Central America",
        "e_panama": "Panama",
        "e_guatemala": "Guatemala",
        "e_elsalvador": "El Salvador",
        "e_americas": "Americas",
    }
    kg = LocalKGBackend(triples=triples, entity_names=entity_names, cvt_entities={"m.0b6xs_g"})
    passages = [
        {
            "id": "wiki_clinton_vp",
            "title": "Bill Clinton Presidency",
            "text": "Bill Clinton served as the 42nd President of the United States with Al Gore as his Vice President.",
        },
        {
            "id": "wiki_ca_usd",
            "title": "Dollarization in Central America",
            "text": "Among Central American countries, Panama and El Salvador use the United States Dollar as official currency.",
        },
        {
            "id": "wiki_distractor",
            "title": "Geography of Europe",
            "text": "The Euro is the official currency used by most member states of the European Union.",
        },
    ]
    return kg, passages


class TestCoMGPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.encoder = HashedSemanticEncoder(embedding_dim=128)
        self.kg, self.passages = _build_case_study_kg_and_corpus()
        self.corpus = CorpusRetriever(encoder=self.encoder, passages=self.passages)

    def test_config_and_all_seven_ablations(self) -> None:
        cfg = CoMGConfig()
        self.assertEqual(cfg.memory.rrf_kappa, 60)
        self.assertEqual(cfg.memory.num_anchors, 3)
        self.assertEqual(cfg.memory.retrieval_budget_k, 3)
        self.assertEqual(cfg.memory.max_reasoning_depth, 4)
        self.assertEqual(cfg.grpo.group_size, 4)
        self.assertAlmostEqual(cfg.grpo.sem_penalty_eta, 0.1)
        self.assertEqual(cfg.eval_seeds, [13, 25, 42, 99, 123])

        for preset, attr in [
            ("wo_grpo", "use_grpo"),
            ("wo_sem", "use_sem_view"),
            ("wo_logic", "use_logic_view"),
            ("wo_advantage_gating", "use_advantage_gating"),
            ("wo_epi_hard_mask", "use_epi_hard_mask"),
            ("wo_provenance_folding", "use_provenance_folding"),
            ("wo_multi_signal_rrf", "use_multi_signal_rrf"),
        ]:
            abl_cfg = apply_ablation_preset(cfg, preset)
            self.assertFalse(getattr(abl_cfg.ablation, attr))

    def test_multi_signal_rrf_and_private_id_grounding(self) -> None:
        grounder = MultiSignalRRFGrounder(
            kg_backend=self.kg,
            encoder=self.encoder,
            kappa=60,
            retrieval_budget_k=3,
        )
        anchors = grounder.ground(
            "Which Central America countries use the United States Dollar?", top_m=3
        )
        self.assertEqual(anchors[0][0], "e_ca")

        # Private ID entity anonymization: dense r_vec auto-drops, r_lex + r_struct anchor accurately
        samples = [
            {
                "id": "q_priv",
                "question": "Which countries does Central America contain?",
                "topic_entities": ["e_ca"],
                "answers": ["Panama", "El Salvador"],
            }
        ]
        anon_kg, anon_samples, id_map = apply_private_id_anonymization(self.kg, samples)
        priv_ca = id_map["e_ca"]
        self.assertTrue(is_opaque_identifier(priv_ca))
        self.assertIn(priv_ca, anon_samples[0]["question"])
        self.assertNotIn("Central America", anon_samples[0]["question"])

        anon_grounder = MultiSignalRRFGrounder(
            kg_backend=anon_kg,
            encoder=self.encoder,
            kappa=60,
            retrieval_budget_k=3,
            private_id_mode=True,
        )
        self.assertTrue(anon_grounder._should_drop_dense(anon_samples[0]["question"]))
        anon_anchors = anon_grounder.ground(anon_samples[0]["question"], top_m=3)
        self.assertEqual(anon_anchors[0][0], "e_ca")

    def test_rule_bank_eq2_soft_alignment_and_freeze(self) -> None:
        bank = RuleBank(min_active_conf=0.5)
        rule, is_new = bank.add_rule(
            body_relations=("contains", "borders"),
            head_relation="contains",
            encoder=self.encoder,
        )
        self.assertTrue(is_new)
        # Initialized at N_hit=N_use=1 => c_psi = (1+1)/(1+2) = 2/3 > 0.5
        self.assertAlmostEqual(rule.confidence, 2.0 / 3.0, places=6)
        self.assertIn("contains(X, Z) ^ borders(Z, Y) => contains(X, Y)", rule.format_template())

        # Instantiate rule on Central America -> discovers El Salvador via Guatemala
        inst = bank.instantiate_rule(rule, "e_ca", self.kg, self.encoder)
        targets = [t for t, _ in inst]
        self.assertIn("e_elsalvador", targets)

        # Save, reload frozen, verify strict freeze prohibits write-back
        with tempfile.TemporaryDirectory() as tmpdir:
            rpath = Path(tmpdir) / "psi.json"
            bank.save(rpath)
            loaded = RuleBank.load(rpath, encoder=self.encoder, freeze=True)
            self.assertEqual(len(loaded), 1)
            with self.assertRaises(RuntimeError):
                loaded.add_rule(("borders",), "contains", encoder=self.encoder)

    def test_provenance_linearization_cvt_folding_and_ablation(self) -> None:
        mem = MultiGraphMemory()
        mem.reset("e_ramble")
        edges = self.kg.get_neighbors("e_ramble", "education.institution_cvt")
        self.assertEqual(len(edges), 1)
        self.assertTrue(edges[0].is_cvt_folded)
        self.assertEqual(edges[0].tail, "e_clinton")
        self.assertEqual(edges[0].cvt_attributes.get("education.year"), "1956")

        mem.add_topo_edge(
            head=edges[0].head,
            relation=edges[0].relation,
            tail=edges[0].tail,
            is_cvt_folded=edges[0].is_cvt_folded,
            cvt_attributes=edges[0].cvt_attributes,
            raw_cvt_edges=edges[0].raw_cvt_edges,
        )
        mem.mark_dead_end("e_ramble", "education.institution_cvt", reason="exhausted")

        # Full provenance & folding
        lin_full = ProvenanceLinearizer(use_provenance_folding=True)
        txt_full = lin_full.linearize(mem, entity_label_fn=self.kg.get_entity_name)
        self.assertIn("<view:TOPO> <conf:1.00>", txt_full)
        self.assertIn("Bill Clinton", txt_full)
        self.assertIn("education.year=1956", txt_full)
        self.assertIn("[Pruned EPI]:", txt_full)

        # Ablation: w/o Provenance & Folding (uncollapsed 2-hop CVT, no tags, no Pruned EPI)
        lin_flat = ProvenanceLinearizer(use_provenance_folding=False)
        txt_flat = lin_flat.linearize(mem, entity_label_fn=self.kg.get_entity_name)
        self.assertNotIn("<view:TOPO>", txt_flat)
        self.assertNotIn("<conf:", txt_flat)
        self.assertNotIn("[Pruned EPI]:", txt_flat)
        self.assertIn("m.0b6xs_g", txt_flat)

    def test_reward_eq4_and_advantage_gated_slow_path(self) -> None:
        r_good = compute_trajectory_reward({"Al Gore"}, {"Al Gore"}, num_sem_calls=0, sem_penalty_eta=0.1)
        r_sem = compute_trajectory_reward({"Al Gore"}, {"Al Gore"}, num_sem_calls=1, sem_penalty_eta=0.1)
        r_bad = compute_trajectory_reward({"Joe Biden"}, {"Al Gore"}, num_sem_calls=1, sem_penalty_eta=0.1)
        self.assertAlmostEqual(r_good, 1.0)
        self.assertAlmostEqual(r_sem, 0.9)
        self.assertAlmostEqual(r_bad, -0.1)

        advs = compute_group_advantages([r_good, r_sem, r_bad, r_bad])
        self.assertGreater(advs[0], 0.0)
        self.assertLess(advs[2], 0.0)
        self.assertAlmostEqual(sum(advs), 0.0, places=6)

        # Advantage-gated slow-path consolidation: negative-advantage detour must be rejected
        bank = RuleBank()
        mgr = DualStreamMemoryManager(rule_bank=bank, encoder=self.encoder, use_advantage_gating=True)
        good_traj = TrajectoryRecord(
            query_id="q1",
            question="Central America contains?",
            anchor_entity="e_ca",
            gold_answers={"e_elsalvador"},
            target_relation="contains",
            detour_paths=[[("e_ca", "contains", "e_guatemala"), ("e_guatemala", "borders", "e_elsalvador")]],
            advantage=1.2,
        )
        bad_traj = TrajectoryRecord(
            query_id="q1",
            question="Central America contains?",
            anchor_entity="e_ca",
            gold_answers={"e_elsalvador"},
            target_relation="contains",
            detour_paths=[[("e_ca", "located_in", "e_americas"), ("e_americas", "noisy_rel", "e_elsalvador")]],
            advantage=-0.8,
        )
        stats = mgr.slow_path_consolidate_group([good_traj, bad_traj])
        self.assertEqual(stats["newly_consolidated"], 1)
        self.assertEqual(len(bank), 1)

        # Ablation: w/o Advantage Gating allows bad_traj detour to pollute Psi
        bank_ungated = RuleBank()
        mgr_ungated = DualStreamMemoryManager(
            rule_bank=bank_ungated, encoder=self.encoder, use_advantage_gating=False
        )
        mgr_ungated.slow_path_consolidate_group([good_traj, bad_traj])
        self.assertEqual(len(bank_ungated), 2)

    def test_case1_and_case2_end_to_end_and_order_invariance(self) -> None:
        bank = RuleBank()
        rule, _ = bank.add_rule(("contains", "borders"), "contains", encoder=self.encoder)
        bank.freeze()

        def scripted_policy(prompt: str) -> str:
            if "Ramble Elementary School" in prompt:
                if "Al Gore" in prompt:
                    return "Thought: Mounted presidency passage names Al Gore.\nAction: FINISH[Al Gore]"
                if "Bill Clinton" in prompt:
                    return (
                        "Thought: Explicit vice_president edge is missing at Bill Clinton; invoking SEM.\n"
                        "Action: SEM[Bill Clinton vice president]"
                    )
                return (
                    "Thought: Expand CVT relation from Ramble Elementary School.\n"
                    "Action: TOPO[education.institution_cvt]"
                )
            # Case 2: Central America USD countries
            if "United States Dollar as official currency" in prompt:
                return "Thought: Verified Panama and El Salvador.\nAction: FINISH[El Salvador | Panama]"
            if "contains^logic" in prompt:
                return (
                    "Thought: Regional candidates recovered via LOGIC; invoking SEM for USD adoption.\n"
                    "Action: SEM[Central America Panama El Salvador United States Dollar currency]"
                )
            if "contains hard-masked" in prompt or "[Pruned EPI]" in prompt:
                return f"Thought: Apply rule {rule.rule_id} to recover El Salvador.\nAction: LOGIC[{rule.rule_id}]"
            return "Thought: Expand explicit contains from Central America.\nAction: TOPO[contains]"

        controller = ScriptedController(scripted_policy)
        grounder = MultiSignalRRFGrounder(kg_backend=self.kg, encoder=self.encoder)
        engine = MultiAnchorInferenceEngine(
            kg_backend=self.kg,
            corpus_retriever=self.corpus,
            encoder=self.encoder,
            grounder=grounder,
            rule_bank=bank,
            controller=controller,
            num_anchors=2,
            num_workers=2,
        )

        # Case 1
        res1 = engine.predict(
            query_id="case_1",
            question="Who was the vice president of the President who attended Ramble Elementary School?",
            given_anchors=["e_ramble"],
        )
        self.assertEqual(res1["top1_prediction"], "Al Gore")
        self.assertEqual(set(res1["predicted_set"]), {"Al Gore"})

        # Case 2
        res2 = engine.predict(
            query_id="case_2",
            question="Which Central American countries use the United States Dollar currency?",
            given_anchors=["e_ca"],
        )
        self.assertEqual(set(res2["predicted_set"]), {"El Salvador", "Panama"})
        props = compute_view_routing_proportions(res2["trajectories"])
        self.assertAlmostEqual(props["TOPO"] + props["LOGIC"] + props["SEM"], 100.0, places=4)

        # Verify strict test-time order invariance (0.00% variance across permutations)
        samples = [
            {
                "id": "case_1",
                "question": "Who was the vice president of the President who attended Ramble Elementary School?",
                "topic_entities": ["e_ramble"],
                "answers": ["Al Gore"],
            },
            {
                "id": "case_2",
                "question": "Which Central American countries use the United States Dollar currency?",
                "topic_entities": ["e_ca"],
                "answers": ["El Salvador", "Panama"],
            },
        ]
        inv = verify_order_invariance(engine, samples, permutation_seeds=(13, 25, 42))
        self.assertTrue(inv["order_invariant"])
        self.assertEqual(inv["hits1_max_diff"], 0.0)
        self.assertEqual(inv["f1_max_diff"], 0.0)

    def test_offline_bfs_seed_rule_mining_and_sft_examples(self) -> None:
        cfg = CoMGConfig()
        cfg.sft.min_seed_rule_support = 1
        train_samples = [
            {
                "id": "tr_1",
                "question": "Which countries does Central America contain?",
                "topic_entities": ["e_ca"],
                "answers": ["El Salvador"],
                "answer_ids": ["e_elsalvador"],
                "target_relation": "contains",
            },
            {
                "id": "tr_2",
                "question": "Who was Bill Clinton's vice president?",
                "topic_entities": ["e_clinton"],
                "answers": ["Al Gore"],
                "answer_ids": ["e_algore_missing"],
                "target_relation": "vice_president",
            },
        ]
        seed_bank, sft_examples = mine_seed_rules_and_sft_data(
            train_samples=train_samples,
            kg_backend=self.kg,
            corpus_retriever=self.corpus,
            encoder=self.encoder,
            cfg=cfg,
        )
        self.assertEqual(len(seed_bank), 1)
        action_types = {ex.action_type for ex in sft_examples}
        self.assertIn("FINISH", action_types)
        self.assertIn("SEM", action_types)
        self.assertIn("BACKTRACK", action_types)
        self.assertTrue("LOGIC" in action_types or "TOPO" in action_types)

    def test_metrics_and_ikg_loaders(self) -> None:
        self.assertAlmostEqual(compute_hits_at_1(["Al Gore", "Wrong"], [{"Al Gore"}, {"Panama"}]), 50.0)
        self.assertAlmostEqual(
            compute_macro_f1([{"El Salvador", "Panama"}, {"Panama"}], [{"El Salvador", "Panama"}, {"El Salvador", "Panama"}]),
            100.0 * (1.0 + 2.0 / 3.0) / 2.0,
            places=4,
        )
        self.assertAlmostEqual(compute_relative_retention(47.5, 62.5), 76.0, places=4)
        summary = summarize_multi_seed([{"Hits@1": 85.5}, {"Hits@1": 85.7}])
        self.assertAlmostEqual(summary["Hits@1"]["mean"], 85.6, places=4)

        # Verify parser handles Thought + Action cleanly
        parsed = parse_controller_output("Thought: Checking contains.\nAction: TOPO[contains]")
        self.assertEqual(parsed.action_type, "TOPO")
        self.assertEqual(parsed.arg, "contains")

        # Verify IKG-CWQ and IKG-WebQSP loaders against GoG JSON schemas
        with tempfile.TemporaryDirectory() as tmpdir:
            cwq_path = Path(tmpdir) / "cwq_0.4.json"
            cwq_path.write_text(
                json.dumps(
                    [
                        {
                            "ID": "WebQTest-1",
                            "question": "Test CWQ question?",
                            "topic_entity": {"m.01": "Entity One"},
                            "answer": ["Ans A"],
                            "mid_crucial_triples": [["m.01", "rel.a", "m.02"]],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cwq_rows = load_ikg_cwq(cwq_path)
            self.assertEqual(len(cwq_rows), 1)
            self.assertEqual(cwq_rows[0]["deleted_triples"], [("m.01", "rel.a", "m.02")])

            web_path = Path(tmpdir) / "web_0.4.json"
            web_path.write_text(
                json.dumps(
                    [
                        {
                            "QuestionId": "WebQTest-2",
                            "RawQuestion": "Test WebQSP question?",
                            "Parses": [
                                {
                                    "TopicEntityMid": "m.078w2",
                                    "Answers": [
                                        {"AnswerArgument": "m.015_hb", "EntityName": "Giambattista Vico"}
                                    ],
                                }
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            web_rows = load_ikg_webqsp(web_path)
            self.assertEqual(web_rows[0]["topic_entities"], ["m.078w2"])
            self.assertEqual(web_rows[0]["answers"], ["Giambattista Vico"])


if __name__ == "__main__":
    unittest.main()
