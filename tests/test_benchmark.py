"""
tests/test_benchmark.py
Testes unitários para o módulo de Benchmark de Modelos e Estudos de Ablação (Camada 4).
Valida:
1. Comparação entre Modelos Open-Weights (Qwen, Mistral, BioMistral, LLaMA)
2. Ablação de Representação de Entrada (Segmented Payload vs Full Text)
3. Análise de Sensibilidade sob Degradação Sintética Controlada
4. Geração de Tabelas LaTeX para Artigo SBC
"""

import unittest
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.benchmark import AblationBenchmarkSuite
from pipeline.synthetic_fixtures import SYNTHETIC_DISCHARGE_NOTES, SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES
from pipeline.config import OPEN_MODELS_REGISTRY


class TestAblationBenchmarkSuite(unittest.TestCase):

    def setUp(self):
        self.suite = AblationBenchmarkSuite()
        self.sample_notes = SYNTHETIC_DISCHARGE_NOTES

    def test_run_model_comparison(self):
        """Testa benchmark comparativo entre modelos open-weights."""
        results = self.suite.run_model_comparison(
            notes=self.sample_notes,
            model_keys=["qwen25_7b", "biomistral_7b", "llama3_8b"],
            backend="mock"
        )
        self.assertEqual(len(results), 3)
        for m_key, res in results.items():
            self.assertIn("mean_latency_s", res)
            self.assertIn("json_adherence_pct", res)
            self.assertIn("native_valid_json_rate", res)
            self.assertIn("repaired_json_rate", res)
            self.assertIn("unrecoverable_json_rate", res)
            self.assertIn("mean_cq_ds", res)
            self.assertIn("mean_grounding_rate_pct", res)
            self.assertIn("literal_grounding_rate_pct", res)
            self.assertIn("standardized_context_tokens", res)
            self.assertEqual(res["standardized_context_tokens"], 1500)
            self.assertIn("prompt_version", res)
            self.assertIn("model_revision", res)
            self.assertGreaterEqual(res["json_adherence_pct"], 90.0)

    def test_run_input_representation_ablation(self):
        """Testa ablação de representação de entrada para modelos com restrição de contexto (BioMistral)."""
        res = self.suite.run_input_representation_ablation(
            notes=self.sample_notes,
            model_key="biomistral_7b",
            backend="mock"
        )
        self.assertEqual(res["sample_size"], len(self.sample_notes))
        self.assertIn("mean_token_reduction_pct", res)
        self.assertIn("mae_score_difference", res)
        self.assertTrue(res["context_overflow_prevented"])

    def test_run_sensitivity_analysis(self):
        """Testa se perturbações sintéticas provocam queda detectável no score CQ-DS."""
        res = self.suite.run_sensitivity_analysis(
            notes=self.sample_notes,
            backend="mock",
            model_key="llama3_8b"
        )
        self.assertEqual(len(res), 3)
        for mode, data in res.items():
            self.assertIn("mean_score_drop_delta", data)
            self.assertIn("sensitivity_detected", data)
            # Confirma que a queda é maior que zero
            self.assertGreater(data["mean_score_drop_delta"], 0.0)

    def test_generate_latex_benchmark_tables(self):
        """Testa geração de tabelas LaTeX de benchmark e sensibilidade."""
        comp_res = self.suite.run_model_comparison(
            notes=self.sample_notes,
            model_keys=["mistral_7b", "biomistral_7b"],
            backend="mock"
        )
        table_comp = self.suite.generate_latex_model_comparison_table(comp_res)
        self.assertIn("\\begin{table}", table_comp)
        self.assertIn("tab:benchmark_modelos", table_comp)

        sens_res = self.suite.run_sensitivity_analysis(
            notes=self.sample_notes,
            backend="mock"
        )
        table_sens = self.suite.generate_latex_sensitivity_table(sens_res)
        self.assertIn("\\begin{table}", table_sens)
        self.assertIn("tab:sensibilidade_degradacao", table_sens)

    def test_five_models_adaptive_context_and_triple_ablation(self):
        """Testa os 5 modelos (incluindo openbiollm_8b), modo adaptativo (Dual-Pass 2k + Full 8k) e ablação tripla."""
        self.assertIn("openbiollm_8b", OPEN_MODELS_REGISTRY)
        self.assertEqual(len(OPEN_MODELS_REGISTRY), 5)

        results = self.suite.run_model_comparison(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
            backend="mock",
            adaptive_context_by_model=True,
        )
        self.assertEqual(len(results), 5)
        self.assertEqual(results["biomistral_7b"]["input_representation"], "dual_pass_split")
        self.assertEqual(results["openbiollm_8b"]["input_representation"], "full_8k")
        self.assertEqual(results["qwen25_7b"]["input_representation"], "full_8k")

        ablation = self.suite.run_input_representation_ablation(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
            model_key="biomistral_7b",
            backend="mock",
        )
        self.assertIn("mean_score_dual_pass", ablation)
        self.assertIn("coverage_pct_dual_pass", ablation)
        self.assertIn("coverage_pct_full_8k", ablation)

    def test_architecture_ablation_4way_and_cross_8k_input_ablation(self):
        """Testa ablação arquitetural em 4 configurações e cruzamento de >= 2 modelos 8k em 3 formatos."""
        arch = self.suite.run_architecture_ablation_4way(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
            model_keys=["qwen25_7b", "llama3_8b"],
            backend="mock",
        )
        cfgs = arch["configurations"]
        self.assertEqual(set(cfgs.keys()), {"layer12_only", "llm_zero_shot_pdqi9", "llm_checklist_no_factsheet", "hybrid_full"})
        self.assertFalse(cfgs["llm_zero_shot_pdqi9"]["uses_checklist"])
        self.assertFalse(cfgs["llm_zero_shot_pdqi9"]["fact_sheet_injected"])
        self.assertTrue(cfgs["llm_checklist_no_factsheet"]["uses_checklist"])
        self.assertFalse(cfgs["llm_checklist_no_factsheet"]["fact_sheet_injected"])
        self.assertTrue(cfgs["hybrid_full"]["fact_sheet_injected"])

        cross = self.suite.run_cross_model_input_ablation(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
            wide_8k_model_keys=["qwen25_7b", "llama3_8b"],
            backend="mock",
        )
        self.assertEqual(len(cross["wide_8k_ablation_by_model"]), 2)
        self.assertEqual(cross["family_diversity_limitation"]["num_base_families"], 3)
        self.assertIn("biomistral_2k_reference", cross)

    def test_dose_response_component_breakdown_neutral_length_and_retest(self):
        """Testa dose-resposta (5/15/30%), reporte separado L1-2/LLM/Híbrido, Holm-Bonferroni, ROUGE-L ref, padding neutro e reteste T=0."""
        dr = self.suite.run_paired_dose_response_degradation(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
            backend="mock",
            model_key="qwen25_7b",
            rates=(0.05, 0.15, 0.30),
            modes=["strip_posology", "paraphrased_contradiction", "dose_contradiction", "ambiguous_nonstandard_abbr"],
        )
        self.assertEqual(dr["multiple_testing_correction"], "Holm-Bonferroni")
        self.assertEqual(dr["rouge_l_reference_definition"], "candidate=degraded_note vs. reference=original_intact_note")
        entry = dr["by_mode_and_rate"]["paraphrased_contradiction"]["15%"]
        self.assertEqual(entry["test_role"], "primary_semantic_inference")
        self.assertLessEqual(entry["layer12_only"]["mean_score_drop_delta"], 0.0)
        self.assertFalse(entry["layer12_only"]["sensitivity_detected"])
        self.assertGreater(entry["hybrid_pipeline"]["mean_score_drop_delta"], 5.0)
        self.assertIn("wilcoxon_p_holm", entry["hybrid_pipeline"])

        lp = self.suite.run_controlled_length_perturbation_test(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
            model_key="qwen25_7b",
            backend="mock",
        )
        self.assertGreaterEqual(lp["mean_added_neutral_words"], 250.0)
        self.assertTrue(lp["hybrid_pipeline_stability"]["length_stable"])

        rt = self.suite.run_test_retest_determinism(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES + self.sample_notes,
            model_key="qwen25_7b",
            backend="mock",
            n_notes=4,
        )
        self.assertEqual(rt["exact_cq_ds_match_pct"], 100.0)
        self.assertEqual(rt["mae_between_runs"], 0.0)

    def test_degradation_checkpoints_and_grounding_aggregation_fix(self):
        """Testa checkpointing DUA-seguro em degradation_100/neutral_length e agregação corrigida de grounding."""
        import json
        import uuid
        from run_gpu_experiments import _aggregate_grounding_metrics

        # 1. 8 notas com 100% grounding + 12 notas aprovadas sem achados (total_findings=0) -> macro & micro devem ser 100.0%
        valid_recs = [
            {
                "grounding_audit": {
                    "total_findings": 2,
                    "grounded_findings_count": 2,
                    "polarity_mismatch_count": 0,
                    "literal_grounding_rate_pct": 100.0,
                    "threshold_sensitivity": {
                        "0.80": {"grounded_count": 2},
                        "0.85": {"grounded_count": 2},
                        "0.90": {"grounded_count": 2},
                    },
                }
            }
            for _ in range(8)
        ] + [
            {
                "grounding_audit": {
                    "total_findings": 0,
                    "grounded_findings_count": 0,
                    "polarity_mismatch_count": 0,
                    "literal_grounding_rate_pct": 0.0,
                    "threshold_sensitivity": {},
                }
            }
            for _ in range(12)
        ]
        agg = _aggregate_grounding_metrics(valid_recs)
        self.assertEqual(agg["notes_with_findings_n"], 8)
        self.assertEqual(agg["total_findings_reported"], 16)
        self.assertEqual(agg["literal_grounding_rate_pct"], 100.0)
        self.assertEqual(agg["literal_grounding_micro_rate_pct"], 100.0)
        self.assertEqual(agg["grounding_threshold_sensitivity_pct"]["0.85"], 100.0)

        # Sem notas válidas (ex.: 0/8) ou apenas notas sem achados -> Grounding deve ser None (N/A), jamais 100.0
        agg_empty = _aggregate_grounding_metrics([])
        self.assertEqual(agg_empty["notes_with_findings_n"], 0)
        self.assertEqual(agg_empty["total_findings_reported"], 0)
        self.assertIsNone(agg_empty["literal_grounding_rate_pct"])
        self.assertIsNone(agg_empty["literal_grounding_micro_rate_pct"])
        self.assertIsNone(agg_empty["grounding_threshold_sensitivity_pct"]["0.85"])

        zero_findings_only = [
            r for r in valid_recs if r["grounding_audit"]["total_findings"] == 0
        ]
        agg_zero_findings = _aggregate_grounding_metrics(zero_findings_only)
        self.assertEqual(agg_zero_findings["notes_with_findings_n"], 0)
        self.assertIsNone(agg_zero_findings["literal_grounding_rate_pct"])
        self.assertIsNone(agg_zero_findings["literal_grounding_micro_rate_pct"])
        self.assertIsNone(agg_zero_findings["grounding_threshold_sensitivity_pct"]["0.85"])

        # 2. Checkpoints DUA-seguros e retomada em degradation_100 + neutral_length
        uid = uuid.uuid4().hex[:8]
        deg_ckpt = self.suite.output_dir / f"ckpt_deg_{uid}.jsonl"
        pad_ckpt = self.suite.output_dir / f"ckpt_pad_{uid}.jsonl"
        notes_sub = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[:2]

        dr1 = self.suite.run_paired_dose_response_degradation(
            notes=notes_sub,
            backend="mock",
            model_key="qwen25_7b",
            rates=(0.05,),
            modes=["paraphrased_contradiction"],
            checkpoint_file=deg_ckpt,
            resume=False,
        )
        self.assertTrue(deg_ckpt.exists())
        raw_deg_ckpt = deg_ckpt.read_text(encoding="utf-8")
        # 2 originais + 2 degradados = 4 linhas, sem texto clínico
        self.assertEqual(len([l for l in raw_deg_ckpt.splitlines() if l.strip()]), 4)
        self.assertNotIn("CHIEF COMPLAINT", raw_deg_ckpt)

        dr2 = self.suite.run_paired_dose_response_degradation(
            notes=notes_sub,
            backend="mock",
            model_key="qwen25_7b",
            rates=(0.05,),
            modes=["paraphrased_contradiction"],
            checkpoint_file=deg_ckpt,
            resume=True,
        )
        self.assertEqual(len([l for l in deg_ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]), 4)
        self.assertEqual(
            dr1["by_mode_and_rate"]["paraphrased_contradiction"]["5%"]["hybrid_pipeline"]["mean_score_drop_delta"],
            dr2["by_mode_and_rate"]["paraphrased_contradiction"]["5%"]["hybrid_pipeline"]["mean_score_drop_delta"],
        )

        lp1 = self.suite.run_controlled_length_perturbation_test(
            notes=notes_sub,
            model_key="qwen25_7b",
            backend="mock",
            checkpoint_file=pad_ckpt,
            resume=False,
        )
        self.assertTrue(pad_ckpt.exists())
        self.assertEqual(len([l for l in pad_ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]), 2)
        lp2 = self.suite.run_controlled_length_perturbation_test(
            notes=notes_sub,
            model_key="qwen25_7b",
            backend="mock",
            checkpoint_file=pad_ckpt,
            resume=True,
        )
        self.assertEqual(
            lp1["hybrid_pipeline_stability"]["mean_abs_drift"],
            lp2["hybrid_pipeline_stability"]["mean_abs_drift"],
        )

        for p in (deg_ckpt, pad_ckpt):
            if p.exists():
                p.unlink()

    def test_cross_model_input_ablation_checkpoint_resume(self):
        """Testa criação e retomada incremental sem duplicação em run_cross_model_input_ablation(save_checkpoints=True)."""
        import shutil
        import uuid

        tmp_ckpt_dir = self.suite.output_dir / f"test_cross_ckpt_{uuid.uuid4().hex[:8]}"
        tmp_suite = AblationBenchmarkSuite(output_dir=tmp_ckpt_dir)
        notes_sub = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[:2]
        try:
            res1 = tmp_suite.run_cross_model_input_ablation(
                notes=notes_sub,
                wide_8k_model_keys=["qwen25_7b", "llama3_8b"],
                include_biomistral_2k=True,
                backend="mock",
                save_checkpoints=True,
            )
            ckpt_files = sorted(tmp_ckpt_dir.glob("checkpoint_*_input_ablation_*.jsonl"))
            # 3 modelos (qwen25_7b, llama3_8b, biomistral_7b) x 3 formatos = 9 arquivos
            self.assertEqual(len(ckpt_files), 9)
            line_counts_run1 = {
                p.name: len([l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
                for p in ckpt_files
            }
            for cnt in line_counts_run1.values():
                self.assertEqual(cnt, len(notes_sub))

            # Segunda execução deve retomar do cache sem duplicar linhas
            res2 = tmp_suite.run_cross_model_input_ablation(
                notes=notes_sub,
                wide_8k_model_keys=["qwen25_7b", "llama3_8b"],
                include_biomistral_2k=True,
                backend="mock",
                save_checkpoints=True,
            )
            line_counts_run2 = {
                p.name: len([l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
                for p in ckpt_files
            }
            self.assertEqual(line_counts_run1, line_counts_run2)
            self.assertEqual(
                res1["wide_8k_ablation_by_model"]["qwen25_7b"]["mean_score_full_text"],
                res2["wide_8k_ablation_by_model"]["qwen25_7b"]["mean_score_full_text"],
            )
        finally:
            if tmp_ckpt_dir.exists():
                shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

    def test_full_500_incremental_merge_preserves_audit_manifest_and_intersection(self):
        """Testa que consolidação incremental de full_500 preserva manifesto 100 e interseção comum mesmo com BioMistral 0/N."""
        import json
        import shutil
        import uuid
        from run_gpu_experiments import evaluate_batch_resumable, _consolidate_full_500_from_checkpoints

        tmp_ckpt_dir = self.suite.output_dir / f"test_full500_merge_{uuid.uuid4().hex[:8]}"
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
        notes_sub = [
            {
                "note_id": f"SYN-F500-{i+1}",
                "subject_id": f"SUBJ-{i+1}",
                "preliminary_stratum": "E1_Low",
                "ipw_weight": 1.0,
                "text": n["text"],
            }
            for i, n in enumerate(SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES)
        ]
        try:
            evaluate_batch_resumable(
                notes_sub,
                model_key="qwen25_7b",
                backend="mock",
                checkpoint_dir=tmp_ckpt_dir,
                checkpoint_tag="full_500",
                resume=False,
            )
            # Simula checkpoint do biomistral_7b rodando por último com 100% falha JSON / 0 achados
            bio_ckpt = tmp_ckpt_dir / "checkpoint_biomistral_7b_full_500.jsonl"
            with open(bio_ckpt, "w", encoding="utf-8") as fh:
                for n in notes_sub:
                    fh.write(json.dumps({
                        "note_id": n["note_id"],
                        "evaluation": {
                            "findings": [],
                            "clinical_verdict": "INFERENCE_ERROR",
                            "telemetry": {
                                "json_parse_status": "unrecoverable",
                                "json_adherence_valid": False,
                                "inference_error": True,
                            },
                        },
                    }) + "\n")

            manifest, cross_int = _consolidate_full_500_from_checkpoints(
                notes_sub, tmp_ckpt_dir, ["qwen25_7b", "biomistral_7b"]
            )
            self.assertTrue(manifest["dua_safe_metadata_only"])
            self.assertGreater(manifest["sampled_count"], 0)
            self.assertEqual(cross_int["strict_all_models_common_valid_n"], 0)
            self.assertEqual(cross_int["common_valid_note_ids_n"], len(notes_sub))
            self.assertEqual(cross_int["models_with_valid_cases"], ["qwen25_7b"])
            self.assertIn("qwen25_7b", cross_int["mean_cq_ds_on_common_valid_by_model"])
        finally:
            if tmp_ckpt_dir.exists():
                shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

    def test_ablation_grounding_excludes_zero_finding_notes_and_reuses_hybrid_full(self):
        """Testa exclusão de notas com 0 achados no grounding da ablação e reuso de ablation4_hybrid_full."""
        import shutil
        import uuid

        gr_stats = self.suite._aggregate_grounding_stats([
            {
                "clinical_verdict": "APPROVE_WITH_REMARKS",
                "telemetry": {"json_adherence_valid": True, "inference_error": False},
                "evidence_grounding_audit": {
                    "total_findings": 2, "grounded_findings_count": 2,
                    "polarity_mismatch_count": 0, "literal_grounding_rate_pct": 100.0,
                },
            },
            {
                "clinical_verdict": "APPROVE_SAFE",
                "telemetry": {"json_adherence_valid": True, "inference_error": False},
                "evidence_grounding_audit": {
                    "total_findings": 0, "grounded_findings_count": 0,
                    "polarity_mismatch_count": 0, "literal_grounding_rate_pct": 0.0,
                },
            },
            {
                "clinical_verdict": "INFERENCE_ERROR",
                "telemetry": {"json_adherence_valid": False, "inference_error": True},
                "evidence_grounding_audit": {
                    "total_findings": 0, "grounded_findings_count": 0,
                    "polarity_mismatch_count": 0, "literal_grounding_rate_pct": 0.0,
                },
            },
        ])
        self.assertEqual(gr_stats["complete_case_n"], 2)
        self.assertEqual(gr_stats["notes_with_findings_n"], 1)
        self.assertEqual(gr_stats["literal_grounding_rate_pct"], 100.0)
        self.assertEqual(gr_stats["literal_grounding_micro_rate_pct"], 100.0)

        tmp_ckpt_dir = self.suite.output_dir / f"test_ab_reuse_{uuid.uuid4().hex[:8]}"
        tmp_suite = AblationBenchmarkSuite(output_dir=tmp_ckpt_dir)
        notes_sub = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[:2]
        try:
            tmp_suite.run_architecture_ablation_4way(
                notes=notes_sub,
                model_keys=["qwen25_7b"],
                backend="mock",
                save_checkpoints=True,
            )
            ab_res = tmp_suite.run_input_representation_ablation(
                notes=notes_sub,
                model_key="qwen25_7b",
                backend="mock",
                save_checkpoints=True,
            )
            self.assertEqual(ab_res["reused_from_hybrid_full_count"], len(notes_sub))
            full_ckpt = tmp_ckpt_dir / "checkpoint_qwen25_7b_input_ablation_full_8k.jsonl"
            self.assertTrue(full_ckpt.exists())
            self.assertEqual(len([l for l in full_ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]), len(notes_sub))
        finally:
            if tmp_ckpt_dir.exists():
                shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)

    def test_dose_response_friedman_and_retest_findings_signature(self):
        """Testa Friedman/Spearman intra-nota em dose-resposta e assinatura de achados em retest_20 multi-modelo."""
        import shutil
        import uuid
        from run_gpu_experiments import run_phase_retest_20

        dr = self.suite.run_paired_dose_response_degradation(
            notes=SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
            backend="mock",
            model_key="qwen25_7b",
            rates=(0.05, 0.15, 0.30),
            modes=["paraphrased_contradiction"],
        )
        summ = dr["dose_response_summary"]["paraphrased_contradiction"]
        self.assertIn("dose_response_friedman_stat", summ)
        self.assertIn("dose_response_friedman_p", summ)
        self.assertIn("dose_response_within_note_spearman_mean", summ)
        self.assertIn("dose_response_within_note_spearman_wilcoxon_p", summ)
        self.assertIn("wilcoxon_p_step_low_mid", summ)
        self.assertIn("wilcoxon_p_step_mid_high", summ)
        self.assertGreaterEqual(summ["dose_response_friedman_p"], 0.0)
        self.assertLessEqual(summ["dose_response_friedman_p"], 1.0)

        tmp_ckpt_dir = self.suite.output_dir / f"test_rt_{uuid.uuid4().hex[:8]}"
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
        try:
            rt_res = run_phase_retest_20(
                cohorts={"retest_20": list(SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES)},
                models=["qwen25_7b", "llama3_8b"],
                backend="mock",
                checkpoint_dir=tmp_ckpt_dir,
                resume=False,
            )
            self.assertEqual(rt_res["models_retested"], ["qwen25_7b", "llama3_8b"])
            for mk in ("qwen25_7b", "llama3_8b"):
                m_rt = rt_res["by_model"][mk]
                self.assertEqual(m_rt["exact_cq_ds_match_pct"], 100.0)
                self.assertEqual(m_rt["exact_findings_signature_match_pct"], 100.0)
                self.assertEqual(m_rt["exact_findings_count_match_pct"], 100.0)
        finally:
            if tmp_ckpt_dir.exists():
                shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
