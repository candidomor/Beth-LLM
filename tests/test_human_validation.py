"""
tests/test_human_validation.py
Testes unitários rigorosos para o Módulo de Validação Humana e Ablação (src/validation/human_validation.py)
e para as atualizações da Camada 4 (scoring.py e export_sbc.py).
Valida:
1. Simulação realista de médicos avaliadores (--simulate-raters)
2. Concordância inter-médicos (Kappa Ponderado, ICC, Krippendorff's Alpha, Spearman, MAE)
3. Avaliação de Modelos vs. Consenso Médico
4. Teste de Viés de Extensão (MedJUDGE Length Bias)
5. Teste Pareado de Sensibilidade (Wilcoxon Signed-Rank e t-test com Cohen's d)
6. Formalização Matemática do CQ-DS e Análise de Sensibilidade dos Pesos
7. Exportação de Tabelas LaTeX no Padrão SBC com booktabs
"""

import unittest
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.validation.human_validation import (
    HumanValidationPipeline,
    fallback_krippendorff_alpha_ordinal
)
from pipeline.scoring import QualityScoringEngine, compute_bootstrap_ci
from pipeline.export_sbc import SBCArticleExporter
from pipeline.synthetic_fixtures import SYNTHETIC_DISCHARGE_NOTES


class TestHumanValidationAndScoringRefactor(unittest.TestCase):

    def setUp(self):
        self.output_dir = Path("pipeline_output") / "test_human_validation"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = HumanValidationPipeline(output_dir=self.output_dir)
        self.scoring = QualityScoringEngine()
        self.sample_notes = SYNTHETIC_DISCHARGE_NOTES

    def test_simulate_realistic_raters_and_agreement(self):
        """Testa geração de notas simuladas e concordância realista entre dois médicos."""
        df1, df2, merged = self.pipeline.simulate_realistic_raters(
            self.sample_notes,
            output_dir=self.output_dir,
            seed=42
        )
        self.assertEqual(len(merged), len(self.sample_notes))
        self.assertIn("D1_cobertura_estrutural_1a5_r1", merged.columns)
        self.assertIn("D1_cobertura_estrutural_1a5_r2", merged.columns)

        # Avalia concordância
        res = self.pipeline.compute_inter_physician_agreement(merged)
        self.assertIn("overall", res)
        ov = res["overall"]
        self.assertIn("quadratic_kappa", ov)
        self.assertIn("icc_21", ov)
        self.assertIn("krippendorff_alpha", ov)
        self.assertIn("spearman_rho", ov)
        self.assertIn("mae", ov)
        self.assertGreaterEqual(ov["adjacent_agreement_pct"], 80.0)

    def test_fallback_krippendorff_alpha(self):
        """Testa implementação nativa de fallback do Alpha de Krippendorff para dados ordinais."""
        # 1. Concordância Perfeita
        m_perf = np.array([
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5]
        ])
        alpha_perf = fallback_krippendorff_alpha_ordinal(m_perf)
        self.assertEqual(alpha_perf, 1.0)

        # 2. Desacordo Parcial
        m_partial = np.array([
            [1, 2, 3, 4, 5],
            [1, 3, 3, 4, 4]
        ])
        alpha_part = fallback_krippendorff_alpha_ordinal(m_partial)
        self.assertGreater(alpha_part, 0.5)

    def test_models_vs_physician_consensus(self):
        """Testa avaliação comparativa dos modelos contra a média do consenso médico."""
        df1, df2, merged = self.pipeline.simulate_realistic_raters(self.sample_notes, seed=42)

        # Cria predições mock dos modelos
        models_data = {
            "llama3_8b": [
                {
                    "note_id": n.get("note_id") or n.get("synthetic_id") or f"NOTE-{i}",
                    "judge": {
                        "scores": {
                            "completeness": 5, "internal_consistency": 5, "medication_and_safety": 4,
                            "functional_and_followup_clarity": 5, "organization_and_clarity": 4
                        }
                    },
                    "scoring": {"cq_ds_index": 90.0}
                }
                for i, n in enumerate(self.sample_notes)
            ]
        }

        res = self.pipeline.compute_models_vs_physician_consensus(merged, models_data)
        self.assertIn("llama3_8b", res)
        l_res = res["llama3_8b"]
        self.assertIn("overall", l_res)
        self.assertIn("spearman_rho", l_res["overall"])
        self.assertIn("mae", l_res["overall"])

    def test_length_bias_test(self):
        """Testa teste de viés de extensão preconizado pelo MedJUDGE."""
        # Não enviesado
        lengths = [300, 1500, 700, 2500, 900, 1800, 500, 1200]
        scores_unbiased = [85.0, 84.0, 86.0, 85.0, 84.0, 86.0, 85.0, 85.0]
        res_u = self.pipeline.run_length_bias_test(lengths, scores_unbiased, "Mistral-7B")
        self.assertFalse(res_u["is_biased"])
        self.assertEqual(res_u["bias_risk"], "BAIXO_VIES")

        # Enviesado
        lengths_sorted = [200, 400, 600, 800, 1000, 1200, 1400, 1600]
        scores_biased = [40.0, 50.0, 60.0, 70.0, 80.0, 85.0, 90.0, 95.0]
        res_b = self.pipeline.run_length_bias_test(lengths_sorted, scores_biased, "Biased-Model")
        self.assertTrue(res_b["is_biased"])
        self.assertEqual(res_b["bias_risk"], "VIES_ALTO_VERBOSIDADE")

    def test_paired_degradation_sensitivity_test(self):
        """Testa teste estatístico pareado de sensibilidade (Wilcoxon e t-test com Cohen's d)."""
        orig = [90.0, 85.0, 92.0, 88.0, 95.0, 82.0]
        deg = [65.0, 60.0, 70.0, 55.0, 75.0, 50.0]
        res = self.pipeline.run_paired_degradation_sensitivity_test(orig, deg, "Supressão Posológica")
        self.assertTrue(res["sensitivity_detected"])
        self.assertTrue(res["is_statistically_significant"])
        self.assertGreater(res["mean_score_drop_delta"], 20.0)
        self.assertGreater(res["cohens_d"], 1.5)
        self.assertLess(res["wilcoxon_p_value"], 0.05)

    def test_bootstrap_ci_and_weight_sensitivity(self):
        """Testa cálculo de IC 95% via bootstrap e estabilidade de ranking dos pesos."""
        data = [80.0, 82.0, 85.0, 88.0, 90.0, 78.0, 84.0]
        ci_low, ci_high = compute_bootstrap_ci(data, n_bootstraps=500, ci=0.95)
        self.assertLessEqual(ci_low, np.mean(data))
        self.assertGreaterEqual(ci_high, np.mean(data))

        # Teste de sensibilidade de pesos
        mock_sample_results = [
            {
                "scoring": {
                    "cq_ds_index": 85.0,
                    "level": "Nível I",
                    "tier": "I",
                    "dimension_scores": {
                        "d1_completeness": 90.0,
                        "d2_consistency_causality": 85.0,
                        "d3_medication_safety": 80.0,
                        "d4_instructions_actionability": 85.0,
                        "d5_linguistic_abbreviations": 90.0
                    }
                }
            },
            {
                "scoring": {
                    "cq_ds_index": 72.0,
                    "level": "Nível II",
                    "tier": "II",
                    "dimension_scores": {
                        "d1_completeness": 70.0,
                        "d2_consistency_causality": 75.0,
                        "d3_medication_safety": 70.0,
                        "d4_instructions_actionability": 70.0,
                        "d5_linguistic_abbreviations": 80.0
                    }
                }
            },
            {
                "scoring": {
                    "cq_ds_index": 60.0,
                    "level": "Nível III",
                    "tier": "III",
                    "dimension_scores": {
                        "d1_completeness": 60.0,
                        "d2_consistency_causality": 65.0,
                        "d3_medication_safety": 55.0,
                        "d4_instructions_actionability": 60.0,
                        "d5_linguistic_abbreviations": 70.0
                    }
                }
            }
        ]

        w_res = self.scoring.run_weight_sensitivity_analysis(mock_sample_results)
        self.assertIn("ranking_is_stable", w_res)
        self.assertIn("spearman_rank_correlation_matrix", w_res)
        self.assertGreaterEqual(w_res["min_pairwise_spearman_rho"], 0.85)

    def test_non_compensatory_safety_latch(self):
        """Testa se a trava não-compensatória de segurança rebaixa Nível I/II para Nível III sob falha crítica."""
        # Caso 1: Laudo com notas excelentes no restante, mas falha crítica de segurança medicamentosa
        heuristic_res = {
            "structural_completeness": {"completeness_score_pct": 100.0},
            "medication_reconciliation": {"posology_score": 20.0},  # muito baixo
            "safety_indicators": {"has_red_flags": True, "has_functional_guidance": True},
            "abbreviations_audit": {"dimension_score": 95.0}
        }
        judge_res = {
            "scores": {
                "completeness": 5, "internal_consistency": 5, "clinical_coherence": 5,
                "medication_and_safety": 1,  # nota 1
                "functional_and_followup_clarity": 5, "organization_and_clarity": 5
            },
            "inconsistencies": [
                {"severity": "CRITICAL", "description": "Contradição fatal em dose de anticoagulante"}
            ]
        }

        res = self.scoring.calculate_integrated_score(heuristic_res, judge_res)
        self.assertTrue(res["critical_safety_flag"])
        self.assertEqual(res["safety_alert_status"], "CRITICAL_SAFETY_FLAG")
        self.assertTrue(res["demoted_due_to_safety"])
        self.assertEqual(res["tier"], "III")
        self.assertIn("Nível III", res["level"])
        self.assertIn("disclaimer", res)
        self.assertIn("não substitui julgamento clínico profissional", res["disclaimer"])

        # Caso 2: Laudo íntegro sem falhas críticas
        heuristic_clean = {
            "structural_completeness": {"completeness_score_pct": 95.0},
            "medication_reconciliation": {"posology_score": 90.0},
            "safety_indicators": {"has_red_flags": True, "has_functional_guidance": True},
            "abbreviations_audit": {"dimension_score": 95.0}
        }
        judge_clean = {
            "scores": {
                "completeness": 5, "internal_consistency": 5, "clinical_coherence": 5,
                "medication_and_safety": 5, "functional_and_followup_clarity": 5, "organization_and_clarity": 5
            },
            "inconsistencies": []
        }
        res_clean = self.scoring.calculate_integrated_score(heuristic_clean, judge_clean)
        self.assertFalse(res_clean["critical_safety_flag"])
        self.assertEqual(res_clean["safety_alert_status"], "NO_CRITICAL_FINDINGS")
        self.assertFalse(res_clean["demoted_due_to_safety"])
        self.assertEqual(res_clean["tier"], "I")

    def test_cluster_bootstrap_ci(self):
        """Testa o Cluster Bootstrap por paciente (subject_id) para respeitar dependência intra-sujeito."""
        data = [80.0, 82.0, 85.0, 88.0, 90.0, 78.0, 84.0, 86.0]
        cluster_ids = ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"]
        ci_low, ci_high = compute_bootstrap_ci(data, cluster_ids=cluster_ids, n_bootstraps=300, ci=0.95)
        self.assertLessEqual(ci_low, np.mean(data))
        self.assertGreaterEqual(ci_high, np.mean(data))

    def test_a_priori_weight_sensitivity_and_no_leakage(self):
        """Testa análise de sensibilidade sistemática a priori (+-0,05, uniforme e segurança) sem LOOCV em n=50."""
        mock_sample_results = [
            {
                "scoring": {
                    "cq_ds_index": 70.0 + i * 2,
                    "no_bonus_penalty_cq_ds_index": 69.0 + i * 2,
                    "judge_only_cq_ds_index": 71.0 + i * 2,
                    "level": "Nível II",
                    "tier": "II",
                    "dimension_scores": {
                        "d1_completeness": 70.0 + i,
                        "d2_consistency_causality": 75.0 + i,
                        "d3_medication_safety": 72.0 + i,
                        "d4_instructions_actionability": 68.0 + i,
                        "d5_linguistic_abbreviations": 80.0
                    }
                }
            }
            for i in range(8)
        ]
        w_res = self.scoring.run_weight_sensitivity_analysis(mock_sample_results)
        self.assertEqual(w_res["data_leakage_policy"], "fixed_a_priori_weights_no_loocv_on_validation_set")
        self.assertNotIn("loocv_analysis", w_res)
        self.assertIn("baseline", w_res["weight_schemes_tested"])
        self.assertIn("uniform", w_res["weight_schemes_tested"])
        self.assertIn("safety_coherence", w_res["weight_schemes_tested"])
        self.assertIn("d3_medication_safety_plus_005", w_res["weight_schemes_tested"])
        self.assertIn("d3_medication_safety_minus_005", w_res["weight_schemes_tested"])
        self.assertIn("no_bonus_penalty_cq_ds_index", w_res["variant_ablation_vs_baseline"])
        self.assertIn("judge_only_cq_ds_index", w_res["variant_ablation_vs_baseline"])

    def test_cqds_reallocated_ismp_s4_applicability_and_committee_quorum(self):
        """
        Testa as correções do CQ-DS:
        - Siglas ISMP penalizam D3 e não D5 (D5 = pure J5 organization_and_clarity)
        - S4 normalizado por aplicabilidade clínica não impõe teto artificial de 0,70/0,85
        - Modo judge_only calcula média ponderada pura de J_k
        - Comitê agrega dimensões por MEDIANA e exige quórum >= 2 (ou alerta determinístico)
          para disparar CRITICAL_SAFETY_FLAG
        """
        heuristic_low_risk = {
            "structural_completeness": {"completeness_score_pct": 100.0},
            "medication_reconciliation": {"posology_score": 100.0, "allergy_warnings": []},
            "abbreviations_audit": {"dimension_score": 70.0},  # penalidade ISMP de -30 pontos
            "safety_indicators": {
                "has_red_flags": False,
                "red_flags_applicable": False,
                "has_functional_guidance": False,
                "functional_applicable": False,
            },
            "academic_metrics": {"nli_consistency": {"contradictions": []}},
        }
        judge_clean = {
            "scores": {
                "completeness": 5, "internal_consistency": 5, "clinical_coherence": 5,
                "medication_and_safety": 5, "functional_and_followup_clarity": 5, "organization_and_clarity": 5,
            },
            "findings": [],
        }

        sc = self.scoring.calculate_integrated_score(heuristic_low_risk, judge_clean)
        # M3 = 100 - (100 - 70) = 70 -> S3 = 0.5*70 + 0.5*100 = 85.0
        self.assertEqual(sc["dimension_scores"]["d3_medication_safety"], 85.0)
        # D5 isolado de ISMP = J5 (100.0)
        self.assertEqual(sc["dimension_scores"]["d5_linguistic_abbreviations"], 100.0)
        # S4 sem aplicabilidade e com J4=5 atinge 100.0 (sem teto artificial de 70.0)
        self.assertEqual(sc["dimension_scores"]["d4_instructions_actionability"], 100.0)
        self.assertEqual(sc["judge_only_cq_ds_index"], 100.0)

        sc_judge_only = self.scoring.calculate_integrated_score(heuristic_low_risk, judge_clean, scoring_mode="judge_only")
        self.assertEqual(sc_judge_only["cq_ds_index"], 100.0)

        # Comitê com 1 modelo alucinando CRITICAL isoladamente: NÃO deve disparar trava no comitê
        heuristic_clean_app = dict(heuristic_low_risk)
        heuristic_clean_app["abbreviations_audit"] = {"dimension_score": 100.0}
        hallucinating_crit_judge = {
            "scores": judge_clean["scores"],
            "findings": [{"criterion": "medication_and_safety", "severity": "CRITICAL", "evidence": "quote", "evidence_grounded": True}],
        }
        committee_1_vote = self.scoring.aggregate_committee_scores(
            heuristic_clean_app,
            {
                "m1": hallucinating_crit_judge,
                "m2": judge_clean,
                "m3": judge_clean,
                "m4": judge_clean,
                "m5": judge_clean,
            },
            quorum_min_models=2,
        )
        self.assertEqual(committee_1_vote["critical_votes"], 1)
        self.assertFalse(committee_1_vote["critical_safety_flag"])
        self.assertEqual(committee_1_vote["tier"], "I")

        # Comitê com 2 modelos independentes reportando CRITICAL ancorado: DEVE disparar trava
        committee_2_votes = self.scoring.aggregate_committee_scores(
            heuristic_clean_app,
            {
                "m1": hallucinating_crit_judge,
                "m2": hallucinating_crit_judge,
                "m3": judge_clean,
                "m4": judge_clean,
                "m5": judge_clean,
            },
            quorum_min_models=2,
        )
        self.assertEqual(committee_2_votes["critical_votes"], 2)
        self.assertTrue(committee_2_votes["critical_safety_flag"])
        self.assertTrue(committee_2_votes["demoted_due_to_safety"])
        self.assertEqual(committee_2_votes["tier"], "III")

    def test_length_bias_partial_correlation(self):
        """Testa cálculo da correlação parcial controlando pelo consenso médico no teste de viés de extensão."""
        lengths = [200, 400, 600, 800, 1000, 1200, 1400, 1600]
        model_scores = [70.0, 72.0, 74.0, 76.0, 78.0, 80.0, 82.0, 84.0]
        human_scores = [71.0, 72.5, 73.8, 76.2, 77.9, 80.1, 81.8, 83.9]  # alta correlação com modelo e tamanho

        res = self.pipeline.run_length_bias_test(lengths, model_scores, human_consensus_scores=human_scores)
        self.assertIn("partial_correlation_controlling_for_human", res)
        p_info = res["partial_correlation_controlling_for_human"]
        self.assertIn("partial_r", p_info)
        self.assertIn("p_value", p_info)

    def test_paired_degradation_with_dz_and_modalities(self):
        """Testa relatório de effect size d_z e análise por modalidade no teste pareado de sensibilidade."""
        orig = [90.0, 88.0, 85.0, 92.0, 87.0, 89.0]
        deg = [65.0, 62.0, 60.0, 70.0, 64.0, 63.0]
        mods = ["A_strip_posology", "A_strip_posology", "B_omit_sections", "B_omit_sections", "D_semantic_contradiction", "D_semantic_contradiction"]

        res = self.pipeline.run_paired_degradation_sensitivity_test(orig, deg, modalities=mods)
        self.assertIn("primary_metrics", res)
        self.assertIn("effect_size_dz", res["primary_metrics"])
        self.assertGreater(res["primary_metrics"]["effect_size_dz"], 1.0)
        self.assertIn("by_modality", res)
        self.assertIn("A_strip_posology", res["by_modality"])
        self.assertIn("D_semantic_contradiction", res["by_modality"])

    def test_export_all_sbc_tables(self):
        """Testa geração de todos os arquivos .tex com booktabs."""
        sample_stats = {
            "summary_metrics": {
                "cq_ds_index": {"mean": 82.5, "ci_95_str": "[80.2, 84.8]", "std": 3.5, "median": 82.0, "q1": 80.0, "q3": 85.0, "p90": 87.0},
                "d1_completeness": {"mean": 85.0, "ci_95_str": "[82.0, 88.0]", "std": 4.0, "median": 85.0, "q1": 82.0, "q3": 88.0, "p90": 90.0}
            },
            "tier_distribution": {
                "I": {"count": 10, "percentage": 50.0, "label": "Excelente"},
                "II": {"count": 8, "percentage": 40.0, "label": "Adequado"},
                "III": {"count": 2, "percentage": 10.0, "label": "Marginal"},
                "IV": {"count": 0, "percentage": 0.0, "label": "Inadequado"}
            },
            "total_notes_evaluated": 20
        }

        inter_physician_res = {
            "by_dimension": {
                "overall": {
                    "quadratic_kappa": 0.812, "icc_21": 0.825, "krippendorff_alpha": 0.805,
                    "spearman_rho": 0.795, "mae": 0.28
                }
            }
        }

        ablation_data = {
            "models": [
                {
                    "name": "Qwen-2.5-7B", "json_adherence_pct": 100.0, "length_bias_rho": 0.04,
                    "degradation_drop_delta": 18.5, "wilcoxon_p_value": 0.0001, "latency_ms": 120.0,
                    "throughput_docs_sec": 8.3
                }
            ]
        }

        exported = SBCArticleExporter.export_all_sbc_tables(
            sample_stats=sample_stats,
            inter_physician_res=inter_physician_res,
            models_vs_consensus_res=None,
            ablation_data=ablation_data,
            output_dirs=[self.output_dir]
        )

        p = self.output_dir
        self.assertTrue((p / "tab_estatisticas_descritivas.tex").exists())
        self.assertTrue((p / "tab_distribuicao_niveis.tex").exists())
        self.assertTrue((p / "tab_concordancia_medicos.tex").exists())
        self.assertTrue((p / "tab_ablacao_e_desempenho.tex").exists())
        self.assertTrue((p / "tabelas_artigo_sbc.tex").exists())

    def test_holm_bonferroni_and_corrected_length_bias_tests(self):
        """Testa correção Holm-Bonferroni, correlação parcial de Spearman e estabilidade pareada neutra."""
        from src.validation.human_validation import apply_holm_bonferroni

        adj = apply_holm_bonferroni({"h1": 0.01, "h2": 0.04, "h3": 0.03})
        self.assertEqual(adj["h1"], 0.03)
        self.assertEqual(adj["h3"], 0.06)
        self.assertEqual(adj["h2"], 0.06)

        # Quando extensão e nota médica real sobem juntas, a correlação parcial controlada remove o confundimento
        lengths = [300, 500, 700, 900, 1100, 1300, 1500, 1700, 1900, 2100]
        human = [2.0, 2.3, 2.6, 3.0, 3.3, 3.6, 3.9, 4.2, 4.5, 4.8]
        model = [2.1, 2.2, 2.7, 3.1, 3.2, 3.7, 3.8, 4.3, 4.4, 4.9]
        l_res = self.pipeline.run_length_bias_test(lengths, model, human_consensus_scores=human, model_name="Test")
        p_info = l_res["partial_correlation_controlling_for_human"]
        self.assertIn("partial_spearman_rho", p_info)
        self.assertEqual(l_res["primary_length_bias_criterion"], "partial_spearman_controlling_for_physician_consensus")
        self.assertFalse(l_res["is_biased"])

        # Estabilidade sob padding neutro pareado
        orig_s = [82.0, 84.0, 86.0, 88.0, 90.0, 79.0]
        pad_s = [82.5, 84.0, 85.5, 88.0, 90.5, 79.0]
        stab = self.pipeline.evaluate_controlled_length_perturbation(orig_s, pad_s, equivalence_margin=3.0)
        self.assertTrue(stab["length_stable"])
        self.assertTrue(stab["tost_equivalent"])
        self.assertLess(stab["mean_abs_drift"], 1.0)

    def test_stratified_cluster_bootstrap_bca_5000_and_ipw(self):
        """Valida Stratified Cluster Bootstrap BCa (B=5000) com suporte a pesos IPW vs. não ponderado."""
        rng = np.random.default_rng(123)
        # 40 notas em 34 clusters (subject_id), estratificadas em E1..E4
        strata = np.array(["E1_Low"] * 10 + ["E2_MediumLow"] * 10 + ["E3_MediumHigh"] * 10 + ["E4_High"] * 10)
        clusters = np.array(
            [f"subj_{i // 2}" if i < 12 else f"subj_{i}" for i in range(40)]
        )
        base = np.array([58.0] * 10 + [70.0] * 10 + [82.0] * 10 + [90.0] * 10)
        scores = base + rng.normal(0.0, 3.0, size=40)
        # Pesos IPW simulando estrato E4 super-representado na amostra vs. pool
        ipw = np.array([2.5] * 10 + [1.2] * 10 + [0.8] * 10 + [0.5] * 10)

        lo_unw, hi_unw = compute_bootstrap_ci(
            scores,
            cluster_ids=clusters,
            strata=strata,
            weights=None,
            n_bootstraps=5000,
            ci=0.95,
            random_seed=42,
            method="bca",
        )
        obs_unw = float(np.mean(scores))
        self.assertLess(lo_unw, obs_unw)
        self.assertGreater(hi_unw, obs_unw)

        lo_ipw, hi_ipw = compute_bootstrap_ci(
            scores,
            cluster_ids=clusters,
            strata=strata,
            weights=ipw,
            n_bootstraps=5000,
            ci=0.95,
            random_seed=42,
            method="bca",
        )
        obs_ipw = float(np.average(scores, weights=ipw))
        self.assertLess(lo_ipw, obs_ipw)
        self.assertGreater(hi_ipw, obs_ipw)
        # Como E1 tem maior peso IPW e menor escore, média IPW deve ser inferior à média bruta
        self.assertLess(obs_ipw, obs_unw)
        self.assertLess(hi_ipw, hi_unw)

    def test_sap_four_way_comparisons_adjudication_na_and_json_failure_rule(self):
        """Valida consenso com N/A e adjudicação (|r1-r2|>1), 4 comparações (a)-(d), regra JSON e auditoria Camadas 1-2."""
        note_ids = [f"N{i:02d}" for i in range(1, 7)]
        merged = pd.DataFrame({
            "note_id": note_ids,
            "subject_id": [f"S{i:02d}" for i in range(1, 7)],
            "D1_cobertura_estrutural_1a5_r1": [5, 4, 2, 4, 3, np.nan],
            "D1_cobertura_estrutural_1a5_r2": [5, 4, 5, 3, 3, 4],
            "D2_nexo_causal_consistencia_1a5_r1": [4, 4, 3, 4, 2, 3],
            "D2_nexo_causal_consistencia_1a5_r2": [4, 5, 3, 4, 2, 3],
            "D3_seguranca_medicamentosa_1a5_r1": [5, 4, 3, 3, 2, 4],
            "D3_seguranca_medicamentosa_1a5_r2": [5, 4, 3, 4, 3, 4],
            "D4_transicao_funcional_1a5_r1": [4, 4, 2, 4, 3, 3],
            "D4_transicao_funcional_1a5_r2": [4, 4, 3, 4, 3, 3],
            "D5_clareza_linguistica_1a5_r1": [5, 4, 3, 4, 3, 4],
            "D5_clareza_linguistica_1a5_r2": [5, 5, 3, 4, 3, 4],
        })

        # 1. Pré-adjudicação: N03 tem |2-5|=3 > 1; N06 tem N/A em D1 (sem imputação artificial)
        cons_pre = self.pipeline.build_adjudicated_consensus(merged, adjudication_df=None)
        self.assertEqual(cons_pre["reference_label"], "referência clínica especializada")
        self.assertEqual(cons_pre["notes_requiring_adjudication_count"], 1)
        self.assertGreater(cons_pre["na_rate_pct_by_dimension"]["D1_cobertura_estrutural_1a5"], 0.0)
        self.assertTrue(np.isnan(cons_pre["consensus_df"].loc[5, "D1_cobertura_estrutural_1a5_consensus"]))

        # Com adjudicação formal em N03 -> rótulo "padrão-ouro adjudicado"
        adj_df = pd.DataFrame({
            "note_id": ["N03"],
            "D1_cobertura_estrutural_1a5_adjudicated": [3.0],
        })
        cons_adj = self.pipeline.build_adjudicated_consensus(merged, adjudication_df=adj_df)
        self.assertEqual(cons_adj["reference_label"], "padrão-ouro adjudicado")
        self.assertEqual(cons_adj["consensus_df"].loc[2, "D1_cobertura_estrutural_1a5_consensus"], 3.0)

        def _make_record(nid, d_tuple, cq_ds, fail=False):
            if fail:
                return {
                    "note_id": nid,
                    "judge": {
                        "clinical_verdict": "INFERENCE_ERROR",
                        "scores": {},
                        "telemetry": {"inference_error": True, "json_parse_status": "unrecoverable"},
                    },
                    "scoring": {"cq_ds_index": 0.0},
                }
            return {
                "note_id": nid,
                "judge": {
                    "clinical_verdict": "ADEQUADO",
                    "scores": {
                        "completeness": d_tuple[0],
                        "internal_consistency": d_tuple[1],
                        "medication_and_safety": d_tuple[2],
                        "functional_and_followup_clarity": d_tuple[3],
                        "organization_and_clarity": d_tuple[4],
                    },
                    "telemetry": {"inference_error": False, "json_parse_status": "native_valid"},
                },
                "scoring": {"cq_ds_index": cq_ds},
            }

        qwen_records = [
            _make_record("N01", (5, 4, 5, 4, 5), 92.0),
            _make_record("N02", (4, 5, 4, 4, 4), 81.0),
            _make_record("N03", (3, 3, 3, 3, 3), 55.0),
            _make_record("N04", (4, 4, 4, 4, 4), 76.0),
            _make_record("N05", (3, 2, 3, 3, 3), 46.0),
            _make_record("N06", (4, 3, 4, 3, 4), 68.0),
        ]
        # Modelo com 1/6 = 16.67% de falha JSON 'unrecoverable' (> 5% -> excluído do comitê)
        broken_records = qwen_records[:-1] + [_make_record("N06", (1, 1, 1, 1, 1), 0.0, fail=True)]
        l12_records = [
            _make_record("N01", (4, 4, 4, 4, 4), 85.0),
            _make_record("N02", (4, 4, 4, 3, 4), 78.0),
            _make_record("N03", (2, 3, 3, 2, 3), 50.0),
            _make_record("N04", (3, 4, 3, 4, 4), 72.0),
            _make_record("N05", (2, 2, 2, 3, 3), 42.0),
            _make_record("N06", (3, 3, 4, 3, 3), 65.0),
        ]

        comp = self.pipeline.compute_four_way_clinical_comparisons(
            merged_physicians_df=merged,
            models_data={"qwen25_7b": qwen_records, "broken_model": broken_records},
            layer12_data=l12_records,
            adjudication_df=adj_df,
            failure_rate_committee_cutoff_pct=5.0,
        )
        self.assertEqual(comp["primary_agreement_metric"], "quadratic_kappa")
        self.assertIn("overall", comp["comparison_a_physician1_vs_physician2"])
        self.assertIn("vs_physician_1", comp["comparison_b_models_vs_individual_physicians"]["qwen25_7b"])
        self.assertIn("vs_physician_2", comp["comparison_b_models_vs_individual_physicians"]["qwen25_7b"])

        c_qwen = comp["comparison_c_models_vs_consensus"]["qwen25_7b"]
        self.assertTrue(c_qwen["eligible_for_committee"])
        self.assertEqual(c_qwen["valid_complete_cases"], 6)
        self.assertIn("level_distribution_pct", c_qwen["score_polarization"])
        self.assertIn("ceiling_pct_ge_4_5", c_qwen["score_polarization"])
        self.assertIn("skewness", c_qwen["score_polarization"])

        c_broken = comp["comparison_c_models_vs_consensus"]["broken_model"]
        self.assertFalse(c_broken["eligible_for_committee"])
        self.assertEqual(c_broken["json_unrecoverable_count"], 1)
        self.assertAlmostEqual(c_broken["json_unrecoverable_rate_pct"], 16.67, places=2)
        self.assertEqual(c_broken["valid_complete_cases"], 5)
        self.assertEqual(c_broken["overall_complete_case"]["sample_size"], 5)
        self.assertEqual(c_broken["overall_penalized_sensitivity"]["sample_size"], 6)
        self.assertIsNotNone(comp["comparison_d_layer12_vs_consensus"])

        # 2. Validação manual independente das Camadas 1 e 2
        sec_recs = [
            {"section": "BHC", "human_present": True, "parser_detected": True},
            {"section": "BHC", "human_present": True, "parser_detected": False, "root_cause": "missing_formal_heading"},
            {"section": "MSE", "human_present": True, "parser_detected": False, "root_cause": "parser_failure"},
            {"section": "MSE", "human_present": False, "parser_detected": False, "root_cause": "true_clinical_omission"},
        ]
        det_recs = [
            {"detector": "ismp_abbr", "human_positive": True, "detector_positive": True},
            {"detector": "ismp_abbr", "human_positive": False, "detector_positive": False},
            {"detector": "red_flags", "human_positive": True, "detector_positive": False},
            {"detector": "red_flags", "human_positive": True, "detector_positive": True},
        ]
        det_val = HumanValidationPipeline.evaluate_deterministic_layers_manual_validation(
            section_records=sec_recs,
            detector_records=det_recs,
        )
        self.assertAlmostEqual(det_val["parser_v2_by_section"]["BHC"]["precision"], 1.0, places=4)
        self.assertAlmostEqual(det_val["parser_v2_by_section"]["BHC"]["recall"], 0.5, places=4)
        self.assertEqual(det_val["parser_v2_by_section"]["BHC"]["root_cause_breakdown"]["missing_formal_heading"], 1)
        self.assertEqual(det_val["parser_v2_by_section"]["MSE"]["root_cause_breakdown"]["parser_failure"], 1)
        self.assertEqual(det_val["parser_v2_by_section"]["MSE"]["root_cause_breakdown"]["true_clinical_omission"], 1)
        self.assertAlmostEqual(det_val["layer2_detectors"]["ismp_abbr"]["sensitivity"], 1.0, places=4)
        self.assertAlmostEqual(det_val["layer2_detectors"]["ismp_abbr"]["specificity"], 1.0, places=4)
        self.assertAlmostEqual(det_val["layer2_detectors"]["red_flags"]["sensitivity"], 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
