"""
tests/test_academic_alignments.py
Testes unitários e de integração para os alinhamentos didático-científicos das Aulas 02, 05 e 06:
1. Aula 02: Lei Universal de Zipf (regressão log-log), anomalia HIPAA ('___') e Cortes de H. P. Luhn.
2. Aula 05: Triagem de Contradições Clínicas via NLI Zero-Shot ('O Pulo do Gato').
3. Aula 06: Perplexidade Intrínseca (PPL), ROUGE-L (LCS) e Similaridade Semântica Contextual Inter-Seções.
4. Projeto SBC: Comparativo Explícito 'Bons vs. Maus Laudos' com Quartis (Q1, Mediana, Q3) e Tabela LaTeX.
"""

import unittest
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.academic_metrics import AcademicMetricsEvaluator
from pipeline.heuristics import HeuristicQualityEvaluator
from pipeline.benchmark import AblationBenchmarkSuite
from pipeline.export_sbc import SBCArticleExporter
from pipeline.synthetic_fixtures import SYNTHETIC_DISCHARGE_NOTES
from pipeline.synthetic_degradation import ClinicalDegradationEngine


class TestAcademicAlignments(unittest.TestCase):

    def setUp(self):
        self.academic = AcademicMetricsEvaluator()
        self.heuristics = HeuristicQualityEvaluator()
        self.degrader = ClinicalDegradationEngine(seed=42)
        self.suite = AblationBenchmarkSuite()
        self.sample_notes = SYNTHETIC_DISCHARGE_NOTES

    def test_perplexity_discriminates_clean_vs_degraded(self):
        """Verifica se a Perplexidade (Aula 06) aumenta quando o laudo sofre degradações sintáticas/estruturais."""
        clean_text = self.sample_notes[0]["text"]
        deg_posology = self.degrader.degrade(clean_text, mode="strip_posology")["degraded_text"]
        deg_abbr = self.degrader.degrade(deg_posology, mode="inject_bad_abbreviations")["degraded_text"]

        ppl_clean = self.academic.compute_document_perplexity(clean_text)
        ppl_deg = self.academic.compute_document_perplexity(deg_abbr)

        self.assertIn("perplexity", ppl_clean)
        self.assertIn("mean_nll", ppl_clean)
        self.assertGreater(ppl_deg["perplexity"], ppl_clean["perplexity"])

    def test_rouge_l_calculation(self):
        """Testa cálculo exato de ROUGE-L via Maior Subsequência Comum (Aula 06 - Slide 3)."""
        cand = "The quick brown dog jumps on the log"
        ref = "The quick brown fox jumps over the lazy dog"
        res = self.academic.compute_rouge_l(cand, ref)

        # LCS = {the, quick, brown, jumps, the} ou {the, quick, brown, dog} -> 5 palavras
        # Precision = 5/8 = 0.625, Recall = 5/9 = 0.5556
        self.assertAlmostEqual(res["rougeL_precision"], 5 / 8, places=3)
        self.assertAlmostEqual(res["rougeL_recall"], 5 / 9, places=3)
        self.assertGreater(res["rougeL_f1"], 0.55)

    def test_section_semantic_similarity(self):
        """Testa convergência semântica contextual inter-seções (BERTScore proxy - Aula 06)."""
        clean_text = self.sample_notes[0]["text"]
        h_res = self.heuristics.evaluate_all(clean_text)
        sem_sim = h_res["academic_metrics"]["section_semantic_similarity"]

        self.assertIn("semantic_similarity_f1", sem_sim)
        self.assertGreater(sem_sim["semantic_similarity_f1"], 0.35)
        self.assertEqual(sem_sim["status"], "COMPUTED")

    def test_nli_clinical_consistency_detects_modality_d_contradiction(self):
        """Testa se a triagem NLI ('O Pulo do Gato' - Aula 05) detecta contradição semântica inter-seções."""
        clean_text = self.sample_notes[0]["text"]
        deg_d = self.degrader.degrade(clean_text, mode="inject_semantic_contradiction")["degraded_text"]

        h_clean = self.heuristics.evaluate_all(clean_text)
        h_deg = self.heuristics.evaluate_all(deg_d)

        nli_clean = h_clean["academic_metrics"]["nli_consistency"]
        nli_deg = h_deg["academic_metrics"]["nli_consistency"]

        self.assertEqual(nli_clean["nli_overall_label"], "ENTAILMENT")
        self.assertEqual(nli_deg["nli_overall_label"], "CONTRADICTION")
        self.assertGreaterEqual(nli_deg["contradictions_count"], 1)

    def test_zipf_and_luhn_analysis(self):
        """Testa análise da Lei de Zipf e Cortes de H. P. Luhn no corpus clínico (Aula 02)."""
        texts = [n["text"] for n in self.sample_notes]
        zipf_res = self.academic.compute_zipf_and_luhn_analysis(texts, top_k=15)

        self.assertEqual(zipf_res["documents_analyzed"], len(texts))
        self.assertGreater(zipf_res["vocabulary_size"], 30)
        self.assertGreater(zipf_res["zipf_alpha_exponent"], 0.3)
        self.assertGreater(zipf_res["zipf_r_squared"], 0.70)
        self.assertIn("hipaa_anonymization_anomaly", zipf_res)
        self.assertIn("luhn_cutoff_zones", zipf_res)
        self.assertTrue(len(zipf_res["top_k_zipf_distribution"]) > 0)

    def test_good_vs_bad_comparison_and_sbc_table(self):
        """Testa comparativo explícito Bons vs. Maus Laudos com Quartis e exportação LaTeX SBC."""
        gvb = self.suite.run_good_vs_bad_comparison(self.sample_notes, backend="mock")
        groups = gvb["groups"]

        self.assertIn("good_original", groups)
        self.assertIn("bad_posology", groups)
        self.assertIn("bad_contradiction", groups)
        self.assertIn("bad_severe_combined", groups)

        good_mean = groups["good_original"]["cq_ds_mean"]
        bad_pos_mean = groups["bad_posology"]["cq_ds_mean"]
        bad_sev_mean = groups["bad_severe_combined"]["cq_ds_mean"]

        # Escore dos bons laudos deve superar significativamente os maus laudos
        self.assertGreater(good_mean, bad_pos_mean)
        self.assertGreater(bad_pos_mean, bad_sev_mean)

        # Verifica quartis Q1, Mediana, Q3 e métricas da Aula 06
        for g in groups.values():
            self.assertIn("cq_ds_q1", g)
            self.assertIn("cq_ds_median", g)
            self.assertIn("cq_ds_q3", g)
            self.assertLessEqual(g["cq_ds_q1"], g["cq_ds_median"])
            self.assertLessEqual(g["cq_ds_median"], g["cq_ds_q3"])
            self.assertIn("mean_perplexity", g)
            self.assertIn("mean_rouge_l_f1", g)
            self.assertIn("mean_semantic_f1", g)

        # Gera tabela LaTeX SBC
        tex_table = SBCArticleExporter.generate_latex_good_vs_bad_table(gvb)
        self.assertIn("\\begin{table}", tex_table)
        self.assertIn("tab:bons_vs_maus_laudos", tex_table)
        self.assertIn("Bons Laudos", tex_table)
        self.assertIn("ROUGE-L", tex_table)


if __name__ == "__main__":
    unittest.main()
