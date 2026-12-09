"""
tests/test_validation.py
Testes unitários para o módulo de Validação Clínica e Concordância Inter-Avaliadores (Camada 4).
Valida:
1. Kappa Ponderado Quadrático
2. ICC(2,1) e ICC(3,1)
3. Avaliação Multidimensional Inter-Rater
4. Teste de Viés de Verbosidade (Length Bias)
5. Exportação de Tabela LaTeX para Artigo SBC
"""

import unittest
import sys
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.validation import ClinicalValidationEngine


class TestClinicalValidationEngine(unittest.TestCase):

    def setUp(self):
        self.engine = ClinicalValidationEngine()

    def test_quadratic_weighted_kappa_identical(self):
        """Testa se avaliações idênticas resultam em Kappa = 1.0."""
        r1 = [1, 2, 3, 4, 5, 4, 3, 2, 1, 5]
        r2 = [1, 2, 3, 4, 5, 4, 3, 2, 1, 5]
        kappa = self.engine.quadratic_weighted_kappa(r1, r2)
        self.assertEqual(kappa, 1.0)

    def test_quadratic_weighted_kappa_minor_discrepancy(self):
        """Testa se discrepâncias pequenas (adjacentes ±1) preservam alto Kappa quadrático."""
        r1 = [4, 5, 3, 4, 5, 2, 3, 4, 5, 4]
        r2 = [4, 4, 3, 5, 5, 2, 4, 4, 5, 3]  # desvios de no máximo 1 ponto
        kappa = self.engine.quadratic_weighted_kappa(r1, r2)
        self.assertGreater(kappa, 0.70)

    def test_calculate_icc_perfect_and_types(self):
        """Testa cálculo de ICC(2,1) e ICC(3,1)."""
        # Matriz perfeitamente correlacionada com variância entre sujeitos
        matrix = np.array([
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
            [4.0, 4.0],
            [5.0, 5.0]
        ])
        icc_21 = self.engine.calculate_icc(matrix, icc_type="ICC21")
        self.assertEqual(icc_21["icc"], 1.0)
        self.assertEqual(icc_21["interpretation"], "Excelente")

        icc_31 = self.engine.calculate_icc(matrix, icc_type="ICC31")
        self.assertEqual(icc_31["icc"], 1.0)

    def test_inter_rater_agreement_metrics(self):
        """Testa cálculo completo de concordância (Spearman, MAE, concordância exata e adjacente)."""
        rater_a = [5, 4, 3, 2, 5, 4, 3, 1, 5, 4]
        rater_b = [5, 4, 4, 2, 4, 4, 3, 2, 5, 4]

        res = self.engine.evaluate_inter_rater_agreement(rater_a, rater_b, dimension_name="Completude")
        self.assertEqual(res["sample_size"], 10)
        self.assertIn("quadratic_kappa", res)
        self.assertIn("icc_21", res)
        self.assertIn("spearman_rho", res)
        self.assertIn("mae", res)
        self.assertGreaterEqual(res["adjacent_agreement_pct"], 90.0)
        self.assertLessEqual(res["mae"], 0.5)

    def test_evaluate_verbosity_bias(self):
        """Testa detecção de ausência e presença de viés de extensão/tamanho."""
        # Caso 1: Sem viés (tamanho oscila e notas permanecem estáveis/descorrelacionadas)
        lengths = [500, 1500, 800, 2000, 600, 1200, 2500, 700, 1100, 1800]
        scores_unbiased = [85.0, 84.0, 86.0, 85.0, 84.0, 86.0, 85.0, 85.0, 86.0, 84.0]
        res_unbiased = self.engine.evaluate_verbosity_bias(lengths, scores_unbiased)
        self.assertEqual(res_unbiased["bias_risk"], "BAIXO_VIES")
        self.assertLess(abs(res_unbiased["spearman_rho"]), 0.25)

        # Caso 2: Viés severo (laudo longo sempre ganha nota mais alta)
        lengths_sorted = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
        scores_biased = [40.0, 45.0, 52.0, 60.0, 68.0, 75.0, 82.0, 88.0, 94.0, 99.0]
        res_biased = self.engine.evaluate_verbosity_bias(lengths_sorted, scores_biased)
        self.assertEqual(res_biased["bias_risk"], "VIES_ALTO")
        self.assertGreater(res_biased["spearman_rho"], 0.8)

    def test_generate_latex_agreement_table(self):
        """Testa geração de tabela LaTeX no formato SBC."""
        sample_results = [
            {
                "dimension": "Completude Estrutural",
                "sample_size": 50,
                "quadratic_kappa": 0.824,
                "icc_21": 0.835,
                "spearman_rho": 0.791,
                "mae": 0.28,
                "adjacent_agreement_pct": 96.0
            },
            {
                "dimension": "Segurança Medicamentosa",
                "sample_size": 50,
                "quadratic_kappa": 0.762,
                "icc_21": 0.780,
                "spearman_rho": 0.744,
                "mae": 0.35,
                "adjacent_agreement_pct": 92.0
            }
        ]
        table_str = self.engine.generate_latex_agreement_table(sample_results)
        self.assertIn("\\begin{table}", table_str)
        self.assertIn("Completude Estrutural", table_str)
        self.assertIn("0.824", table_str)
        self.assertIn("tab:concordancia_avaliadores", table_str)


if __name__ == "__main__":
    unittest.main()
