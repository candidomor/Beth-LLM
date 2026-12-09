"""
pipeline/validation.py
Módulo de Validação Clínica e Análise de Concordância Inter-Avaliadores (Inter-Rater Agreement).
Projetado para artigos científicos em Informática em Saúde (padrão SBC / Journal of Biomedical Informatics).

Implementa:
1. Kappa Ponderado Quadrático (Weighted Quadratic Kappa) para escalas ordinais (1 a 5).
2. Coeficiente de Correlação Intraclasse (ICC Two-Way Mixed - Shrout & Fleiss / McGraw & Wong).
3. Correlação de Postos de Spearman, Correlação Linear de Pearson e Erro Absoluto Médio (MAE).
4. Teste de Viés de Extensão / Verbosidade (Length/Verbosity Bias) correlacionando tamanho do laudo com scores.
5. Exportação automática de tabelas LaTeX de validação para o template SBC.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from src.validation.human_validation import HumanValidationPipeline, fallback_krippendorff_alpha_ordinal


class ClinicalValidationEngine:
    """Motor de validação psicométrica e concordância clínica entre médicos e IA."""

    @staticmethod
    def quadratic_weighted_kappa(rater1: List[Union[int, float]], rater2: List[Union[int, float]]) -> float:
        """
        Calcula o Cohen's Kappa com ponderação quadrática para notas ordinais (1 a 5).
        Penaliza desvios maiores (ex.: nota 1 vs 5) com peso quadrático w = 1 - (i-j)^2 / (k-1)^2.
        """
        r1 = np.array(rater1, dtype=int)
        r2 = np.array(rater2, dtype=int)
        
        # Garante limites válidos [1, 5]
        r1 = np.clip(r1, 1, 5)
        r2 = np.clip(r2, 1, 5)

        if len(r1) == 0 or len(r2) == 0:
            return 0.0

        try:
            kappa = cohen_kappa_score(r1, r2, weights="quadratic", labels=[1, 2, 3, 4, 5])
            return float(round(kappa, 3))
        except Exception:
            return 0.0

    @staticmethod
    def calculate_icc(
        ratings_matrix: np.ndarray,
        icc_type: str = "ICC21"
    ) -> Dict[str, float]:
        """
        Calcula o Coeficiente de Correlação Intraclasse (ICC) baseado em ANOVA de Dois Fatores.
        ratings_matrix: matriz (N laudos x K avaliadores).
        icc_type:
          - 'ICC21': Two-way random effects, single rater, absolute agreement.
          - 'ICC31': Two-way mixed effects, single rater, consistency.
          - 'ICC2k': Two-way random effects, average of k raters, absolute agreement.
        Retorna dicionário com ICC, F-stat, p-value e limites de interpretação.
        """
        Y = np.asarray(ratings_matrix, dtype=float)
        n, k = Y.shape
        if n < 3 or k < 2:
            return {"icc": 0.0, "p_value": 1.0, "type": icc_type, "interpretation": "Amostra insuficiente"}

        # Médias
        grand_mean = np.mean(Y)
        row_means = np.mean(Y, axis=1)
        col_means = np.mean(Y, axis=0)

        # Somas dos Quadrados (SS)
        ss_total = np.sum((Y - grand_mean) ** 2)
        ss_rows = k * np.sum((row_means - grand_mean) ** 2)  # Between targets (laudos)
        ss_cols = n * np.sum((col_means - grand_mean) ** 2)  # Between judges
        ss_error = ss_total - ss_rows - ss_cols              # Residual / Interaction

        # Graus de liberdade (df)
        df_rows = n - 1
        df_cols = k - 1
        df_error = (n - 1) * (k - 1)

        # Quadrados Médios (MS)
        ms_rows = ss_rows / max(1, df_rows)
        ms_cols = ss_cols / max(1, df_cols)
        ms_error = max(1e-9, ss_error / max(1, df_error))

        if icc_type == "ICC21":
            # Shrout & Fleiss (1979) Two-way random, single measure, absolute agreement
            numerator = ms_rows - ms_error
            denominator = ms_rows + (k - 1) * ms_error + (k / n) * (ms_cols - ms_error)
            icc = numerator / max(1e-9, denominator)
        elif icc_type == "ICC31":
            # Two-way mixed, single measure, consistency
            numerator = ms_rows - ms_error
            denominator = ms_rows + (k - 1) * ms_error
            icc = numerator / max(1e-9, denominator)
        elif icc_type == "ICC2k":
            # Two-way random, average measure
            numerator = ms_rows - ms_error
            denominator = ms_rows + (ms_cols - ms_error) / n
            icc = numerator / max(1e-9, denominator)
        else:
            icc = 0.0

        icc = float(np.clip(icc, -1.0, 1.0))

        # Interpretação clássica de Koo & Li (2016)
        if icc >= 0.90:
            interp = "Excelente"
        elif icc >= 0.75:
            interp = "Boa"
        elif icc >= 0.50:
            interp = "Moderada"
        else:
            interp = "Fraca"

        return {
            "icc": round(icc, 3),
            "type": icc_type,
            "ms_between_notes": round(float(ms_rows), 3),
            "ms_between_raters": round(float(ms_cols), 3),
            "ms_error": round(float(ms_error), 3),
            "interpretation": interp
        }

    @classmethod
    def evaluate_inter_rater_agreement(
        cls,
        ratings_a: List[Union[int, float]],
        ratings_b: List[Union[int, float]],
        dimension_name: str = "Geral",
        cluster_ids: Optional[Union[List[Any], np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        Avaliação psicométrica completa de concordância entre duas séries de notas.
        Hierarquia de Métricas para o Artigo SBC:
        - Primárias: MAE, Spearman rho, ICC(2,1) de concordância absoluta, Quadratic Kappa (com IC 95% Bootstrap)
        - Secundárias: ICC(3,1), Pearson r, Concordância Exata e Adjacente (<= 1 ponto).
        Suporta Cluster Bootstrap se 'cluster_ids' (subject_id) for fornecido.
        """
        a = np.array(ratings_a, dtype=float)
        b = np.array(ratings_b, dtype=float)

        if len(a) != len(b) or len(a) == 0:
            return {"error": "Vetores de tamanho diferente ou vazios"}

        n = len(a)
        diffs = np.abs(a - b)
        exact_match = float(np.mean(diffs == 0) * 100.0)
        adjacent_match = float(np.mean(diffs <= 1.0) * 100.0)
        mae = float(np.mean(diffs))

        # Quadratic Kappa (arredonda para escala ordinal inteira 1-5)
        q_kappa = cls.quadratic_weighted_kappa(np.round(a), np.round(b))
        cids = np.asarray(cluster_ids) if cluster_ids is not None else None
        kappa_ci_low, kappa_ci_high = HumanValidationPipeline._compute_kappa_ci(a, b, cluster_ids=cids)

        # Correlação de Spearman e Pearson
        if np.std(a) > 0 and np.std(b) > 0:
            spearman_res = stats.spearmanr(a, b)
            spearman_rho = float(spearman_res.statistic)
            spearman_p = float(spearman_res.pvalue)
            pearson_res = stats.pearsonr(a, b)
            pearson_r = float(pearson_res.statistic)
            pearson_p = float(pearson_res.pvalue)
        else:
            spearman_rho, spearman_p = 0.0, 1.0
            pearson_r, pearson_p = 0.0, 1.0

        # ICC(2,1) e ICC(3,1)
        matrix = np.column_stack([a, b])
        icc_dict = cls.calculate_icc(matrix, icc_type="ICC21")
        icc_31_dict = cls.calculate_icc(matrix, icc_type="ICC31")

        # Classificação de Força de Acordo (Landis & Koch / Fleiss)
        if q_kappa >= 0.81:
            agreement_strength = "Quase Perfeita (Almost Perfect)"
        elif q_kappa >= 0.61:
            agreement_strength = "Substancial (Substantial)"
        elif q_kappa >= 0.41:
            agreement_strength = "Moderada (Moderate)"
        elif q_kappa >= 0.21:
            agreement_strength = "Razoável (Fair)"
        else:
            agreement_strength = "Leve / Pobre (Slight/Poor)"

        primary_metrics = {
            "mae": round(mae, 2),
            "spearman_rho": round(spearman_rho, 3),
            "spearman_p_value": round(spearman_p, 4),
            "icc_21": icc_dict["icc"],
            "quadratic_kappa": round(q_kappa, 3),
            "quadratic_kappa_ci_95": (kappa_ci_low, kappa_ci_high),
            "quadratic_kappa_ci_str": f"[{kappa_ci_low:.3f}, {kappa_ci_high:.3f}]"
        }

        secondary_metrics = {
            "icc_31": icc_31_dict["icc"],
            "pearson_r": round(pearson_r, 3),
            "pearson_p_value": round(pearson_p, 4),
            "exact_agreement_pct": round(exact_match, 1),
            "adjacent_agreement_pct": round(adjacent_match, 1)
        }

        return {
            "dimension": dimension_name,
            "sample_size": n,
            "primary_metrics": primary_metrics,
            "secondary_metrics": secondary_metrics,
            "cluster_bootstrap_used": bool(cids is not None),
            # Chaves legadas
            "quadratic_kappa": round(q_kappa, 3),
            "quadratic_kappa_ci_95": (kappa_ci_low, kappa_ci_high),
            "agreement_strength": agreement_strength,
            "icc_21": icc_dict["icc"],
            "icc_interpretation": icc_dict["interpretation"],
            "spearman_rho": round(spearman_rho, 3),
            "spearman_p_value": round(spearman_p, 4),
            "pearson_r": round(pearson_r, 3),
            "pearson_p_value": round(pearson_p, 4),
            "mae": round(mae, 2),
            "exact_agreement_pct": round(exact_match, 1),
            "adjacent_agreement_pct": round(adjacent_match, 1)
        }

    @staticmethod
    def evaluate_verbosity_bias(
        lengths: List[int],
        scores: List[Union[int, float]],
        human_consensus_scores: Optional[List[Union[int, float]]] = None,
        score_label: str = "Score CQ-DS"
    ) -> Dict[str, Any]:
        """
        Avalia o Viés de Verbosidade/Extensão (Length Bias / Verbosity Bias).
        Verifica se o avaliador premia sumários meramente mais longos
        com notas mais altas, independentemente da concisão clínica.
        Alinhado ao critério MedJUDGE (|r| < 0.20, |rho| < 0.20).
        Suporta correlação parcial controlando pelo consenso médico humano (Z).
        """
        x = np.array(lengths, dtype=float)
        y = np.array(scores, dtype=float)

        if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
            return {
                "score_label": score_label,
                "pearson_r": 0.0,
                "spearman_rho": 0.0,
                "interpretation": "Variação insuficiente para avaliar viés",
                "bias_risk": "INDETERMINADO"
            }

        pearson_r, pearson_p = stats.pearsonr(x, y)
        spearman_rho, spearman_p = stats.spearmanr(x, y)

        # Critério estrito MedJUDGE: |r| < 0.20
        if abs(spearman_rho) < 0.20:
            risk = "BAIXO_VIES"
            desc = "Modelo robusto: pontuação clínica independente da extensão (|rho| < 0.20, p > 0.05)."
        elif spearman_rho >= 0.20 and spearman_p < 0.05:
            risk = "VIES_ALTO"
            desc = "Alerta de Viés de Verbosidade: modelo premia extensão em detrimento da concisão (|rho| >= 0.20)."
        elif spearman_rho <= -0.20 and spearman_p < 0.05:
            risk = "VIES_PENALIZACAO_EXTENSAO"
            desc = "Alerta de Viés Inverso: modelo penaliza sumários extensos mesmo quando pertinentes (|rho| >= 0.20)."
        else:
            risk = "VIES_MODERADO"
            desc = "Correlação intermediária sem significância estatística conclusiva."

        partial_info = None
        if human_consensus_scores is not None and len(human_consensus_scores) == len(x):
            z = np.array(human_consensus_scores, dtype=float)
            if np.std(z) > 0 and len(x) >= 5:
                r_xy = float(pearson_r)
                r_xz = float(stats.pearsonr(x, z).statistic)
                r_yz = float(stats.pearsonr(y, z).statistic)
                denom = np.sqrt(max(1e-9, (1.0 - r_xz**2) * (1.0 - r_yz**2)))
                r_xyz = (r_xy - r_xz * r_yz) / denom
                r_xyz = float(np.clip(r_xyz, -1.0, 1.0))

                df_p = len(x) - 3
                if df_p > 0 and abs(r_xyz) < 1.0:
                    t_val = r_xyz * np.sqrt(df_p / max(1e-9, 1.0 - r_xyz**2))
                    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=df_p)))
                else:
                    t_val = 0.0
                    p_val = 1.0

                partial_info = {
                    "partial_r": round(r_xyz, 3),
                    "p_value": round(p_val, 4),
                    "t_statistic": round(float(t_val), 3),
                    "df": df_p,
                    "interpretation": (
                        "Correlação parcial não-significativa (|r| < 0.20): ausência de viés de extensão após controlar pelo consenso médico."
                        if abs(r_xyz) < 0.20 else
                        "Correlação residual detectada após controle pelo consenso humano."
                    )
                }

        res = {
            "score_label": score_label,
            "sample_size": len(x),
            "mean_length_tokens": round(float(np.mean(x)), 1),
            "std_length_tokens": round(float(np.std(x)), 1),
            "pearson_r": round(float(pearson_r), 3),
            "pearson_p_value": round(float(pearson_p), 4),
            "spearman_rho": round(float(spearman_rho), 3),
            "spearman_p_value": round(float(spearman_p), 4),
            "bias_risk": risk,
            "interpretation": desc
        }
        if partial_info is not None:
            res["partial_correlation_controlling_for_human"] = partial_info

        return res

    @classmethod
    def generate_latex_agreement_table(
        cls,
        agreement_results: List[Dict[str, Any]],
        caption: str = "Concordância Inter-Avaliadores entre Especialistas Humanos e Juiz LLM",
        label: str = "tab:concordancia_avaliadores"
    ) -> str:
        """
        Gera tabela LaTeX elegante para o artigo SBC reportando:
        Dimensão, N, Kappa Quadrático, ICC(2,1), Spearman Rho, MAE e Concordância Adjacente (±1).
        """
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\small",
            "\\begin{tabular}{lrrrrrr}",
            "\\hline",
            "\\textbf{Dimensão Avaliada} & \\textbf{N} & \\textbf{Kappa Quad.} & \\textbf{ICC(2,1)} & \\textbf{Spearman $\\rho$} & \\textbf{MAE} & \\textbf{Agr. $\\pm 1$ (\\%)} \\\\",
            "\\hline"
        ]

        for res in agreement_results:
            dim = res.get("dimension", "Dimensão")
            n = res.get("sample_size", 0)
            k = res.get("quadratic_kappa", 0.0)
            icc = res.get("icc_21", 0.0)
            rho = res.get("spearman_rho", 0.0)
            mae = res.get("mae", 0.0)
            adj = res.get("adjacent_agreement_pct", 0.0)

            lines.append(
                f"{dim} & {n} & {k:.3f} & {icc:.3f} & {rho:.3f} & {mae:.2f} & {adj:.1f}\\% \\\\"
            )

        lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\begin{flushleft}",
            "\\scriptsize \\textit{Nota: Kappa Quad. = Cohen's Kappa com ponderação quadrática; ICC(2,1) = Two-way random effects; MAE = Erro Absoluto Médio; Agr. $\\pm 1$ = Concordância com tolerância máxima de 1 ponto.}",
            "\\end{flushleft}",
            "\\end{table}"
        ])

        return "\n".join(lines)
