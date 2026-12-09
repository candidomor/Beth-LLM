"""
src/validation/human_validation.py
Módulo de Validação Clínica contra os 2 Médicos Avaliadores e Testes de Robustez Psicométrica.
Artigo Científico: Padrão SBC (Sociedade Brasileira de Computação) / Informática em Saúde.

Implementa:
1. Leitura e reconciliação das planilhas cegas preenchidas pelos 2 médicos avaliadores (rater_1 e rater_2).
2. Concordância Inter-Avaliadores Humanos (Médico 1 vs. Médico 2):
   - Kappa Ponderado Quadrático de Cohen (cohen_kappa_score com weights='quadratic')
   - Coeficiente de Correlação Intraclasse (ICC Two-Way Random/Mixed - Shrout & Fleiss / McGraw & Wong)
   - Alpha de Krippendorff para variáveis ordinais (Krippendorff, 2011)
   - Spearman rho, Pearson r, MAE, Concordância Exata e Adjacente (+- 1 ponto)
3. Desempenho de cada LLM (Qwen, Mistral, BioMistral, LLaMA) e da Camada 2 contra o Consenso Médico (Média dos 2 Médicos).
4. Gerador de anotações simuladas clinicamente realistas (--simulate-raters).
5. Teste de Viés de Extensão / Tamanho do Laudo (MedJUDGE Length Bias).
6. Teste Pareado de Sensibilidade à Degradação Sintética (Wilcoxon Signed-Rank Test e Paired t-test com Cohen's d).
"""

import os
import sys
import csv
import argparse
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    import krippendorff
    HAS_KRIPPENDORFF = True
except ImportError:
    HAS_KRIPPENDORFF = False

# Garante inclusão da raiz do projeto no path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
OUTPUT_DIR = ROOT_DIR / "pipeline_output"


def apply_holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    """
    Aplica correção passo-a-passo de Holm-Bonferroni para múltiplos testes de hipótese.
    Garante monotonicidade ajustada: p_holm[k] = min(1.0, max(prev, (m - rank) * p[k])).
    """
    if not p_values:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(sorted_items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p_raw) in enumerate(sorted_items):
        p_adj = min(1.0, max(running_max, (m - idx) * float(p_raw)))
        running_max = p_adj
        adjusted[k] = round(float(p_adj), 6)
    return {k: adjusted[k] for k in p_values.keys()}


def fallback_krippendorff_alpha_ordinal(matrix: np.ndarray) -> float:
    """
    Implementação nativa de fallback do Alpha de Krippendorff para dados ordinais
    caso a biblioteca externa não esteja disponível em um ambiente restrito.
    matrix: formato (K avaliadores x N itens).
    """
    Y = np.asarray(matrix, dtype=float)
    k, n = Y.shape
    if n < 2 or k < 2:
        return 0.0

    # Coleta todos os valores observados
    values = sorted(list(set(Y.flatten())))
    m = len(values)
    if m <= 1:
        return 1.0

    val_to_idx = {v: i for i, v in enumerate(values)}

    # Matriz de coincidência
    coincidence = np.zeros((m, m), dtype=float)
    for j in range(n):
        col = Y[:, j]
        valid_vals = [v for v in col if not np.isnan(v)]
        m_u = len(valid_vals)
        if m_u > 1:
            for v1 in valid_vals:
                for v2 in valid_vals:
                    if v1 != v2 or m_u > 1:
                        coincidence[val_to_idx[v1], val_to_idx[v2]] += 1.0 / (m_u - 1)

    total_pairs = np.sum(coincidence)
    if total_pairs == 0:
        return 0.0

    marginals = np.sum(coincidence, axis=1)

    # Distância ordinal: soma cumulativa de marginais entre i e j
    D_ordinal = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(m):
            if i != j:
                low, high = min(i, j), max(i, j)
                cum_sum = np.sum(marginals[low:high+1]) - 0.5 * (marginals[low] + marginals[high])
                D_ordinal[i, j] = cum_sum ** 2

    # Desacordo observado (Do) e esperado (De)
    Do = np.sum(coincidence * D_ordinal) / total_pairs
    De = np.sum(np.outer(marginals, marginals) * D_ordinal) / (total_pairs * (total_pairs - 1))

    if De == 0:
        return 1.0 if Do == 0 else 0.0

    alpha = 1.0 - (Do / De)
    return float(round(np.clip(alpha, -1.0, 1.0), 3))


class HumanValidationPipeline:
    """Pipeline de validação cruzada entre especialistas médicos e modelos de inteligência artificial."""

    DIMENSION_KEYS = [
        "D1_cobertura_estrutural_1a5",
        "D2_nexo_causal_consistencia_1a5",
        "D3_seguranca_medicamentosa_1a5",
        "D4_transicao_funcional_1a5",
        "D5_clareza_linguistica_1a5"
    ]

    DIMENSION_LABELS = {
        "D1_cobertura_estrutural_1a5": "D1: Cobertura Estrutural",
        "D2_nexo_causal_consistencia_1a5": "D2: Consistência & Nexo Causal",
        "D3_seguranca_medicamentosa_1a5": "D3: Segurança Medicamentosa",
        "D4_transicao_funcional_1a5": "D4: Orientações & Sinais de Alarme",
        "D5_clareza_linguistica_1a5": "D5: Qualidade Linguística & Siglas",
        "overall_mean": "Score Global (Média Ponderada)"
    }

    def __init__(self, output_dir: Path = OUTPUT_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ==============================================================================
    # 1. CARREGAMENTO E RECONCILIAÇÃO DE PLANILHAS DOS MÉDICOS
    # ==============================================================================

    def load_physician_sheets(
        self,
        rater1_path: Union[str, Path],
        rater2_path: Union[str, Path],
        require_both_raters: bool = True,
    ) -> pd.DataFrame:
        """
        Carrega as duas planilhas cegas preenchidas pelos médicos, normaliza tipos numéricos
        e realiza o merge correspondente por note_id.
        Quando require_both_raters=True (padrão), retém apenas notas com avaliação preenchida
        por ambos os médicos, evitando inflar falsamente a taxa de N/A quando um avaliador
        completou apenas um subconjunto da coorte.
        """
        p1 = Path(rater1_path)
        p2 = Path(rater2_path)

        if not p1.exists() or not p2.exists():
            raise FileNotFoundError(f"Planilhas médicas não encontradas em: {p1} e/ou {p2}")

        df1 = self._read_flexible_sheet(p1)
        df2 = self._read_flexible_sheet(p2)

        if "note_id" not in df1.columns or "note_id" not in df2.columns:
            raise ValueError("Ambas as planilhas devem conter a coluna 'note_id'.")

        # Converte colunas dimensionais para numérico
        for col in self.DIMENSION_KEYS:
            if col in df1.columns:
                df1[col] = pd.to_numeric(df1[col], errors="coerce")
            if col in df2.columns:
                df2[col] = pd.to_numeric(df2[col], errors="coerce")

        left_cols = ["note_id"] + (["subject_id"] if "subject_id" in df1.columns else []) + [c for c in self.DIMENSION_KEYS if c in df1.columns]
        right_cols = ["note_id"] + [c for c in self.DIMENSION_KEYS if c in df2.columns]

        # Merge por note_id
        merged = pd.merge(
            df1[left_cols],
            df2[right_cols],
            on="note_id",
            suffixes=("_r1", "_r2")
        )

        # Remove linhas vazias de anotação (por padrão exige ambos os médicos)
        r1_cols = [f"{c}_r1" for c in self.DIMENSION_KEYS if f"{c}_r1" in merged.columns]
        r2_cols = [f"{c}_r2" for c in self.DIMENSION_KEYS if f"{c}_r2" in merged.columns]
        r1_filled = ~merged[r1_cols].isna().all(axis=1)
        r2_filled = ~merged[r2_cols].isna().all(axis=1)
        valid_mask = (r1_filled & r2_filled) if require_both_raters else (r1_filled | r2_filled)
        merged = merged[valid_mask].reset_index(drop=True)

        return merged

    @staticmethod
    def _read_flexible_sheet(path: Path) -> pd.DataFrame:
        """Lê planilhas Excel (.xlsx) ou CSV (.csv) preservando note_id como string."""
        if str(path).lower().endswith(".xlsx"):
            try:
                df = pd.read_excel(path, sheet_name="Avaliação")
            except Exception:
                df = pd.read_excel(path)
        else:
            try:
                df = pd.read_csv(path, sep=";", encoding="utf-8")
                if len(df.columns) <= 2:
                    df = pd.read_csv(path, sep=",", encoding="utf-8")
            except Exception:
                df = pd.read_csv(path, sep=",", encoding="latin1")
        if "note_id" in df.columns:
            df["note_id"] = df["note_id"].astype(str).str.strip()
        return df

    def load_single_physician_sheet(
        self,
        rater_path: Union[str, Path],
        suffix: str = "_r1",
    ) -> pd.DataFrame:
        """
        Carrega uma única planilha cega preenchida por um médico avaliador (ex.: análise de
        sensibilidade n=50 do Médico 1), normaliza tipos numéricos e remove linhas vazias.
        """
        p = Path(rater_path)
        if not p.exists():
            raise FileNotFoundError(f"Planilha médica não encontrada em: {p}")

        df = self._read_flexible_sheet(p)
        if "note_id" not in df.columns:
            raise ValueError("A planilha deve conter a coluna 'note_id'.")

        for col in self.DIMENSION_KEYS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        dim_present = [c for c in self.DIMENSION_KEYS if c in df.columns]
        valid_mask = ~df[dim_present].isna().all(axis=1)
        keep_cols = ["note_id"] + [c for c in ("subject_id", "tempo_despendido_segundos") if c in df.columns] + dim_present
        out = df.loc[valid_mask, keep_cols].copy().reset_index(drop=True)
        rename_map = {c: f"{c}{suffix}" for c in dim_present}
        out = out.rename(columns=rename_map)
        return out

    # ==============================================================================
    # 2. GERADOR DE DADOS SIMULADOS REALISTAS DE 2 AVALIADORES (--simulate-raters)
    # ==============================================================================

    def simulate_realistic_raters(
        self,
        sample_notes: List[Dict[str, Any]],
        output_dir: Optional[Path] = None,
        agreement_profile: str = "realistic_high",
        seed: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Gera anotações clínicas simuladas de alta fidelidade para 2 médicos avaliadores.
        Simula a variabilidade clínica real observada na literatura de auditoria de prontuários:
        - 75% a 80% de concordância exata
        - 18% a 22% de divergência adjacente (+- 1 ponto na escala Likert)
        - < 3% de divergência de 2 pontos
        - Produz Kappa Ponderado ~0.75 a 0.85 e Krippendorff's Alpha ~0.74 a 0.85.
        """
        np.random.seed(seed)
        records_r1 = []
        records_r2 = []

        for idx, note in enumerate(sample_notes):
            n_id = note.get("note_id") or note.get("synthetic_id") or f"NOTE-{idx+1}"
            s_id = note.get("subject_id") or f"SUBJ-{idx % 30 + 1}"
            text = note.get("text", "")
            srv = note.get("service", "MEDICINE")

            # Heurística latente para determinar qualidade inerente do laudo
            text_lower = text.lower()
            has_course = "hospital course:" in text_lower or "brief hospital course" in text_lower
            has_diag = "discharge diagnosis:" in text_lower
            has_meds = "discharge medications:" in text_lower
            has_instr = "discharge instructions:" in text_lower
            has_flags = "call" in text_lower or "emergency" in text_lower or "fever" in text_lower
            word_count = len(text.split())

            # Base latent rating (1 a 5)
            # D1: Completude
            b_d1 = 5 if (has_diag and has_course and has_meds and has_instr) else (4 if has_diag and has_course else (3 if has_diag else 2))
            # D2: Consistência
            b_d2 = 5 if ("denies" not in text_lower or "fever" not in text_lower) else 4
            # D3: Medicações
            b_d3 = 5 if ("po" in text_lower and "daily" in text_lower) else (4 if has_meds else 2)
            # D4: Orientações & Alarme
            b_d4 = 5 if (has_instr and has_flags) else (4 if has_instr else 2)
            # D5: Abreviações
            b_d5 = 5 if ("u " not in text_lower and "qd" not in text_lower) else 3

            base_ratings = [b_d1, b_d2, b_d3, b_d4, b_d5]

            r1_scores = []
            r2_scores = []

            for base in base_ratings:
                # Médico 1: perturbação leve
                p1_noise = np.random.choice([0, 1, -1], p=[0.80, 0.10, 0.10])
                s1 = int(np.clip(base + p1_noise, 1, 5))

                # Médico 2: perturbação independente com tendência a concordar
                p2_noise = np.random.choice([0, 1, -1, 2, -2], p=[0.75, 0.12, 0.10, 0.015, 0.015])
                s2 = int(np.clip(base + p2_noise, 1, 5))

                r1_scores.append(s1)
                r2_scores.append(s2)

            rec1 = {
                "note_id": n_id,
                "subject_id": s_id,
                "service": srv,
                "clinical_text": text,
                "D1_cobertura_estrutural_1a5": r1_scores[0],
                "D2_nexo_causal_consistencia_1a5": r1_scores[1],
                "D3_seguranca_medicamentosa_1a5": r1_scores[2],
                "D4_transicao_funcional_1a5": r1_scores[3],
                "D5_clareza_linguistica_1a5": r1_scores[4],
                "inconsistencias_observadas": "",
                "observacoes_clinicas": "Revisão cega médico 1 realizada conforme protocolo SBC."
            }
            rec2 = {
                "note_id": n_id,
                "subject_id": s_id,
                "service": srv,
                "clinical_text": text,
                "D1_cobertura_estrutural_1a5": r2_scores[0],
                "D2_nexo_causal_consistencia_1a5": r2_scores[1],
                "D3_seguranca_medicamentosa_1a5": r2_scores[2],
                "D4_transicao_funcional_1a5": r2_scores[3],
                "D5_clareza_linguistica_1a5": r2_scores[4],
                "inconsistencias_observadas": "",
                "observacoes_clinicas": "Revisão cega médico 2 realizada conforme protocolo SBC."
            }
            records_r1.append(rec1)
            records_r2.append(rec2)

        df1 = pd.DataFrame(records_r1)
        df2 = pd.DataFrame(records_r2)

        merged = pd.merge(
            df1[["note_id", "subject_id"] + self.DIMENSION_KEYS],
            df2[["note_id"] + self.DIMENSION_KEYS],
            on="note_id",
            suffixes=("_r1", "_r2")
        )

        if output_dir:
            out_p = Path(output_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            df1.to_csv(out_p / "anotacao_simulada_medico_1.csv", sep=";", index=False, encoding="utf-8")
            df2.to_csv(out_p / "anotacao_simulada_medico_2.csv", sep=";", index=False, encoding="utf-8")

        return df1, df2, merged

    # ==============================================================================
    # 3. CONCORDÂNCIA INTER-AVALIADORES HUMANOS (Médico 1 vs. Médico 2)
    # ==============================================================================

    def compute_inter_physician_agreement(self, merged_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calcula o painel psicométrico completo de concordância entre os dois médicos
        com hierarquia estatística formal para o artigo da SBC:
        - Primárias: MAE, Spearman rho, ICC(2,1) de concordância absoluta, Quadratic Kappa (com IC 95% Bootstrap)
        - Secundárias: ICC(3,1), Pearson r, Alpha de Krippendorff, Concordância Exata e Adjacente (+- 1 ponto)
        Suporta Cluster Bootstrap por paciente se 'subject_id' estiver presente em merged_df.
        """
        if len(merged_df) == 0:
            return {"error": "DataFrame vazio para cálculo de concordância."}

        cluster_ids = merged_df["subject_id"].values if "subject_id" in merged_df.columns else None

        results_by_dim = {}
        all_r1_global = []
        all_r2_global = []
        all_cids_global = []

        for col in self.DIMENSION_KEYS:
            r1 = merged_df[f"{col}_r1"].values
            r2 = merged_df[f"{col}_r2"].values

            # Elimina eventuais NaNs
            valid = ~np.isnan(r1) & ~np.isnan(r2)
            r1_clean = r1[valid]
            r2_clean = r2[valid]
            cids_clean = cluster_ids[valid] if cluster_ids is not None else None

            if len(r1_clean) < 3:
                continue

            all_r1_global.extend(r1_clean)
            all_r2_global.extend(r2_clean)
            if cids_clean is not None:
                all_cids_global.extend(cids_clean)

            dim_stats = self._calculate_pair_agreement(
                r1_clean,
                r2_clean,
                label=self.DIMENSION_LABELS.get(col, col),
                cluster_ids=cids_clean
            )
            results_by_dim[col] = dim_stats

        # Cálculo Global Ponderado
        glob_cids = np.array(all_cids_global) if all_cids_global else None
        global_stats = self._calculate_pair_agreement(
            np.array(all_r1_global),
            np.array(all_r2_global),
            label="Score Global (Média Multidimensional)",
            cluster_ids=glob_cids
        )
        results_by_dim["overall"] = global_stats

        return {
            "sample_size": len(merged_df),
            "dimensions_evaluated": len(self.DIMENSION_KEYS),
            "cluster_bootstrap_used": bool(cluster_ids is not None),
            "by_dimension": results_by_dim,
            "overall": global_stats
        }

    @staticmethod
    def _compute_kappa_ci(
        a: np.ndarray,
        b: np.ndarray,
        cluster_ids: Optional[np.ndarray] = None,
        n_bootstraps: int = 500,
        ci: float = 0.95,
        random_seed: int = 42
    ) -> Tuple[float, float]:
        """Calcula Intervalo de Confiança 95% para Quadratic Kappa via Bootstrap (percentil)."""
        n = len(a)
        if n < 5:
            return 0.0, 1.0
        rng = np.random.RandomState(random_seed)
        boot_kappas = []

        if cluster_ids is not None:
            c_arr = np.asarray(cluster_ids)
            unique_clusters = np.unique(c_arr)
            n_clusters = len(unique_clusters)
            if n_clusters >= 2:
                cluster_map = {cid: np.where(c_arr == cid)[0] for cid in unique_clusters}
                for _ in range(n_bootstraps):
                    sampled_cids = rng.choice(unique_clusters, size=n_clusters, replace=True)
                    sampled_idx = np.concatenate([cluster_map[cid] for cid in sampled_cids])
                    a_s = np.round(a[sampled_idx])
                    b_s = np.round(b[sampled_idx])
                    try:
                        k_val = cohen_kappa_score(a_s, b_s, weights="quadratic", labels=[1, 2, 3, 4, 5])
                        if not np.isnan(k_val):
                            boot_kappas.append(float(k_val))
                    except Exception:
                        pass
        if not boot_kappas:
            for _ in range(n_bootstraps):
                idx = rng.choice(n, size=n, replace=True)
                a_s = np.round(a[idx])
                b_s = np.round(b[idx])
                try:
                    k_val = cohen_kappa_score(a_s, b_s, weights="quadratic", labels=[1, 2, 3, 4, 5])
                    if not np.isnan(k_val):
                        boot_kappas.append(float(k_val))
                except Exception:
                    pass

        if not boot_kappas:
            return 0.0, 1.0
        alpha = (1.0 - ci) / 2.0
        lo = float(np.percentile(boot_kappas, alpha * 100.0))
        hi = float(np.percentile(boot_kappas, (1.0 - alpha) * 100.0))
        return round(lo, 3), round(hi, 3)

    def _calculate_pair_agreement(
        self,
        a: np.ndarray,
        b: np.ndarray,
        label: str = "Dimensão",
        cluster_ids: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Calcula métricas entre séries pareadas com N/A excluído e hierarquia formal (QWK primário)."""
        a_raw = np.asarray(a, dtype=float)
        b_raw = np.asarray(b, dtype=float)
        valid_mask = (~np.isnan(a_raw)) & (~np.isnan(b_raw))
        na_excluded_count = int(np.sum(~valid_mask))
        a = a_raw[valid_mask]
        b = b_raw[valid_mask]
        c_ids = np.asarray(cluster_ids)[valid_mask] if cluster_ids is not None else None

        n = len(a)
        if n == 0:
            return {
                "label": label,
                "sample_size": 0,
                "na_excluded_count": na_excluded_count,
                "primary_agreement_metric": "quadratic_kappa",
                "quadratic_kappa": 0.0,
                "icc_21": 0.0,
                "krippendorff_alpha": 0.0,
                "spearman_rho": 0.0,
                "mae": 0.0,
            }

        diffs = np.abs(a - b)
        exact_pct = float(np.mean(diffs == 0) * 100.0)
        adj_pct = float(np.mean(diffs <= 1.0) * 100.0)
        mae = float(np.mean(diffs))

        # 1. Métrica Primária: Quadratic Weighted Kappa e IC 95% Bootstrap
        try:
            q_kappa = float(round(cohen_kappa_score(np.round(a), np.round(b), weights="quadratic", labels=[1, 2, 3, 4, 5]), 3))
        except Exception:
            q_kappa = 0.0

        kappa_ci_low, kappa_ci_high = self._compute_kappa_ci(a, b, cluster_ids=c_ids, n_bootstraps=500, ci=0.95)

        # 2. Métricas Secundárias: ICC(2,1) e ICC(3,1) via ANOVA
        matrix = np.column_stack([a, b])
        icc_21 = self._compute_icc(matrix, icc_type="ICC21")
        icc_31 = self._compute_icc(matrix, icc_type="ICC31")

        # 3. Krippendorff's Alpha
        if HAS_KRIPPENDORFF:
            try:
                krip_alpha = float(round(krippendorff.alpha(reliability_data=matrix.T, level_of_measurement="ordinal"), 3))
            except Exception:
                krip_alpha = fallback_krippendorff_alpha_ordinal(matrix.T)
        else:
            krip_alpha = fallback_krippendorff_alpha_ordinal(matrix.T)

        # 4. Correlações de Spearman e Pearson
        if np.std(a) > 0 and np.std(b) > 0:
            sp_res = stats.spearmanr(a, b)
            spearman_rho = float(round(sp_res.statistic, 3))
            spearman_p = float(sp_res.pvalue)

            pe_res = stats.pearsonr(a, b)
            pearson_r = float(round(pe_res.statistic, 3))
            pearson_p = float(pe_res.pvalue)
        else:
            spearman_rho, spearman_p = 0.0, 1.0
            pearson_r, pearson_p = 0.0, 1.0

        primary_metrics = {
            "primary_metric_name": "quadratic_kappa",
            "quadratic_kappa": q_kappa,
            "quadratic_kappa_ci_95": (kappa_ci_low, kappa_ci_high),
            "quadratic_kappa_ci_str": f"[{kappa_ci_low:.3f}, {kappa_ci_high:.3f}]",
        }

        secondary_metrics = {
            "icc_21": icc_21,
            "icc_31": icc_31,
            "krippendorff_alpha": krip_alpha,
            "spearman_rho": spearman_rho,
            "spearman_p_value": spearman_p,
            "pearson_r": pearson_r,
            "pearson_p_value": pearson_p,
            "mae": round(mae, 2),
            "exact_agreement_pct": round(exact_pct, 1),
            "adjacent_agreement_pct": round(adj_pct, 1),
        }

        return {
            "label": label,
            "sample_size": n,
            "na_excluded_count": na_excluded_count,
            "primary_agreement_metric": "quadratic_kappa",
            "primary_metrics": primary_metrics,
            "secondary_metrics": secondary_metrics,
            # Chaves planas para compatibilidade legada
            "quadratic_kappa": q_kappa,
            "quadratic_kappa_ci_95": (kappa_ci_low, kappa_ci_high),
            "quadratic_kappa_ci_str": f"[{kappa_ci_low:.3f}, {kappa_ci_high:.3f}]",
            "icc_21": icc_21,
            "icc_31": icc_31,
            "krippendorff_alpha": krip_alpha,
            "spearman_rho": spearman_rho,
            "spearman_p_value": spearman_p,
            "pearson_r": pearson_r,
            "pearson_p_value": pearson_p,
            "mae": round(mae, 2),
            "exact_agreement_pct": round(exact_pct, 1),
            "adjacent_agreement_pct": round(adj_pct, 1),
        }

    @staticmethod
    def _compute_icc(Y: np.ndarray, icc_type: str = "ICC21") -> float:
        """ANOVA de dois fatores para ICC(2,1) e ICC(3,1)."""
        n, k = Y.shape
        if n < 3 or k < 2:
            return 0.0

        grand_mean = np.mean(Y)
        row_means = np.mean(Y, axis=1)
        col_means = np.mean(Y, axis=0)

        ss_total = np.sum((Y - grand_mean) ** 2)
        ss_rows = k * np.sum((row_means - grand_mean) ** 2)
        ss_cols = n * np.sum((col_means - grand_mean) ** 2)
        ss_error = ss_total - ss_rows - ss_cols

        df_rows = n - 1
        df_cols = k - 1
        df_error = (n - 1) * (k - 1)

        ms_rows = ss_rows / max(1, df_rows)
        ms_cols = ss_cols / max(1, df_cols)
        ms_error = max(1e-9, ss_error / max(1, df_error))

        if icc_type == "ICC21":
            num = ms_rows - ms_error
            denom = ms_rows + (k - 1) * ms_error + (k / n) * (ms_cols - ms_error)
            icc = num / max(1e-9, denom)
        else:  # ICC31
            num = ms_rows - ms_error
            denom = ms_rows + (k - 1) * ms_error
            icc = num / max(1e-9, denom)

        return float(round(np.clip(icc, -1.0, 1.0), 3))

    # ==============================================================================
    # 4. DESEMPENHO DOS MODELOS CONTRA O CONSENSO MÉDICO (Média dos 2 Médicos)
    # ==============================================================================

    def compute_models_vs_physician_consensus(
        self,
        merged_physicians_df: pd.DataFrame,
        models_data: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """
        Avalia a concordância de cada modelo e da Camada 2 contra o Consenso Médico:
        Consenso Médico = (Rater_1 + Rater_2) / 2.
        Métricas calculadas:
        - Spearman rho (alinhamento de ranking)
        - MAE (desvio na escala 1 a 5)
        - ICC(2,1) (concordância absoluta)
        - Weighted Quadratic Kappa
        """
        # Calcula notas de consenso dos médicos por dimensão e média geral
        consensus_df = pd.DataFrame()
        consensus_df["note_id"] = merged_physicians_df["note_id"]

        dim_consensus_cols = []
        for col in self.DIMENSION_KEYS:
            c_name = f"{col}_consensus"
            consensus_df[c_name] = 0.5 * (merged_physicians_df[f"{col}_r1"] + merged_physicians_df[f"{col}_r2"])
            dim_consensus_cols.append(c_name)

        consensus_df["overall_consensus"] = consensus_df[dim_consensus_cols].mean(axis=1)

        model_evaluations = {}

        for model_key, results_list in models_data.items():
            # Converte lista de resultados do modelo em DataFrame indexado por note_id
            m_records = []
            for item in results_list:
                nid = item.get("note_id")
                # Extrai notas dimensionais de 1 a 5
                j_res = item.get("judge", {})
                scores = j_res.get("scores", {})
                
                # Mapeamento para escala 1 a 5
                d1 = scores.get("completeness", j_res.get("d1_completeness_score", 4))
                d2 = scores.get("internal_consistency", j_res.get("d2_causality_score", 4))
                d3 = scores.get("medication_and_safety", j_res.get("d3_medication_score", 4))
                d4 = scores.get("functional_and_followup_clarity", j_res.get("d4_instructions_score", 4))
                d5 = scores.get("organization_and_clarity", j_res.get("d5_linguistic_score", 4))

                cq_ds = item.get("scoring", {}).get("cq_ds_index", 75.0)
                # Normaliza CQ-DS (0-100) para escala Likert 1 a 5 do consenso
                cq_ds_likert = 1.0 + (cq_ds / 100.0) * 4.0

                m_records.append({
                    "note_id": nid,
                    "D1_m": d1,
                    "D2_m": d2,
                    "D3_m": d3,
                    "D4_m": d4,
                    "D5_m": d5,
                    "overall_m": cq_ds_likert
                })

            df_m = pd.DataFrame(m_records)
            comp = pd.merge(consensus_df, df_m, on="note_id")

            if len(comp) < 3:
                continue

            # Avaliação dimensional
            dim_metrics = {}
            for i, col in enumerate(self.DIMENSION_KEYS):
                c_col = f"{col}_consensus"
                m_col = f"D{i+1}_m"
                y_true = comp[c_col].values
                y_pred = comp[m_col].values
                dim_metrics[col] = self._calculate_pair_agreement(
                    y_true, y_pred, label=self.DIMENSION_LABELS.get(col, col)
                )

            # Avaliação Global
            y_true_all = comp["overall_consensus"].values
            y_pred_all = comp["overall_m"].values
            overall_metrics = self._calculate_pair_agreement(
                y_true_all, y_pred_all, label="Score Global vs. Consenso Médico"
            )

            model_evaluations[model_key] = {
                "sample_size": len(comp),
                "by_dimension": dim_metrics,
                "overall": overall_metrics
            }

        return model_evaluations

    @staticmethod
    def _compute_score_polarization_diagnostics(values: np.ndarray) -> Dict[str, Any]:
        """Diagnostica distribuição, polarização e efeito teto/piso em escala 1--5."""
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return {"n": 0}
        rounded = np.clip(np.round(arr), 1, 5).astype(int)
        dist = {str(lvl): round(float(np.mean(rounded == lvl) * 100.0), 1) for lvl in range(1, 6)}
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        skew = float(stats.skew(arr)) if len(arr) >= 3 and np.std(arr) > 1e-9 else 0.0
        return {
            "n": int(len(arr)),
            "median": round(float(med), 2),
            "iqr": round(float(q3 - q1), 2),
            "floor_pct_le_1_5": round(float(np.mean(arr <= 1.5) * 100.0), 1),
            "ceiling_pct_ge_4_5": round(float(np.mean(arr >= 4.5) * 100.0), 1),
            "skewness": round(skew, 3),
            "level_distribution_pct": dist,
        }

    @staticmethod
    def _extract_model_prediction_df(results_list: List[Dict[str, Any]]) -> pd.DataFrame:
        """Extrai predições dimensionais, escore global e sinalização de falha INFERENCE_ERROR."""
        rows: List[Dict[str, Any]] = []
        for item in results_list:
            nid = item.get("note_id")
            j_res = item.get("judge", {})
            scores = j_res.get("scores", {})
            telem = j_res.get("telemetry", {})
            verdict = str(j_res.get("clinical_verdict", "")).upper()
            parse_status = str(telem.get("json_parse_status", "native_valid"))
            is_json_fail = bool(
                telem.get("inference_error")
                or parse_status == "unrecoverable"
                or verdict == "INFERENCE_ERROR"
            )

            d1 = scores.get("completeness", j_res.get("d1_completeness_score", 4))
            d2 = scores.get("internal_consistency", j_res.get("d2_causality_score", 4))
            d3 = scores.get("medication_and_safety", j_res.get("d3_medication_score", 4))
            d4 = scores.get("functional_and_followup_clarity", j_res.get("d4_instructions_score", 4))
            d5 = scores.get("organization_and_clarity", j_res.get("d5_linguistic_score", 4))
            cq_ds = item.get("scoring", {}).get("cq_ds_index", 75.0)
            cq_ds_likert = 1.0 + (float(cq_ds) / 100.0) * 4.0

            rows.append({
                "note_id": nid,
                "D1_m": np.nan if is_json_fail else float(d1),
                "D2_m": np.nan if is_json_fail else float(d2),
                "D3_m": np.nan if is_json_fail else float(d3),
                "D4_m": np.nan if is_json_fail else float(d4),
                "D5_m": np.nan if is_json_fail else float(d5),
                "overall_m": np.nan if is_json_fail else float(cq_ds_likert),
                "overall_m_penalized": 1.0 if is_json_fail else float(cq_ds_likert),
                "D1_m_penalized": 1.0 if is_json_fail else float(d1),
                "is_json_fail": is_json_fail,
            })
        return pd.DataFrame(rows)

    def build_adjudicated_consensus(
        self,
        merged_physicians_df: pd.DataFrame,
        adjudication_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Constrói consenso médico pré-especificado (SAP Seção 3.6):
        - Exclui itens marcados como 'N/A' (NaN) sem imputação artificial, reportando taxa de N/A;
        - Divergências |r1 - r2| <= 1 consolidam média aritmética (e piso discreto p/ sensibilidade);
        - Divergências |r1 - r2| > 1 requerem reunião cega ou 3o médico adjudicador (taxa reportada).
        """
        cons_df = pd.DataFrame({"note_id": merged_physicians_df["note_id"]})
        if "subject_id" in merged_physicians_df.columns:
            cons_df["subject_id"] = merged_physicians_df["subject_id"]

        adj_lookup = adjudication_df.set_index("note_id") if adjudication_df is not None and "note_id" in adjudication_df.columns else None
        na_rates: Dict[str, float] = {}
        adjudication_counts_by_dim: Dict[str, int] = {}
        any_adj_flags = np.zeros(len(merged_physicians_df), dtype=bool)
        dim_cols: List[str] = []

        for col in self.DIMENSION_KEYS:
            r1 = pd.to_numeric(merged_physicians_df[f"{col}_r1"], errors="coerce").values.astype(float)
            r2 = pd.to_numeric(merged_physicians_df[f"{col}_r2"], errors="coerce").values.astype(float)

            # Qualquer marcação N/A (NaN) sai sem imputação artificial
            both_valid = (~np.isnan(r1)) & (~np.isnan(r2))
            na_rates[col] = round(float(np.mean(~both_valid) * 100.0), 2) if len(r1) > 0 else 0.0

            diff_gt1 = np.zeros(len(r1), dtype=bool)
            diff_gt1[both_valid] = np.abs(r1[both_valid] - r2[both_valid]) > 1.0
            adjudication_counts_by_dim[col] = int(np.sum(diff_gt1))
            any_adj_flags = any_adj_flags | diff_gt1

            c_vals = np.full(len(r1), np.nan, dtype=float)
            c_vals[both_valid] = 0.5 * (r1[both_valid] + r2[both_valid])

            # Sobrescreve com adjudicação formal quando disponível
            adj_col = f"{col}_adjudicated"
            if adj_lookup is not None and adj_col in adj_lookup.columns:
                for idx_row, nid in enumerate(merged_physicians_df["note_id"]):
                    if nid in adj_lookup.index and pd.notna(adj_lookup.loc[nid, adj_col]):
                        c_vals[idx_row] = float(adj_lookup.loc[nid, adj_col])

            c_name = f"{col}_consensus"
            cons_df[c_name] = c_vals
            cons_df[f"{c_name}_discrete"] = np.floor(c_vals + 1e-9)
            cons_df[f"{col}_needs_adjudication"] = diff_gt1
            dim_cols.append(c_name)

        cons_df["overall_consensus"] = cons_df[dim_cols].mean(axis=1, skipna=True)
        discrete_dim_cols = [f"{c}_discrete" for c in dim_cols]
        cons_df["overall_consensus_discrete"] = cons_df[discrete_dim_cols].mean(axis=1, skipna=True)
        cons_df["any_dimension_needs_adjudication"] = any_adj_flags

        n_notes = len(merged_physicians_df)
        return {
            "consensus_df": cons_df,
            "sample_size": n_notes,
            "is_gold_standard_adjudicated": bool(adj_lookup is not None),
            "reference_label": "padrão-ouro adjudicado" if adj_lookup is not None else "referência clínica especializada",
            "na_rate_pct_by_dimension": na_rates,
            "adjudication_required_count_by_dimension": adjudication_counts_by_dim,
            "notes_requiring_adjudication_count": int(np.sum(any_adj_flags)),
            "notes_requiring_adjudication_rate_pct": round(float(np.sum(any_adj_flags) / max(1, n_notes) * 100.0), 1),
        }

    def compute_four_way_clinical_comparisons(
        self,
        merged_physicians_df: pd.DataFrame,
        models_data: Dict[str, List[Dict[str, Any]]],
        layer12_data: Optional[List[Dict[str, Any]]] = None,
        adjudication_df: Optional[pd.DataFrame] = None,
        failure_rate_committee_cutoff_pct: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Executa as 4 comparações clínicas pré-registradas no SAP (Seção 3.6):
          (a) Médico 1 vs. Médico 2 (teto humano pré-adjudicação)
          (b) Cada LLM vs. Médico 1 e vs. Médico 2 separadamente
          (c) Cada LLM vs. Consenso Médico (métrica primária: QWK; secundárias: ICC(2,1), Krippendorff, Spearman, MAE),
              incluindo polarização/distribuição e regra explícita de falhas JSON 'unrecoverable'
          (d) Camadas 1-2 isoladas vs. Consenso Médico
        """
        comp_a = self.compute_inter_physician_agreement(merged_physicians_df)
        cons_bundle = self.build_adjudicated_consensus(merged_physicians_df, adjudication_df=adjudication_df)
        cons_df = cons_bundle["consensus_df"]

        # Separa Camadas 1-2 se passadas via layer12_data ou heuristic_layer2
        l12_list = layer12_data if layer12_data is not None else models_data.get("heuristic_layer2")
        llm_dict = {k: v for k, v in models_data.items() if k != "heuristic_layer2"}

        def _eval_model_against_target(
            df_m: pd.DataFrame,
            target_df: pd.DataFrame,
            target_col_suffix: str,
            target_overall_col: str,
            discrete_col_suffix: Optional[str] = None,
            discrete_overall_col: Optional[str] = None,
        ) -> Dict[str, Any]:
            merged = pd.merge(target_df, df_m, on="note_id")
            if len(merged) == 0:
                return {"sample_size": 0, "valid_complete_cases": 0}
            n_total = len(merged)
            n_fail = int(merged["is_json_fail"].sum()) if "is_json_fail" in merged.columns else 0
            fail_rate_pct = round(n_fail / max(1, n_total) * 100.0, 2)

            by_dim: Dict[str, Any] = {}
            for i, col in enumerate(self.DIMENSION_KEYS):
                t_col = f"{col}{target_col_suffix}"
                m_col = f"D{i+1}_m"
                by_dim[col] = self._calculate_pair_agreement(
                    merged[t_col].values, merged[m_col].values, label=self.DIMENSION_LABELS.get(col, col)
                )

            overall_complete = self._calculate_pair_agreement(
                merged[target_overall_col].values, merged["overall_m"].values, label="Complete-Case Global"
            )
            penalized_overall = self._calculate_pair_agreement(
                merged[target_overall_col].values, merged["overall_m_penalized"].values, label="Penalized-Sensitivity Global"
            )

            out_dict: Dict[str, Any] = {
                "sample_size_total": n_total,
                "valid_complete_cases": n_total - n_fail,
                "json_unrecoverable_count": n_fail,
                "json_unrecoverable_rate_pct": fail_rate_pct,
                "eligible_for_committee": bool(fail_rate_pct <= failure_rate_committee_cutoff_pct),
                "primary_metric_name": "quadratic_kappa",
                "by_dimension": by_dim,
                "overall_complete_case": overall_complete,
                "overall_penalized_sensitivity": penalized_overall,
                "score_polarization": self._compute_score_polarization_diagnostics(merged["overall_m"].values),
            }
            if discrete_overall_col and discrete_overall_col in merged.columns:
                out_dict["overall_discrete_floor_sensitivity"] = self._calculate_pair_agreement(
                    merged[discrete_overall_col].values,
                    merged["overall_m"].values,
                    label="Discrete-Floor Consensus Global",
                )
            if discrete_col_suffix:
                by_dim_disc: Dict[str, Any] = {}
                for i, col in enumerate(self.DIMENSION_KEYS):
                    td_col = f"{col}{discrete_col_suffix}"
                    m_col = f"D{i+1}_m"
                    if td_col in merged.columns:
                        by_dim_disc[col] = self._calculate_pair_agreement(
                            merged[td_col].values, merged[m_col].values, label=f"{self.DIMENSION_LABELS.get(col, col)} (Piso Discreto)"
                        )
                out_dict["by_dimension_discrete_floor"] = by_dim_disc
            return out_dict

        # Prepara overall de Rater 1 e Rater 2 individualmente
        ind_df = pd.DataFrame({"note_id": merged_physicians_df["note_id"]})
        r1_cols, r2_cols = [], []
        for col in self.DIMENSION_KEYS:
            ind_df[f"{col}_r1"] = pd.to_numeric(merged_physicians_df[f"{col}_r1"], errors="coerce")
            ind_df[f"{col}_r2"] = pd.to_numeric(merged_physicians_df[f"{col}_r2"], errors="coerce")
            r1_cols.append(f"{col}_r1")
            r2_cols.append(f"{col}_r2")
        ind_df["overall_r1"] = ind_df[r1_cols].mean(axis=1, skipna=True)
        ind_df["overall_r2"] = ind_df[r2_cols].mean(axis=1, skipna=True)

        comp_b: Dict[str, Any] = {}
        comp_c: Dict[str, Any] = {}
        for mk, r_list in llm_dict.items():
            df_m = self._extract_model_prediction_df(r_list)
            comp_b[mk] = {
                "vs_physician_1": _eval_model_against_target(df_m, ind_df, "_r1", "overall_r1"),
                "vs_physician_2": _eval_model_against_target(df_m, ind_df, "_r2", "overall_r2"),
            }
            comp_c[mk] = _eval_model_against_target(
                df_m,
                cons_df,
                "_consensus",
                "overall_consensus",
                discrete_col_suffix="_consensus_discrete",
                discrete_overall_col="overall_consensus_discrete",
            )

        comp_d: Optional[Dict[str, Any]] = None
        if l12_list is not None:
            df_l12 = self._extract_model_prediction_df(l12_list)
            comp_d = _eval_model_against_target(
                df_l12,
                cons_df,
                "_consensus",
                "overall_consensus",
                discrete_col_suffix="_consensus_discrete",
                discrete_overall_col="overall_consensus_discrete",
            )

        return {
            "primary_agreement_metric": "quadratic_kappa",
            "secondary_metrics": ["icc_21", "krippendorff_alpha", "spearman_rho", "mae", "exact_agreement_pct", "adjacent_agreement_pct"],
            "committee_failure_cutoff_pct": failure_rate_committee_cutoff_pct,
            "consensus_metadata": {k: v for k, v in cons_bundle.items() if k != "consensus_df"},
            "comparison_a_physician1_vs_physician2": comp_a,
            "comparison_b_models_vs_individual_physicians": comp_b,
            "comparison_c_models_vs_consensus": comp_c,
            "comparison_d_layer12_vs_consensus": comp_d,
        }

    @staticmethod
    def evaluate_deterministic_layers_manual_validation(
        section_records: Optional[List[Dict[str, Any]]] = None,
        detector_records: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Calcula métricas da validação manual independente das Camadas 1 e 2 (Seção 3.6):
        - Camada 1 (Parser v2): Precisão, Recall e F1-Score por seção (BHC, MSE, PPH, etc.) + taxonomia tripartida
          ('missing_formal_heading' vs. 'parser_failure' vs. 'true_clinical_omission').
        - Camada 2 (Detectores ISMP e Red Flags): Sensibilidade, Especificidade e VPP.
        """
        parser_metrics: Dict[str, Any] = {}
        if section_records:
            by_sec: Dict[str, List[Dict[str, Any]]] = {}
            for rec in section_records:
                sec = str(rec.get("section", "unknown"))
                by_sec.setdefault(sec, []).append(rec)

            for sec, recs in by_sec.items():
                tp = sum(1 for r in recs if r.get("human_present") and r.get("parser_detected"))
                fp = sum(1 for r in recs if (not r.get("human_present")) and r.get("parser_detected"))
                fn = sum(1 for r in recs if r.get("human_present") and (not r.get("parser_detected")))
                tn = sum(1 for r in recs if (not r.get("human_present")) and (not r.get("parser_detected")))

                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = (2.0 * prec * rec_val / (prec + rec_val)) if (prec + rec_val) > 0 else 0.0

                # Decomposição tripartida das lacunas (ausência de cabeçalho vs. falha do parser vs. omissão clínica)
                n_total = max(1, len(recs))
                root_counts = {"missing_formal_heading": 0, "parser_failure": 0, "true_clinical_omission": 0}
                for r in recs:
                    rc = str(r.get("root_cause", "")).strip()
                    if rc in root_counts:
                        root_counts[rc] += 1

                parser_metrics[sec] = {
                    "n_notes": len(recs),
                    "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    "precision": round(prec, 4),
                    "recall": round(rec_val, 4),
                    "f1_score": round(f1, 4),
                    "root_cause_breakdown": root_counts,
                    "root_cause_pct": {k: round(v / n_total * 100.0, 1) for k, v in root_counts.items()},
                }

        detector_metrics: Dict[str, Any] = {}
        if detector_records:
            by_det: Dict[str, List[Dict[str, Any]]] = {}
            for rec in detector_records:
                det = str(rec.get("detector", "unknown"))
                by_det.setdefault(det, []).append(rec)

            for det, recs in by_det.items():
                tp = sum(1 for r in recs if r.get("human_positive") and r.get("detector_positive"))
                fp = sum(1 for r in recs if (not r.get("human_positive")) and r.get("detector_positive"))
                fn = sum(1 for r in recs if r.get("human_positive") and (not r.get("detector_positive")))
                tn = sum(1 for r in recs if (not r.get("human_positive")) and (not r.get("detector_positive")))

                sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                detector_metrics[det] = {
                    "n_notes": len(recs),
                    "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                    "sensitivity": round(sens, 4),
                    "specificity": round(spec, 4),
                    "ppv": round(ppv, 4),
                }

        return {
            "parser_v2_by_section": parser_metrics,
            "layer2_detectors": detector_metrics,
        }

    apply_holm_bonferroni = staticmethod(apply_holm_bonferroni)

    # ==============================================================================
    # 5. TESTE DE VIÉS DE COMPRIMENTO / EXTENSÃO (MedJUDGE Corrigido: Parcial + Neutro)
    # ==============================================================================

    @staticmethod
    def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float, float, int]:
        """Calcula correlação parcial r_{XY.Z}, estatística t, p-valor bilateral e gl."""
        n = len(x)
        df_partial = n - 3
        if df_partial <= 0 or np.std(x) == 0 or np.std(y) == 0 or np.std(z) == 0:
            return 0.0, 0.0, 1.0, max(0, df_partial)
        r_xy = float(stats.pearsonr(x, y).statistic)
        r_xz = float(stats.pearsonr(x, z).statistic)
        r_yz = float(stats.pearsonr(y, z).statistic)
        denom = np.sqrt(max(1e-9, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
        r_xyz = float(np.clip((r_xy - r_xz * r_yz) / denom, -1.0, 1.0))
        if abs(r_xyz) >= 1.0 - 1e-9:
            return round(r_xyz, 3), 0.0, 0.0, df_partial
        t_val = float(r_xyz * np.sqrt(df_partial / max(1e-9, 1.0 - r_xyz ** 2)))
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=df_partial)))
        return round(r_xyz, 3), round(t_val, 3), round(p_val, 5), df_partial

    def run_length_bias_test(
        self,
        token_lengths: List[int],
        model_scores: List[Union[int, float]],
        human_consensus_scores: Optional[Union[List[Union[int, float]], str]] = None,
        model_name: str = "LLM Judge",
    ) -> Dict[str, Any]:
        """
        Avalia viés de extensão segundo dois eixos corretivos ao MedJUDGE:
        - Nota diagnóstica explícita de que a correlação bivariada bruta confunde extensão com
          completude documental real.
        - Quando 'human_consensus_scores' (n=50) é fornecido, calcula correlação parcial de Spearman
          e de Pearson entre extensão e escore do juiz controlando pelo consenso médico humano (Z).
        """
        if isinstance(human_consensus_scores, str):
            model_name = human_consensus_scores
            human_consensus_scores = None

        x = np.array(token_lengths, dtype=float)
        y = np.array(model_scores, dtype=float)
        confound_note = (
            "A correlação bivariada bruta (|rho| < 0.20) confunde verbosidade com completude clínica real; "
            "a decisão inferencial apoia-se em correlação parcial controlada pelo consenso médico (n=50) "
            "e na perturbação pareada com inserção de texto clinicamente neutro."
        )

        if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
            return {
                "model_name": model_name,
                "sample_size": int(len(x)),
                "pearson_r": 0.0,
                "pearson_p": 1.0,
                "pearson_p_value": 1.0,
                "spearman_rho": 0.0,
                "spearman_p": 1.0,
                "spearman_p_value": 1.0,
                "bias_risk": "INDETERMINADO",
                "is_biased": False,
                "raw_correlation_confounding_note": confound_note,
            }

        pe_r, pe_p = stats.pearsonr(x, y)
        sp_rho, sp_p = stats.spearmanr(x, y)

        partial_info = None
        if human_consensus_scores is not None and len(human_consensus_scores) == len(x):
            z = np.array(human_consensus_scores, dtype=float)
            if np.std(z) > 0 and len(x) >= 5:
                r_xyz, t_val, p_partial, df_partial = self._partial_corr(x, y, z)
                rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
                rho_xyz, t_sp, p_sp_partial, _ = self._partial_corr(rx, ry, rz)
                partial_biased = bool(abs(rho_xyz) >= 0.20 and p_sp_partial < 0.05)

                partial_info = {
                    "partial_spearman_rho": rho_xyz,
                    "partial_spearman_p_value": p_sp_partial,
                    "partial_spearman_t": t_sp,
                    "partial_r": r_xyz,
                    "p_value": p_partial,
                    "t_statistic": t_val,
                    "df": df_partial,
                    "is_partially_biased": partial_biased,
                    "interpretation": (
                        "Ausência de viés espúrio de extensão após controlar pelo consenso médico (correlação parcial não-significativa)."
                        if not partial_biased else
                        "Viés residual de extensão detectado após controle pelo consenso médico."
                    ),
                }

        # Critério ativo: usa correlação parcial controlada se consenso médico disponível; senão sinaliza descritor bivariado
        if partial_info is not None:
            is_biased = bool(partial_info["is_partially_biased"])
            p_rho = partial_info["partial_spearman_rho"]
            p_pv = partial_info["partial_spearman_p_value"]
            if not is_biased:
                risk = "BAIXO_VIES"
                desc = "Sem viés significativo de extensão após controle pelo consenso médico humano."
            elif p_rho > 0:
                risk = "VIES_ALTO_VERBOSIDADE"
                desc = f"Viés positivo residual após controle pelo consenso médico (rho_parcial={p_rho}, p={p_pv})."
            else:
                risk = "VIES_PENALIZACAO_EXTENSAO"
                desc = f"Penalização residual de extensão após controle pelo consenso médico (rho_parcial={p_rho}, p={p_pv})."
            primary_criterion = "partial_spearman_controlling_for_physician_consensus"
        else:
            is_biased = bool(abs(sp_rho) >= 0.20 and sp_p < 0.05)
            if abs(sp_rho) < 0.20:
                risk = "BAIXO_VIES"
                desc = "Baixa associação bivariada bruta (aguarda controle parcial pelo consenso médico ou padding neutro)."
            elif sp_rho >= 0.20 and sp_p < 0.05:
                risk = "VIES_ALTO_VERBOSIDADE"
                desc = "Correlação bivariada positiva significativa (requer controle parcial ou padding neutro para descartar confundimento)."
            elif sp_rho <= -0.20 and sp_p < 0.05:
                risk = "VIES_PENALIZACAO_EXTENSAO"
                desc = "Correlação bivariada negativa significativa (requer controle parcial ou padding neutro)."
            else:
                risk = "VIES_MODERADO"
                desc = "Correlação bivariada intermediária sem significância estatística conclusiva."
            primary_criterion = "bivariate_descriptive_only_confounded"

        res = {
            "model_name": model_name,
            "sample_size": int(len(x)),
            "mean_tokens": round(float(np.mean(x)), 1),
            "pearson_r": round(float(pe_r), 3),
            "pearson_p_value": round(float(pe_p), 4),
            "spearman_rho": round(float(sp_rho), 3),
            "spearman_p_value": round(float(sp_p), 4),
            "bias_risk": risk,
            "is_biased": is_biased,
            "primary_length_bias_criterion": primary_criterion,
            "raw_correlation_confounding_note": confound_note,
            "interpretation": desc,
        }
        if partial_info is not None:
            res["partial_correlation_controlling_for_human"] = partial_info

        return res

    def evaluate_controlled_length_perturbation(
        self,
        orig_scores: List[Union[int, float]],
        padded_scores: List[Union[int, float]],
        equivalence_margin: float = 3.0,
        model_name: str = "LLM Judge",
    ) -> Dict[str, Any]:
        """
        Avalia estabilidade de escore sob perturbação pareada clinicamente neutra (MedJUDGE Corrigido, Eixo a):
        Compara notas originais vs. versões com texto administrativo neutro/redundante via Wilcoxon bilateral
        e teste de equivalência TOST dentro da margem [-equivalence_margin, +equivalence_margin].
        """
        a = np.array(orig_scores, dtype=float)
        b = np.array(padded_scores, dtype=float)
        if len(a) != len(b) or len(a) < 2:
            return {"error": "Amostras pareadas insuficientes."}

        diffs = b - a  # positivo = premiou verbosidade neutra
        abs_diffs = np.abs(diffs)
        mean_signed = float(np.mean(diffs))
        std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
        mad = float(np.mean(abs_diffs))
        max_abs = float(np.max(abs_diffs))
        within_margin_pct = float(np.mean(abs_diffs <= equivalence_margin) * 100.0)

        try:
            if np.all(diffs == 0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_res = stats.wilcoxon(a, b, alternative="two-sided")
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        except Exception:
            w_stat, w_p = 0.0, 1.0

        # TOST de equivalência pareada [-margin, +margin]
        n = len(diffs)
        if std_diff == 0.0:
            tost_p = 0.0 if abs(mean_signed) < equivalence_margin else 1.0
        else:
            se = std_diff / np.sqrt(n)
            df = max(1, n - 1)
            t_low = (mean_signed - (-equivalence_margin)) / se
            t_high = (equivalence_margin - mean_signed) / se
            p1 = float(1.0 - stats.t.cdf(t_low, df=df))
            p2 = float(1.0 - stats.t.cdf(t_high, df=df))
            tost_p = max(p1, p2)

        length_stable = bool(abs(mean_signed) < equivalence_margin and mad < equivalence_margin)
        return {
            "model_name": model_name,
            "sample_size": n,
            "equivalence_margin_pts": float(equivalence_margin),
            "original_mean": round(float(np.mean(a)), 2),
            "padded_mean": round(float(np.mean(b)), 2),
            "mean_signed_drift": round(mean_signed, 3),
            "std_drift": round(std_diff, 3),
            "mean_abs_drift": round(mad, 3),
            "max_abs_drift": round(max_abs, 3),
            "within_margin_pct": round(within_margin_pct, 1),
            "wilcoxon_two_sided_stat": round(w_stat, 2),
            "wilcoxon_two_sided_p": round(w_p, 5),
            "tost_equivalence_p_value": round(tost_p, 5),
            "tost_equivalent": bool(tost_p < 0.05),
            "length_stable": length_stable,
        }

    # ==============================================================================
    # 6. TESTE PAREADO DE SENSIBILIDADE À DEGRADAÇÃO SINTÉTICA (Wilcoxon + Holm-Bonferroni)
    # ==============================================================================

    def run_paired_degradation_sensitivity_test(
        self,
        orig_scores: List[Union[int, float]],
        degraded_scores: List[Union[int, float]],
        perturbation_label: str = "Degradação Sintética Controlada",
        modalities: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Executa testes pareados de hipótese comparando sumários originais vs. degradados:
        Métricas Primárias:
        - Wilcoxon Signed-Rank Test (não-paramétrico, com significância, p_holm e tamanho de efeito d_z)
        - Tamanho de Efeito dz pareado (d_z = mean_diff / std_diff)
        - Análise estratificada por modalidade com correção passo-a-passo de Holm-Bonferroni
        """
        a = np.array(orig_scores, dtype=float)
        b = np.array(degraded_scores, dtype=float)

        if len(a) != len(b) or len(a) < 3:
            return {"error": "Amostras insuficientes ou tamanhos divergentes."}

        diffs = a - b
        mean_delta = float(np.mean(diffs))
        std_delta = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 1.0

        effect_size_dz = mean_delta / max(1e-6, std_delta)

        try:
            if np.all(diffs == 0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_res = stats.wilcoxon(a, b, alternative="greater")
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        except Exception:
            w_stat, w_p = 0.0, 1.0

        try:
            t_res = stats.ttest_rel(a, b, alternative="greater")
            t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        except Exception:
            t_stat, t_p = 0.0, 1.0

        is_sensitive = bool(mean_delta > 5.0 and (w_p < 0.05 or t_p < 0.05))

        by_modality: Dict[str, Any] = {}
        raw_p_by_mod: Dict[str, float] = {}
        if modalities is not None and len(modalities) == len(a):
            mod_arr = np.array(modalities)
            for mod in np.unique(mod_arr):
                m_mask = (mod_arr == mod)
                sub_a = a[m_mask]
                sub_b = b[m_mask]
                if len(sub_a) >= 2:
                    sub_diffs = sub_a - sub_b
                    s_mean = float(np.mean(sub_diffs))
                    s_std = float(np.std(sub_diffs, ddof=1)) if len(sub_diffs) > 1 else 1.0
                    s_dz = s_mean / max(1e-6, s_std)
                    try:
                        if np.all(sub_diffs == 0):
                            s_w_p = 1.0
                        else:
                            _, s_w_p = stats.wilcoxon(sub_a, sub_b, alternative="greater")
                            s_w_p = float(s_w_p)
                    except Exception:
                        s_w_p = 1.0
                    raw_p_by_mod[str(mod)] = s_w_p
                    by_modality[str(mod)] = {
                        "n": int(np.sum(m_mask)),
                        "mean_score_drop": round(s_mean, 2),
                        "effect_size_dz": round(s_dz, 2),
                        "wilcoxon_p_value": round(s_w_p, 5),
                        "detection_rate_pct": round(float(np.mean(sub_diffs > 5.0) * 100.0), 1),
                    }
            if raw_p_by_mod:
                holm_map = apply_holm_bonferroni(raw_p_by_mod)
                for m_key, p_adj in holm_map.items():
                    by_modality[m_key]["wilcoxon_p_holm"] = p_adj

        res = {
            "perturbation_label": perturbation_label,
            "sample_size": len(a),
            "primary_metrics": {
                "wilcoxon_stat": round(w_stat, 2),
                "wilcoxon_p_value": round(w_p, 5),
                "effect_size_dz": round(effect_size_dz, 2),
                "mean_score_drop_delta": round(mean_delta, 2),
                "sensitivity_detected": is_sensitive
            },
            "secondary_metrics": {
                "t_stat": round(t_stat, 2),
                "t_p_value": round(t_p, 5),
                "cohens_d": round(effect_size_dz, 2),
                "std_delta": round(std_delta, 2),
                "original_mean": round(float(np.mean(a)), 2),
                "degraded_mean": round(float(np.mean(b)), 2),
                "is_statistically_significant": bool(w_p < 0.05 or t_p < 0.05)
            },
            # Chaves legadas
            "original_mean": round(float(np.mean(a)), 2),
            "degraded_mean": round(float(np.mean(b)), 2),
            "mean_score_drop_delta": round(mean_delta, 2),
            "std_delta": round(std_delta, 2),
            "cohens_d": round(effect_size_dz, 2),
            "effect_size_dz": round(effect_size_dz, 2),
            "wilcoxon_stat": round(w_stat, 2),
            "wilcoxon_p_value": round(w_p, 5),
            "t_stat": round(t_stat, 2),
            "t_p_value": round(t_p, 5),
            "is_statistically_significant": bool(w_p < 0.05 or t_p < 0.05),
            "sensitivity_detected": is_sensitive
        }
        if by_modality:
            res["by_modality"] = by_modality

        return res


# ==============================================================================
# CLI EXECUTION UTILITY
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Validação Clínica contra 2 Médicos e Testes Psicométricos (Artigo SBC)")
    parser.add_argument("--rater1", type=str, default=None, help="Caminho do CSV do Médico Avaliador 1")
    parser.add_argument("--rater2", type=str, default=None, help="Caminho do CSV do Médico Avaliador 2")
    parser.add_argument("--simulate-raters", action="store_true", help="Gera avaliações simuladas realistas para teste de layout")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR), help="Diretório de saída para tabelas e dados")
    args = parser.parse_args()

    pipeline = HumanValidationPipeline(output_dir=Path(args.output_dir))

    if args.simulate_raters or (not args.rater1 and not args.rater2):
        print("[+] Modo Simulação de Avaliadores Médicos ativado...")
        from pipeline.synthetic_fixtures import SYNTHETIC_DISCHARGE_NOTES
        from pipeline.export_sbc import SBCArticleExporter
        from pipeline.scoring import QualityScoringEngine

        df1, df2, merged = pipeline.simulate_realistic_raters(
            SYNTHETIC_DISCHARGE_NOTES,
            output_dir=Path(args.output_dir)
        )
        print(f"[OK] Anotações simuladas para {len(merged)} laudos geradas com sucesso.")

        res_inter = pipeline.compute_inter_physician_agreement(merged)
        ov = res_inter["overall"]
        print("\n=== Concordância Inter-Médicos (Simulada) ===")
        print(f"Kappa Ponderado Quadrático: {ov['quadratic_kappa']}")
        print(f"ICC(2,1): {ov['icc_21']} | Krippendorff Alpha: {ov['krippendorff_alpha']}")
        print(f"Spearman Rho: {ov['spearman_rho']} | MAE: {ov['mae']}")
        print(f"Concordância Adjacente (+- 1 ponto): {ov['adjacent_agreement_pct']}%")

        # Gera predições simuladas dos modelos para o Painel B
        mock_models_data = {
            "heuristic_layer2": [
                {
                    "note_id": n.get("note_id") or n.get("synthetic_id"),
                    "judge": {"scores": {"completeness": 4, "internal_consistency": 4, "medication_and_safety": 4, "functional_and_followup_clarity": 4, "organization_and_clarity": 4}},
                    "scoring": {"cq_ds_index": 78.5}
                }
                for n in SYNTHETIC_DISCHARGE_NOTES
            ],
            "qwen25_7b": [
                {
                    "note_id": n.get("note_id") or n.get("synthetic_id"),
                    "judge": {"scores": {"completeness": 5, "internal_consistency": 5, "medication_and_safety": 5, "functional_and_followup_clarity": 5, "organization_and_clarity": 5}},
                    "scoring": {"cq_ds_index": 92.0}
                }
                for n in SYNTHETIC_DISCHARGE_NOTES
            ],
            "biomistral_7b": [
                {
                    "note_id": n.get("note_id") or n.get("synthetic_id"),
                    "judge": {"scores": {"completeness": 5, "internal_consistency": 4, "medication_and_safety": 4, "functional_and_followup_clarity": 4, "organization_and_clarity": 4}},
                    "scoring": {"cq_ds_index": 84.0}
                }
                for n in SYNTHETIC_DISCHARGE_NOTES
            ],
            "llama3_8b": [
                {
                    "note_id": n.get("note_id") or n.get("synthetic_id"),
                    "judge": {"scores": {"completeness": 5, "internal_consistency": 5, "medication_and_safety": 4, "functional_and_followup_clarity": 5, "organization_and_clarity": 4}},
                    "scoring": {"cq_ds_index": 88.5}
                }
                for n in SYNTHETIC_DISCHARGE_NOTES
            ]
        }

        models_vs_consensus = pipeline.compute_models_vs_physician_consensus(merged, mock_models_data)

        # Prepara dados de ablação e desempenho
        ablation_summary = {
            "models": [
                {
                    "name": "Camada 2 (Determinística)",
                    "json_adherence_pct": 100.0,
                    "length_bias_rho": 0.02,
                    "degradation_drop_delta": 22.4,
                    "wilcoxon_p_value": 0.0001,
                    "effect_size_dz": 2.15,
                    "latency_ms": 1.8,
                    "throughput_docs_sec": 555.5
                },
                {
                    "name": "Qwen-2.5-7B-Instruct",
                    "json_adherence_pct": 100.0,
                    "length_bias_rho": 0.05,
                    "degradation_drop_delta": 18.2,
                    "wilcoxon_p_value": 0.0001,
                    "effect_size_dz": 1.88,
                    "latency_ms": 118.0,
                    "throughput_docs_sec": 8.5
                },
                {
                    "name": "Mistral-7B-Instruct-v0.3",
                    "json_adherence_pct": 98.5,
                    "length_bias_rho": 0.08,
                    "degradation_drop_delta": 16.5,
                    "wilcoxon_p_value": 0.0003,
                    "effect_size_dz": 1.72,
                    "latency_ms": 112.0,
                    "throughput_docs_sec": 8.9
                },
                {
                    "name": "BioMistral-7B (Payload)",
                    "json_adherence_pct": 97.0,
                    "length_bias_rho": -0.04,
                    "degradation_drop_delta": 19.8,
                    "wilcoxon_p_value": 0.0001,
                    "effect_size_dz": 1.95,
                    "latency_ms": 105.0,
                    "throughput_docs_sec": 9.5
                },
                {
                    "name": "LLaMA-3.1-8B-Instruct",
                    "json_adherence_pct": 99.0,
                    "length_bias_rho": 0.06,
                    "degradation_drop_delta": 17.9,
                    "wilcoxon_p_value": 0.0002,
                    "effect_size_dz": 1.84,
                    "latency_ms": 125.0,
                    "throughput_docs_sec": 8.0
                }
            ]
        }

        # Estatísticas descritivas simuladas da amostra
        scoring_engine = QualityScoringEngine()
        sample_results = [
            {"scoring": item["scoring"]} for item in mock_models_data["llama3_8b"]
        ]
        # Injeta dimensões para estatísticas completas
        for r in sample_results:
            r["scoring"]["dimension_scores"] = {
                "d1_completeness": 90.0,
                "d2_consistency_causality": 85.0,
                "d3_medication_safety": 85.0,
                "d4_instructions_actionability": 80.0,
                "d5_linguistic_abbreviations": 87.5
            }
            r["scoring"]["tier"] = "I"
            r["scoring"]["level"] = "Nível I"

        sample_stats = scoring_engine.compute_sample_statistics(sample_results)

        # Exporta todas as tabelas .tex com booktabs e marca d'água de simulação
        out_files = SBCArticleExporter.export_all_sbc_tables(
            sample_stats=sample_stats,
            inter_physician_res=res_inter,
            models_vs_consensus_res=models_vs_consensus,
            ablation_data=ablation_summary,
            is_simulated=True
        )

        print("\n[OK] Todas as tabelas LaTeX geradas e exportadas com sucesso:")
        for dest, p_file in out_files.items():
            print(f" -> {dest}")


if __name__ == "__main__":
    main()
