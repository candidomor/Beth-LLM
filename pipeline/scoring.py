"""
pipeline/scoring.py
Camada 4 da Pipeline: Motor de Agregação Estatística, Cálculo do Índice Composto Experimental
Proposto CQ-DS (Clinical Quality Discharge Summary), Trava Não-Compensatória de Segurança e
Análise de Sensibilidade A Priori.

FORMALIZAÇÃO MATEMÁTICA REVISADA (6 DIMENSÕES DO JUIZ -> 5 DIMENSÕES CQ-DS):
Para cada sumário i e modelo m, o índice experimental proposto CQ-DS (0 a 100) é:
    CQ-DS_i^(m) = 100 * sum_{k=1}^5 w_k * S_tilde_k^(m)
com pesos clínicos fixos a priori w = (0.20, 0.25, 0.25, 0.15, 0.15) (sum = 1.0)
e escores normalizados do juiz J_tilde_k = (J_k - 1.0) / 4.0 in [0, 1]:

    - D1 (Completude Estrutural, w1 = 0.20):
        S_tilde_1 = 0.5 * (M_1 / 100.0) + 0.5 * J_tilde_1,   M_1 = completeness_score_pct
    - D2 (Consistência Clínica e Nexo Causal, w2 = 0.25):
        J_2 = (J_cons + J_coer) / 2.0
        S_tilde_2 = max(0.0, J_tilde_2 - Delta_inc)
        onde Delta_inc = min(0.50, 0.25 * n_crit + 0.10 * n_maj) conta apenas
        achados únicos deduplicados (contradições NLI determinísticas confirmadas +
        achados do juiz literalmente ancorados com evidence_grounded=True).
    - D3 (Segurança Farmacológica, Posologia e Siglas ISMP, w3 = 0.25):
        M_3 = max(0.0, posology_score - Delta_ismp),   Delta_ismp = max(0.0, 100.0 - abbr_score)
        S_tilde_3 = 0.5 * (M_3 / 100.0) + 0.5 * J_tilde_3
    - D4 (Orientações de Alta, Funcionalidade e Alarmes, w4 = 0.15):
        S_tilde_4 = (0.70 * J_tilde_4 + 0.15 * a_rf * I_rf + 0.15 * a_func * I_func)
                    / (0.70 + 0.15 * a_rf + 0.15 * a_func)
        onde a_rf, a_func in {0, 1} indicam aplicabilidade clínica (evitando teto artificial).
    - D5 (Organização Textual, Redação Médica e Clareza, w5 = 0.15):
        S_tilde_5 = J_tilde_5   (FKGL e densidade de abreviações ficam como descritores exploratórios).

MODO INDIVIDUAL VS. COMITÊ/ENSEMBLE E TRAVA NÃO-COMPENSATÓRIA:
- No benchmark dos 5 modelos, o CQ-DS é computado individualmente por modelo.
- Em modo comitê (aggregate_committee_scores), cada dimensão é agregada pela MEDIANA entre
  os modelos válidos e CRITICAL_SAFETY_FLAG exige alerta determinístico confirmado OU consenso
  por quórum (>= 2 modelos independentes com achado CRITICAL literalmente ancorado).
- Quando CRITICAL_SAFETY_FLAG está ativo (S_3 < 40.0 ou achado crítico qualificado), o documento
  não pode receber Nível I ou II (rebaixamento compulsório para no máximo Nível III).
"""

import re
from typing import Dict, Any, List, Optional, Tuple, Union, Set
import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    QUALITY_DIMENSIONS,
    QUALITY_TIERS,
    QUALITY_LEVELS,
    DOCUMENTAL_QUALITY_DISCLAIMER,
    SAFETY_ALERT_STATUS_NO_CRITICAL,
    SAFETY_ALERT_STATUS_MAJOR_GAP,
    SAFETY_ALERT_STATUS_CRITICAL_FLAG,
)


def compute_bootstrap_ci(
    data: Union[List[float], np.ndarray],
    cluster_ids: Optional[Union[List[Any], np.ndarray]] = None,
    strata: Optional[Union[List[Any], np.ndarray]] = None,
    weights: Optional[Union[List[float], np.ndarray]] = None,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    random_seed: int = 42,
    method: str = "percentile",
) -> Tuple[float, float]:
    """
    Calcula o Intervalo de Confiança da Média (ponderada ou não ponderada) via Bootstrap.
    Suporta:
    - Cluster Bootstrap por paciente (subject_id) para respeitar dependência intra-sujeito;
    - Reamostragem estratificada por estrato (ex.: E1..E4);
    - Método 'percentile' ou 'bca' (Bias-Corrected and Accelerated com aceleração jackknife por cluster).
    """
    arr = np.asarray(data, dtype=float)
    valid_mask = ~np.isnan(arr)

    if weights is not None:
        w_arr = np.asarray(weights, dtype=float)
        valid_mask = valid_mask & (~np.isnan(w_arr)) & (w_arr >= 0.0)
    else:
        w_arr = np.ones_like(arr, dtype=float)

    if not np.any(valid_mask):
        return 0.0, 0.0

    arr = arr[valid_mask]
    w_arr = w_arr[valid_mask]
    c_arr = np.asarray(cluster_ids)[valid_mask] if cluster_ids is not None else np.arange(len(arr))
    s_arr = np.asarray(strata, dtype=str)[valid_mask] if strata is not None else np.array(["ALL"] * len(arr))

    if len(arr) == 1:
        val = round(float(arr[0]), 2)
        return val, val

    # Agrega observações por cluster preservando somas ponderadas S_c e pesos W_c (vetorização rápida p/ B=5000)
    cluster_order: Dict[Any, int] = {}
    cluster_S: List[float] = []
    cluster_W: List[float] = []
    cluster_stratum: List[str] = []

    for x_i, w_i, c_i, st_i in zip(arr, w_arr, c_arr, s_arr):
        if c_i not in cluster_order:
            cluster_order[c_i] = len(cluster_S)
            cluster_S.append(float(w_i * x_i))
            cluster_W.append(float(w_i))
            cluster_stratum.append(str(st_i))
        else:
            idx = cluster_order[c_i]
            cluster_S[idx] += float(w_i * x_i)
            cluster_W[idx] += float(w_i)

    S_vec = np.asarray(cluster_S, dtype=float)
    W_vec = np.asarray(cluster_W, dtype=float)
    n_clusters = len(S_vec)

    total_S = float(np.sum(S_vec))
    total_W = float(np.sum(W_vec))
    theta_hat = total_S / max(1e-12, total_W)

    if n_clusters < 2:
        val = round(float(theta_hat), 2)
        return val, val

    # Índices por estrato para Cluster Bootstrap estratificado
    stratum_to_idx: Dict[str, np.ndarray] = {}
    st_arr = np.asarray(cluster_stratum, dtype=str)
    for st_val in np.unique(st_arr):
        stratum_to_idx[st_val] = np.where(st_arr == st_val)[0]

    rng = np.random.RandomState(random_seed)
    boot_S = np.zeros(n_bootstraps, dtype=float)
    boot_W = np.zeros(n_bootstraps, dtype=float)

    for st_indices in stratum_to_idx.values():
        k_st = len(st_indices)
        picks = rng.randint(0, k_st, size=(n_bootstraps, k_st))
        sampled_cluster_idx = st_indices[picks]
        boot_S += np.sum(S_vec[sampled_cluster_idx], axis=1)
        boot_W += np.sum(W_vec[sampled_cluster_idx], axis=1)

    valid_w = boot_W > 1e-12
    if not np.any(valid_w):
        val = round(float(theta_hat), 2)
        return val, val
    boot_stats = boot_S[valid_w] / boot_W[valid_w]

    alpha = (1.0 - ci) / 2.0
    q_low, q_high = alpha, 1.0 - alpha

    if str(method).lower() == "bca" and n_clusters >= 3 and np.std(boot_stats) > 1e-12:
        try:
            b_len = len(boot_stats)
            prop_lt = float(np.mean(boot_stats < theta_hat))
            prop_lt = float(np.clip(prop_lt, 1.0 / (2.0 * b_len), 1.0 - 1.0 / (2.0 * b_len)))
            z0 = float(stats.norm.ppf(prop_lt))

            # Aceleração jackknife leave-one-cluster-out em O(C)
            jack_W = np.maximum(1e-12, total_W - W_vec)
            jack_thetas = (total_S - S_vec) / jack_W
            jack_mean = float(np.mean(jack_thetas))
            j_diff = jack_mean - jack_thetas
            denom = 6.0 * (float(np.sum(j_diff ** 2)) ** 1.5)
            acc = float(np.sum(j_diff ** 3) / denom) if denom > 1e-18 else 0.0

            z_lo = float(stats.norm.ppf(alpha))
            z_hi = float(stats.norm.ppf(1.0 - alpha))
            d_lo = 1.0 - acc * (z0 + z_lo)
            d_hi = 1.0 - acc * (z0 + z_hi)
            if abs(d_lo) > 1e-6 and abs(d_hi) > 1e-6:
                q_low = float(np.clip(stats.norm.cdf(z0 + (z0 + z_lo) / d_lo), 0.0, 1.0))
                q_high = float(np.clip(stats.norm.cdf(z0 + (z0 + z_hi) / d_hi), 0.0, 1.0))
                if q_low > q_high:
                    q_low, q_high = alpha, 1.0 - alpha
        except Exception:
            q_low, q_high = alpha, 1.0 - alpha

    lower = float(np.quantile(boot_stats, q_low))
    upper = float(np.quantile(boot_stats, q_high))
    return round(lower, 2), round(upper, 2)


class QualityScoringEngine:
    """Motor de cálculo e consolidação do índice composto experimental CQ-DS."""

    DEFAULT_WEIGHTS = {
        "d1_completeness": 0.20,
        "d2_consistency_causality": 0.25,
        "d3_medication_safety": 0.25,
        "d4_instructions_actionability": 0.15,
        "d5_linguistic_abbreviations": 0.15,
    }

    def __init__(self, dimensions_config: Dict[str, Any] = QUALITY_DIMENSIONS):
        self.dimensions = dimensions_config

    @staticmethod
    def _extract_dedup_grounded_findings(
        heuristic_res: Dict[str, Any],
        judge_res: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Extrai e deduplica achados críticos/maiores combinando sinais determinísticos da
        Camada 2 (NLI por regras e conflitos de alergia) com achados literalmente ancorados
        da Camada 3 (excluindo achados com evidence_grounded == False).
        """
        nli_info = heuristic_res.get("academic_metrics", {}).get("nli_consistency", {})
        nli_contradictions = nli_info.get("contradictions", []) or []
        allergy_warnings = heuristic_res.get("medication_reconciliation", {}).get("allergy_warnings", []) or []

        nli_drugs: Set[str] = set()
        nli_crit_count = 0
        for c in nli_contradictions:
            if not isinstance(c, dict):
                continue
            drug_tok = re.sub(r"[^a-z0-9]", "", str(c.get("drug", "")).lower().split()[0]) if c.get("drug") else ""
            dedup_id = drug_tok or f"nli_{nli_crit_count}"
            if dedup_id not in nli_drugs:
                nli_drugs.add(dedup_id)
                nli_crit_count += 1

        raw_inc = list(judge_res.get("inconsistencies", []) or [])
        raw_find = list(judge_res.get("findings", []) or [])

        seen_keys: Set[str] = set()
        grounded_llm_crit = 0
        grounded_llm_maj = 0
        grounded_d2_crit = 0
        grounded_d2_maj = 0
        ungrounded_discarded = 0

        for item in raw_inc + raw_find:
            if not isinstance(item, dict):
                continue
            if item.get("evidence_grounded", True) is False:
                ungrounded_discarded += 1
                continue

            sev = str(item.get("severity", "MINOR")).upper()
            crit = str(item.get("criterion", "")).strip().lower()
            ev = re.sub(r"\s+", " ", str(item.get("evidence", "")).strip().lower())
            desc = re.sub(r"\s+", " ", str(item.get("explanation", item.get("description", ""))).strip().lower())
            dedup_key = f"{sev}|{crit}|{ev[:80]}|{desc[:60]}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            # Evita dupla contagem de contradição NLI já contabilizada deterministicamente
            matches_nli_drug = any(d and (d in ev or d in desc) for d in nli_drugs)
            is_d2_or_unspecified = (not crit) or crit in {"internal_consistency", "clinical_coherence", "d2_consistency_causality"}

            if sev == "CRITICAL":
                grounded_llm_crit += 1
                if is_d2_or_unspecified and not matches_nli_drug:
                    grounded_d2_crit += 1
            elif sev == "MAJOR":
                grounded_llm_maj += 1
                if is_d2_or_unspecified:
                    grounded_d2_maj += 1

        total_d2_crit = nli_crit_count + grounded_d2_crit
        total_d2_maj = grounded_d2_maj
        delta_inc_pct = min(50.0, 25.0 * total_d2_crit + 10.0 * total_d2_maj)

        return {
            "nli_crit_count": nli_crit_count,
            "allergy_warnings_count": len(allergy_warnings),
            "grounded_llm_crit": grounded_llm_crit,
            "grounded_llm_maj": grounded_llm_maj,
            "total_d2_crit": total_d2_crit,
            "total_d2_maj": total_d2_maj,
            "delta_inc_pct": round(delta_inc_pct, 2),
            "ungrounded_discarded_in_scoring": ungrounded_discarded,
        }

    def calculate_integrated_score(
        self,
        heuristic_res: Dict[str, Any],
        judge_res: Dict[str, Any],
        weights_override: Optional[Dict[str, float]] = None,
        scoring_mode: str = "hybrid",
    ) -> Dict[str, Any]:
        """
        Consolida métricas determinísticas (Camadas 1-2) e juiz LLM (Camada 3) no índice
        experimental CQ-DS (0 a 100) para um modelo individual.

        Args:
            scoring_mode:
                - "hybrid" (padrão): fórmula completa do CQ-DS com M1, M3 (posologia + ISMP),
                  Delta_inc deduplicado/ancorado e S4 normalizado por aplicabilidade clínica.
                - "judge_only": isolamento puro das notas do juiz (100 * sum w_k * J_tilde_k) para ablação.
                - "no_bonus_penalty": mantém M1 e M3 sem Delta_inc nem bônus em D4 (a_rf=a_func=0).
                - "layer12_only": avaliação exclusivamente determinística (Camadas 1-2, sem Juiz LLM).
        """
        scores = judge_res.get("scores", {})
        checklist = judge_res.get("checklist", {})

        def _safe_likert(primary: Any, secondary: Any = None, default: float = 4.0) -> float:
            for candidate in (primary, secondary):
                if candidate is None or isinstance(candidate, bool):
                    continue
                try:
                    return float(candidate)
                except (TypeError, ValueError):
                    continue
            return float(default)

        # Notas normalizadas do juiz LLM em [0, 100] (equivalente a 100 * (J_k - 1)/4)
        j1 = _safe_likert(scores.get("completeness"), judge_res.get("d1_completeness_score"))
        judge_d1 = float(np.clip((j1 - 1.0) / 4.0 * 100.0, 0.0, 100.0))

        ic_raw = _safe_likert(scores.get("internal_consistency"), default=float("nan"))
        cc_raw = _safe_likert(scores.get("clinical_coherence"), default=float("nan"))
        if not np.isnan(ic_raw) and not np.isnan(cc_raw):
            j2 = (ic_raw + cc_raw) / 2.0
        elif not np.isnan(ic_raw):
            j2 = ic_raw
        elif not np.isnan(cc_raw):
            j2 = cc_raw
        else:
            j2 = _safe_likert(judge_res.get("d2_causality_score"))
        judge_d2 = float(np.clip((j2 - 1.0) / 4.0 * 100.0, 0.0, 100.0))

        j3 = _safe_likert(scores.get("medication_and_safety"), judge_res.get("d3_medication_score"))
        judge_d3 = float(np.clip((j3 - 1.0) / 4.0 * 100.0, 0.0, 100.0))

        j4 = _safe_likert(scores.get("functional_and_followup_clarity"), judge_res.get("d4_instructions_score"))
        judge_d4 = float(np.clip((j4 - 1.0) / 4.0 * 100.0, 0.0, 100.0))

        j5 = _safe_likert(scores.get("organization_and_clarity"), judge_res.get("d5_linguistic_score"))
        judge_d5 = float(np.clip((j5 - 1.0) / 4.0 * 100.0, 0.0, 100.0))

        # Métricas determinísticas Camadas 1-2
        comp_pct = float(heuristic_res.get("structural_completeness", {}).get("completeness_score_pct", 75.0))
        posology_score = float(heuristic_res.get("medication_reconciliation", {}).get("posology_score", 80.0))
        abbr_score = float(heuristic_res.get("abbreviations_audit", {}).get("dimension_score", 100.0))
        delta_ismp = max(0.0, 100.0 - abbr_score)
        m3 = max(0.0, posology_score - delta_ismp)

        inc_audit = self._extract_dedup_grounded_findings(heuristic_res, judge_res)
        delta_inc_pct = inc_audit["delta_inc_pct"]

        # Aplicabilidade e indicadores de D4 (evita teto artificial quando red flags não são aplicáveis)
        safety_ind = heuristic_res.get("safety_indicators", {})
        has_red_flags = bool(safety_ind.get("has_red_flags", False))
        has_func = bool(safety_ind.get("has_functional_guidance", False))

        rf_chk = str(checklist.get("red_flags_and_followup_clear", "")).strip().upper()
        func_chk = str(checklist.get("functional_restrictions_explicit", "")).strip().upper()

        if rf_chk in {"NOT_APPLICABLE", "NA", "N/A"}:
            a_rf = 0
        elif "red_flags_applicable" in safety_ind:
            a_rf = 1 if safety_ind["red_flags_applicable"] else 0
        else:
            a_rf = 1 if has_red_flags else 0

        if func_chk in {"NOT_APPLICABLE", "NA", "N/A"}:
            a_func = 0
        elif "functional_applicable" in safety_ind:
            a_func = 1 if safety_ind["functional_applicable"] else 0
        else:
            a_func = 1 if has_func else 0

        i_rf = 1.0 if (has_red_flags or rf_chk == "YES") else 0.0
        i_func = 1.0 if (has_func or func_chk == "YES") else 0.0
        denom_d4 = 0.70 + 0.15 * a_rf + 0.15 * a_func

        # Subescores estritamente determinísticos (Camadas 1-2 apenas, para ablação 4-way)
        acad_metrics = heuristic_res.get("academic_metrics", {})
        sem_sim_f1 = float(
            acad_metrics.get("section_semantic_similarity", {}).get("semantic_similarity_f1", 0.8)
        )
        det_s2 = max(0.0, 100.0 * sem_sim_f1 - min(50.0, 25.0 * inc_audit["nli_crit_count"]))
        det_d4_denom = a_rf + a_func
        det_s4 = (
            100.0 * (a_rf * (1.0 if has_red_flags else 0.0) + a_func * (1.0 if has_func else 0.0)) / det_d4_denom
            if det_d4_denom > 0
            else 100.0
        )
        readability_info = heuristic_res.get("readability", {})
        if "fkgl_grade_level" in readability_info and float(readability_info["fkgl_grade_level"]) > 0:
            fkgl_val = float(readability_info["fkgl_grade_level"])
            det_s5 = float(np.clip(100.0 - max(0.0, fkgl_val - 12.0) * 4.0, 0.0, 100.0))
        else:
            det_s5 = abbr_score

        layer12_only_dims = {
            "d1_completeness": round(float(np.clip(comp_pct, 0.0, 100.0)), 1),
            "d2_consistency_causality": round(float(np.clip(det_s2, 0.0, 100.0)), 1),
            "d3_medication_safety": round(float(np.clip(m3, 0.0, 100.0)), 1),
            "d4_instructions_actionability": round(float(np.clip(det_s4, 0.0, 100.0)), 1),
            "d5_linguistic_abbreviations": round(float(np.clip(det_s5, 0.0, 100.0)), 1),
        }

        # Cálculo completo (hybrid)
        s1_hybrid = 0.5 * comp_pct + 0.5 * judge_d1
        s2_hybrid = max(0.0, judge_d2 - delta_inc_pct)
        s3_hybrid = 0.5 * m3 + 0.5 * judge_d3
        s4_hybrid = (0.70 * judge_d4 + 15.0 * a_rf * i_rf + 15.0 * a_func * i_func) / denom_d4
        s5_hybrid = judge_d5  # D5 focado em organização, redação e clareza (sem ISMP)

        hybrid_dims = {
            "d1_completeness": round(float(np.clip(s1_hybrid, 0.0, 100.0)), 1),
            "d2_consistency_causality": round(float(np.clip(s2_hybrid, 0.0, 100.0)), 1),
            "d3_medication_safety": round(float(np.clip(s3_hybrid, 0.0, 100.0)), 1),
            "d4_instructions_actionability": round(float(np.clip(s4_hybrid, 0.0, 100.0)), 1),
            "d5_linguistic_abbreviations": round(float(np.clip(s5_hybrid, 0.0, 100.0)), 1),
        }
        judge_only_dims = {
            "d1_completeness": round(judge_d1, 1),
            "d2_consistency_causality": round(judge_d2, 1),
            "d3_medication_safety": round(judge_d3, 1),
            "d4_instructions_actionability": round(judge_d4, 1),
            "d5_linguistic_abbreviations": round(judge_d5, 1),
        }
        no_bp_dims = {
            "d1_completeness": hybrid_dims["d1_completeness"],
            "d2_consistency_causality": round(judge_d2, 1),
            "d3_medication_safety": hybrid_dims["d3_medication_safety"],
            "d4_instructions_actionability": round(judge_d4, 1),
            "d5_linguistic_abbreviations": round(judge_d5, 1),
        }

        if scoring_mode == "judge_only":
            dimension_scores = judge_only_dims
        elif scoring_mode == "no_bonus_penalty":
            dimension_scores = no_bp_dims
        elif scoring_mode == "layer12_only":
            dimension_scores = layer12_only_dims
        else:
            dimension_scores = hybrid_dims

        # Pesos ativos normalizados
        active_weights = weights_override or {k: v["weight"] for k, v in self.dimensions.items()}
        total_w = sum(active_weights.values())
        norm_weights = {k: v / total_w for k, v in active_weights.items()}

        def _weighted_sum(dim_dict: Dict[str, float]) -> float:
            val = sum(dim_dict[k] * norm_weights[k] for k in norm_weights.keys())
            return round(float(np.clip(val, 0.0, 100.0)), 1)

        cq_ds_index = _weighted_sum(dimension_scores)
        judge_only_cq_ds_index = _weighted_sum(judge_only_dims)
        no_bonus_penalty_cq_ds_index = _weighted_sum(no_bp_dims)
        layer12_only_cq_ds_index = _weighted_sum(layer12_only_dims)

        # Nível preliminar documental
        tier_info = QUALITY_LEVELS[-1]
        for t in QUALITY_LEVELS:
            if cq_ds_index >= t["min_score"]:
                tier_info = t
                break
        preliminary_tier_info = tier_info

        # Trava não-compensatória de segurança (somente sinais determinísticos confirmados ou achados ancorados)
        s3_active = dimension_scores["d3_medication_safety"]
        deterministic_critical = bool(
            inc_audit["allergy_warnings_count"] > 0
            or inc_audit["nli_crit_count"] > 0
            or m3 < 40.0
        )
        llm_grounded_critical = bool(
            inc_audit["grounded_llm_crit"] > 0 if scoring_mode != "layer12_only" else False
        )
        is_critical_flag = bool((s3_active < 40.0) or deterministic_critical or llm_grounded_critical)
        is_major_flag = bool(
            (s3_active < 60.0)
            or (inc_audit["grounded_llm_maj"] > 0 if scoring_mode != "layer12_only" else False)
        )

        if is_critical_flag:
            safety_alert_status = SAFETY_ALERT_STATUS_CRITICAL_FLAG
            critical_safety_flag = True
        elif is_major_flag:
            safety_alert_status = SAFETY_ALERT_STATUS_MAJOR_GAP
            critical_safety_flag = False
        else:
            safety_alert_status = SAFETY_ALERT_STATUS_NO_CRITICAL
            critical_safety_flag = False

        demoted_due_to_safety = False
        if critical_safety_flag and tier_info["tier"] in ["I", "II"]:
            demoted_due_to_safety = True
            tier_info = next((t for t in QUALITY_LEVELS if t["tier"] == "III"), tier_info)
            recommended_action = (
                f"[ALERTA CRÍTICO DE SEGURANÇA] Classificação preliminar rebaixada de "
                f"{preliminary_tier_info['level']} para Nível III por trava não-compensatória: "
                f"identificada deficiência documental crítica em segurança farmacológica ou consistência clínica. "
                f"Revisão médica obrigatória."
            )
        else:
            recommended_action = tier_info["action"]

        return {
            "cq_ds_index": cq_ds_index,
            "judge_only_cq_ds_index": judge_only_cq_ds_index,
            "no_bonus_penalty_cq_ds_index": no_bonus_penalty_cq_ds_index,
            "layer12_only_cq_ds_index": layer12_only_cq_ds_index,
            "scoring_mode": scoring_mode,
            "level": tier_info["level"],
            "tier": tier_info["tier"],
            "tier_label": tier_info["label"],
            "tier_color": tier_info["color"],
            "recommended_action": recommended_action,
            "safety_alert_status": safety_alert_status,
            "critical_safety_flag": critical_safety_flag,
            "deterministic_critical_alert": deterministic_critical,
            "grounded_llm_critical_count": inc_audit["grounded_llm_crit"],
            "grounded_llm_major_count": inc_audit["grounded_llm_maj"],
            "demoted_due_to_safety": demoted_due_to_safety,
            "preliminary_level": preliminary_tier_info["level"],
            "preliminary_tier": preliminary_tier_info["tier"],
            "dimension_scores": dimension_scores,
            "judge_only_dimension_scores": judge_only_dims,
            "layer12_only_dimension_scores": layer12_only_dims,
            "m3_deterministic_safety": round(m3, 1),
            "delta_inc_pct": delta_inc_pct,
            "d4_applicability": {"a_rf": a_rf, "a_func": a_func, "i_rf": i_rf, "i_func": i_func},
            "weights_used": norm_weights,
            "disclaimer": DOCUMENTAL_QUALITY_DISCLAIMER
        }

    def calculate_deterministic_only_score(
        self,
        heuristic_res: Dict[str, Any],
        weights_override: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Calcula o índice usando exclusivamente as Camadas 1 e 2 (Ablação Config i)."""
        return self.calculate_integrated_score(
            heuristic_res=heuristic_res,
            judge_res={},
            weights_override=weights_override,
            scoring_mode="layer12_only",
        )

    def aggregate_committee_scores(
        self,
        heuristic_res: Dict[str, Any],
        model_judge_results: Dict[str, Dict[str, Any]],
        quorum_min_models: int = 2,
        weights_override: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Agregação em comitê (ensemble opcional dos M modelos):
        - Calcula o CQ-DS individualmente por modelo válido (descartando inference_error).
        - Agrega cada dimensão D1..D5 pela MEDIANA entre os modelos válidos.
        - Aciona CRITICAL_SAFETY_FLAG por consenso: alerta determinístico confirmado OU
          quórum de >= quorum_min_models modelos independentes com achado CRITICAL ancorado,
          impedindo que alucinação isolada de um único modelo 7B dispare a trava.
        """
        per_model_scores: Dict[str, Dict[str, Any]] = {}
        valid_scores: List[Dict[str, Any]] = []

        for m_key, j_res in model_judge_results.items():
            if not isinstance(j_res, dict):
                continue
            telem = j_res.get("telemetry", {})
            if telem.get("inference_error") or str(j_res.get("clinical_verdict", "")).upper() == "INFERENCE_ERROR":
                continue
            sc = self.calculate_integrated_score(heuristic_res, j_res, weights_override=weights_override)
            per_model_scores[m_key] = sc
            valid_scores.append(sc)

        if not valid_scores:
            return {
                "cq_ds_index": 0.0,
                "committee_valid_models": 0,
                "safety_alert_status": SAFETY_ALERT_STATUS_NO_CRITICAL,
                "critical_safety_flag": False,
                "demoted_due_to_safety": False,
                "tier": "IV",
                "level": QUALITY_LEVELS[-1]["level"],
                "dimension_scores": {k: 0.0 for k in self.DEFAULT_WEIGHTS},
                "per_model_scores": per_model_scores,
                "disclaimer": DOCUMENTAL_QUALITY_DISCLAIMER,
            }

        dim_keys = list(self.DEFAULT_WEIGHTS.keys())
        median_dims = {
            k: round(float(np.median([sc["dimension_scores"][k] for sc in valid_scores])), 1)
            for k in dim_keys
        }

        active_weights = weights_override or {k: v["weight"] for k, v in self.dimensions.items()}
        total_w = sum(active_weights.values())
        norm_weights = {k: v / total_w for k, v in active_weights.items()}

        cq_ds_index = round(
            float(np.clip(sum(median_dims[k] * norm_weights[k] for k in norm_weights.keys()), 0.0, 100.0)),
            1,
        )

        tier_info = QUALITY_LEVELS[-1]
        for t in QUALITY_LEVELS:
            if cq_ds_index >= t["min_score"]:
                tier_info = t
                break
        preliminary_tier_info = tier_info

        deterministic_critical = any(sc["deterministic_critical_alert"] for sc in valid_scores)
        critical_votes = sum(1 for sc in valid_scores if sc["grounded_llm_critical_count"] > 0)
        major_votes = sum(1 for sc in valid_scores if sc["grounded_llm_major_count"] > 0)

        effective_quorum = min(quorum_min_models, len(valid_scores)) if len(valid_scores) > 0 else quorum_min_models
        med_d3 = median_dims["d3_medication_safety"]

        is_critical_flag = bool(
            (med_d3 < 40.0)
            or deterministic_critical
            or (critical_votes >= quorum_min_models)
            or (len(valid_scores) == 1 and critical_votes == 1)
        )
        is_major_flag = bool((med_d3 < 60.0) or (major_votes >= effective_quorum))

        if is_critical_flag:
            safety_alert_status = SAFETY_ALERT_STATUS_CRITICAL_FLAG
            critical_safety_flag = True
        elif is_major_flag:
            safety_alert_status = SAFETY_ALERT_STATUS_MAJOR_GAP
            critical_safety_flag = False
        else:
            safety_alert_status = SAFETY_ALERT_STATUS_NO_CRITICAL
            critical_safety_flag = False

        demoted = False
        if critical_safety_flag and tier_info["tier"] in ["I", "II"]:
            demoted = True
            tier_info = next((t for t in QUALITY_LEVELS if t["tier"] == "III"), tier_info)

        return {
            "cq_ds_index": cq_ds_index,
            "committee_valid_models": len(valid_scores),
            "committee_reducer": "median",
            "quorum_min_models": quorum_min_models,
            "critical_votes": critical_votes,
            "deterministic_critical_alert": deterministic_critical,
            "level": tier_info["level"],
            "tier": tier_info["tier"],
            "preliminary_tier": preliminary_tier_info["tier"],
            "safety_alert_status": safety_alert_status,
            "critical_safety_flag": critical_safety_flag,
            "demoted_due_to_safety": demoted,
            "dimension_scores": median_dims,
            "weights_used": norm_weights,
            "per_model_scores": per_model_scores,
            "disclaimer": DOCUMENTAL_QUALITY_DISCLAIMER,
        }

    def compute_sample_statistics(
        self,
        sample_results: List[Dict[str, Any]],
        bootstrap_iterations: int = 1000
    ) -> Dict[str, Any]:
        """
        Calcula estatísticas descritivas completas: Média, D.P., Mínimo, Q1, Mediana, Q3, P90, Máximo
        e IC 95% via Bootstrap / Cluster Bootstrap por paciente (subject_id).
        """
        if not sample_results:
            return {}

        df = pd.DataFrame([
            {
                "note_id": r.get("note_id", ""),
                "subject_id": r.get("subject_id", None),
                "cq_ds_index": r["scoring"]["cq_ds_index"],
                "level": r["scoring"].get("level", f"Nível {r['scoring']['tier']}"),
                "tier": r["scoring"]["tier"],
                "safety_alert_status": r["scoring"].get("safety_alert_status", SAFETY_ALERT_STATUS_NO_CRITICAL),
                "critical_safety_flag": r["scoring"].get("critical_safety_flag", False),
                **r["scoring"]["dimension_scores"]
            }
            for r in sample_results
        ])

        cluster_ids = df["subject_id"].tolist() if df["subject_id"].notna().any() else None

        try:
            df["empirical_quartile"] = pd.qcut(
                df["cq_ds_index"],
                q=4,
                labels=["Q1_Low", "Q2_MediumLow", "Q3_MediumHigh", "Q4_High"],
                duplicates="drop"
            )
        except Exception:
            df["empirical_quartile"] = "Q1_Low"

        summary_metrics = {}
        cols = [
            "cq_ds_index",
            "d1_completeness",
            "d2_consistency_causality",
            "d3_medication_safety",
            "d4_instructions_actionability",
            "d5_linguistic_abbreviations"
        ]

        for col in cols:
            vals = df[col].dropna().values
            cids = np.array(cluster_ids)[df[col].notna().values] if cluster_ids is not None else None
            mean_val = float(np.mean(vals))
            ci_low, ci_high = compute_bootstrap_ci(
                vals,
                cluster_ids=cids,
                n_bootstraps=bootstrap_iterations,
                ci=0.95
            )

            summary_metrics[col] = {
                "mean": round(mean_val, 2),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 2),
                "ci_95": (ci_low, ci_high),
                "ci_95_str": f"[{ci_low:.1f}, {ci_high:.1f}]",
                "min": round(float(np.min(vals)), 2),
                "q1": round(float(np.percentile(vals, 25)), 2),
                "median": round(float(np.median(vals)), 2),
                "q3": round(float(np.percentile(vals, 75)), 2),
                "p90": round(float(np.percentile(vals, 90)), 2),
                "max": round(float(np.max(vals)), 2)
            }

        level_counts = df["tier"].value_counts().to_dict()
        level_dist = {
            t["tier"]: {
                "count": level_counts.get(t["tier"], 0),
                "percentage": round(level_counts.get(t["tier"], 0) / len(df) * 100.0, 1),
                "label": t["label"],
                "level": t["level"]
            }
            for t in QUALITY_LEVELS
        }

        q_counts = df["empirical_quartile"].value_counts().to_dict()
        safety_status_counts = df["safety_alert_status"].value_counts().to_dict()

        return {
            "total_notes_evaluated": len(df),
            "summary_metrics": summary_metrics,
            "tier_distribution": level_dist,
            "level_distribution": level_dist,
            "empirical_quartiles": q_counts,
            "safety_alert_distribution": safety_status_counts,
            "cluster_bootstrap_used": bool(cluster_ids is not None)
        }

    # ==============================================================================
    # ANÁLISE DE SENSIBILIDADE SISTEMÁTICA A PRIORI (SEM VAZAMENTO DE DADOS)
    # ==============================================================================

    def run_weight_sensitivity_analysis(
        self,
        sample_results: List[Dict[str, Any]],
        physician_consensus_scores: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Avalia a estabilidade estrutural e de ordenação do índice CQ-DS por análise de
        sensibilidade sistemática A PRIORI (sem ajuste/otimização sobre o conjunto de validação):
          1. baseline: pesos clínicos a priori (0.20, 0.25, 0.25, 0.15, 0.15)
          2. uniform: pesos uniformes (0.20 em cada dimensão)
          3. safety_coherence: perfil enfatizando segurança e nexo causal (0.10, 0.35, 0.35, 0.10, 0.10)
          4. Perturbações sistemáticas +-0.05 por dimensão (renormalizando as demais)
          5. Comparação estrutural contra variantes sem bônus/penalidades e juiz isolado (quando presentes)
        """
        _ = physician_consensus_scores  # Nunca utilizado para ajuste de pesos (elimina vazamento em n=50)

        dim_keys = [
            "d1_completeness",
            "d2_consistency_causality",
            "d3_medication_safety",
            "d4_instructions_actionability",
            "d5_linguistic_abbreviations"
        ]

        baseline = dict(self.DEFAULT_WEIGHTS)
        weight_schemes: Dict[str, Dict[str, float]] = {
            "baseline": baseline,
            "uniform": {k: 0.20 for k in dim_keys},
            "safety_coherence": {
                "d1_completeness": 0.10,
                "d2_consistency_causality": 0.35,
                "d3_medication_safety": 0.35,
                "d4_instructions_actionability": 0.10,
                "d5_linguistic_abbreviations": 0.10,
            },
        }

        # 10 perturbações sistemáticas (+-0.05) ao redor do vetor baseline com renormalização proporcional
        for target_k in dim_keys:
            for sign_label, delta in [("plus_005", 0.05), ("minus_005", -0.05)]:
                perturbed = dict(baseline)
                new_val = max(0.05, min(0.80, baseline[target_k] + delta))
                rem_target = 1.0 - new_val
                rem_orig = sum(baseline[k] for k in dim_keys if k != target_k)
                for k in dim_keys:
                    if k == target_k:
                        perturbed[k] = round(new_val, 4)
                    else:
                        perturbed[k] = round(baseline[k] / rem_orig * rem_target, 4)
                weight_schemes[f"{target_k}_{sign_label}"] = perturbed

        dim_matrix = np.array([
            [r["scoring"]["dimension_scores"][k] for k in dim_keys]
            for r in sample_results
        ], dtype=float)

        scores_by_scheme: Dict[str, np.ndarray] = {}
        for s_name, w_dict in weight_schemes.items():
            w_vec = np.array([w_dict[k] for k in dim_keys], dtype=float)
            w_vec = w_vec / np.sum(w_vec)
            scores_by_scheme[s_name] = dim_matrix @ w_vec

        scheme_names = list(weight_schemes.keys())
        corr_matrix: Dict[str, Dict[str, float]] = {}
        min_rho = 1.0

        for s1 in scheme_names:
            corr_matrix[s1] = {}
            for s2 in scheme_names:
                if len(scores_by_scheme[s1]) < 2 or np.std(scores_by_scheme[s1]) == 0 or np.std(scores_by_scheme[s2]) == 0:
                    rho = 1.0
                else:
                    rho_val = stats.spearmanr(scores_by_scheme[s1], scores_by_scheme[s2]).statistic
                    rho = 1.0 if np.isnan(rho_val) else float(rho_val)
                corr_matrix[s1][s2] = round(rho, 3)
                if s1 != s2:
                    min_rho = min(min_rho, rho)

        is_stable = bool(min_rho >= 0.85)

        # Comparação estrutural sem bônus/penalidades e juiz isolado quando disponíveis
        variant_ablation: Dict[str, Any] = {}
        base_vec = scores_by_scheme["baseline"]
        for var_key in ["no_bonus_penalty_cq_ds_index", "judge_only_cq_ds_index"]:
            if all(var_key in r["scoring"] for r in sample_results) and len(sample_results) >= 2:
                var_vec = np.array([float(r["scoring"][var_key]) for r in sample_results], dtype=float)
                if np.std(base_vec) > 0 and np.std(var_vec) > 0:
                    rho_v = float(stats.spearmanr(base_vec, var_vec).statistic)
                else:
                    rho_v = 1.0
                mae_v = float(np.mean(np.abs(base_vec - var_vec)))
                variant_ablation[var_key] = {
                    "spearman_rho_vs_baseline": round(rho_v, 3),
                    "mae_vs_baseline": round(mae_v, 2),
                }

        return {
            "weight_schemes_tested": weight_schemes,
            "spearman_rank_correlation_matrix": corr_matrix,
            "min_pairwise_spearman_rho": round(min_rho, 3),
            "ranking_is_stable": is_stable,
            "variant_ablation_vs_baseline": variant_ablation,
            "data_leakage_policy": "fixed_a_priori_weights_no_loocv_on_validation_set",
            "interpretation": (
                "Ranking estável sob variações sistemáticas a priori (+-0,05, uniforme e segurança) com rho >= 0,85."
                if is_stable else
                "Ranking sensível às perturbações de pesos a priori; recomenda-se inspeção dimensional desagregada."
            )
        }
