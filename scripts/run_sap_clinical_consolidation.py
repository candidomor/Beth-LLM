"""
scripts/run_sap_clinical_consolidation.py
Consolidação Clínica Integral em CPU (SAP Seção 3.6 + Análises Estendidas) — DUA-Segura.

Executa em CPU local (ou via notebook Colab):
1. Auditoria SHA-256 das coortes congeladas N=500 e n=50 sem expor texto bruto;
2. Recálculo determinístico encapsulado (Camadas 1-2) sobre n=50 e N=500;
3. Consolidação das 4 comparações SAP (a-d) sobre a coorte pareada real (n=37; dinâmico),
   incluindo 5 modelos individuais + Comitês (3 elegíveis e 2 domínio geral) + Camadas 1-2,
   com QWK primário, sensibilidade pelo piso discreto e taxa de divergências > 1 ponto;
4. Análise de sensibilidade secundária em n=50 (Psiquiatra 1 completo) + Mann-Whitney (pareados vs. exclusivos P1);
5. Ablação arquitetural em 4 vias confrontada diretamente ao consenso médico pareado;
6. MedJUDGE Eixo (b): correlação parcial de extensão controlada pelo consenso médico;
7. Análise de sensibilidade a priori dos pesos do CQ-DS (N=500 e coorte pareada, sem vazamento);
8. Consolidação NF4 vs. BF16 (piloto n=20 e teste-reteste).
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import HeuristicQualityEvaluator, QualityScoringEngine
from pipeline.scoring import compute_bootstrap_ci
from src.validation.human_validation import HumanValidationPipeline

OUTPUT_DIR = ROOT_DIR / "pipeline_output"
OUTPUT_GPU_DIR = OUTPUT_DIR / "gpu_experiments"
CKPT_DIR = OUTPUT_GPU_DIR / "checkpoints"
BF16_DIR = ROOT_DIR / "no_quantization_test_colab"

ALL_MODELS = ["qwen25_7b", "mistral_7b", "openbiollm_8b", "llama3_8b", "biomistral_7b"]

FORBIDDEN_DUA_KEYS = {
    "text", "raw_text", "note_text", "clinical_text",
    "evidence_text", "evidence_text_citi_only", "excerpt",
    "verbatim", "prompt", "_unrecoverable_raw_response",
}


def assert_no_raw_text_fields(obj: Any, path: str = "root") -> None:
    """Garante conformidade estrita com o DUA do PhysioNet antes de persistir qualquer JSON."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_DUA_KEYS:
                raise RuntimeError(f"Violação DUA: campo sensível '{k}' detectado em {path}.{k}")
            assert_no_raw_text_fields(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_raw_text_fields(item, f"{path}[{idx}]")


def load_dedup_checkpoint(ckpt_file: Path, allowed_nids: Optional[set] = None) -> Dict[str, Dict[str, Any]]:
    """Carrega checkpoint .jsonl deduplicando por note_id (preserva último registro válido)."""
    by_nid: Dict[str, Dict[str, Any]] = {}
    if not ckpt_file.exists():
        return by_nid
    with ckpt_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            nid = str(rec.get("note_id", ""))
            if not nid or (allowed_nids is not None and nid not in allowed_nids):
                continue
            ev = rec.get("evaluation", {})
            if not isinstance(ev, dict):
                continue
            telem = ev.get("telemetry", {})
            is_err = bool(telem.get("inference_error")) or str(ev.get("clinical_verdict", "")).upper() == "INFERENCE_ERROR"
            if nid not in by_nid or not is_err:
                by_nid[nid] = ev
    return by_nid


def is_valid_eval(ev: Dict[str, Any]) -> bool:
    telem = ev.get("telemetry", {})
    return (
        isinstance(ev, dict)
        and bool(ev)
        and not telem.get("inference_error")
        and str(ev.get("clinical_verdict", "")).upper() != "INFERENCE_ERROR"
        and str(telem.get("json_parse_status", "native_valid")) != "unrecoverable"
    )


def build_judge_like_layer12_record(nid: str, sc_l12: Dict[str, Any]) -> Dict[str, Any]:
    l12_dims = sc_l12.get("layer12_only_dimension_scores", {})
    return {
        "note_id": nid,
        "judge": {
            "scores": {
                "completeness": 1.0 + (float(l12_dims.get("d1_completeness", 0.0)) / 100.0) * 4.0,
                "internal_consistency": 1.0 + (float(l12_dims.get("d2_consistency_causality", 0.0)) / 100.0) * 4.0,
                "medication_and_safety": 1.0 + (float(l12_dims.get("d3_medication_safety", 0.0)) / 100.0) * 4.0,
                "functional_and_followup_clarity": 1.0 + (float(l12_dims.get("d4_instructions_actionability", 0.0)) / 100.0) * 4.0,
                "organization_and_clarity": 1.0 + (float(l12_dims.get("d5_linguistic_abbreviations", 0.0)) / 100.0) * 4.0,
            },
            "telemetry": {"json_parse_status": "native_valid", "inference_error": False},
            "clinical_verdict": "APPROVE_SAFE" if not sc_l12.get("critical_safety_flag") else "REJECT_UNSAFE",
        },
        "scoring": sc_l12,
    }


def build_committee_record(
    nid: str,
    heur_res: Dict[str, Any],
    evals_map: Dict[str, Dict[str, Any]],
    score_engine: QualityScoringEngine,
    quorum_min_models: int = 2,
) -> Dict[str, Any]:
    sc_com = score_engine.aggregate_committee_scores(
        heuristic_res=heur_res,
        model_judge_results=evals_map,
        quorum_min_models=quorum_min_models,
    )
    dims = sc_com.get("dimension_scores", {})
    valid_cnt = int(sc_com.get("committee_valid_models", 0))
    return {
        "note_id": nid,
        "judge": {
            "scores": {
                "completeness": 1.0 + (float(dims.get("d1_completeness", 0.0)) / 100.0) * 4.0,
                "internal_consistency": 1.0 + (float(dims.get("d2_consistency_causality", 0.0)) / 100.0) * 4.0,
                "medication_and_safety": 1.0 + (float(dims.get("d3_medication_safety", 0.0)) / 100.0) * 4.0,
                "functional_and_followup_clarity": 1.0 + (float(dims.get("d4_instructions_actionability", 0.0)) / 100.0) * 4.0,
                "organization_and_clarity": 1.0 + (float(dims.get("d5_linguistic_abbreviations", 0.0)) / 100.0) * 4.0,
            },
            "telemetry": {
                "json_parse_status": "native_valid" if valid_cnt > 0 else "unrecoverable",
                "inference_error": valid_cnt == 0,
            },
            "clinical_verdict": "REJECT_UNSAFE" if sc_com.get("critical_safety_flag") else "APPROVE_SAFE",
        },
        "scoring": sc_com,
    }


def summarize_committee_full500(
    df_500_meta: pd.DataFrame,
    heur_cache_500: Dict[str, Dict[str, Any]],
    evals_500_by_model: Dict[str, Dict[str, Dict[str, Any]]],
    member_keys: List[str],
    score_engine: QualityScoringEngine,
    quorum_min_models: int = 2,
) -> Dict[str, Any]:
    recs = []
    for _, row in df_500_meta.iterrows():
        nid = str(row["note_id"])
        member_evals = {mk: evals_500_by_model[mk].get(nid, {}) for mk in member_keys}
        sc_com = score_engine.aggregate_committee_scores(
            heuristic_res=heur_cache_500[nid],
            model_judge_results=member_evals,
            quorum_min_models=quorum_min_models,
        )
        recs.append({
            "note_id": nid,
            "subject_id": str(row["subject_id"]),
            "stratum": str(row["preliminary_stratum"]),
            "ipw_weight": float(row["ipw_weight"]),
            "cq_ds": float(sc_com["cq_ds_index"]),
            "tier": str(sc_com["tier"]),
            "critical_safety_flag": bool(sc_com["critical_safety_flag"]),
            "valid_models_in_note": int(sc_com["committee_valid_models"]),
            "valid": int(sc_com["committee_valid_models"]) > 0,
            "scoring": sc_com,
        })

    valid_recs = [r for r in recs if r["valid"]]
    v_scores = np.array([r["cq_ds"] for r in valid_recs], dtype=float)
    v_weights = np.array([r["ipw_weight"] for r in valid_recs], dtype=float)
    v_subj = [r["subject_id"] for r in valid_recs]
    v_strata = [r["stratum"] for r in valid_recs]

    ci_unw_lo, ci_unw_hi = compute_bootstrap_ci(
        v_scores, cluster_ids=v_subj, strata=v_strata, n_bootstraps=5000, ci=0.95, method="bca"
    )
    ci_ipw_lo, ci_ipw_hi = compute_bootstrap_ci(
        v_scores, cluster_ids=v_subj, strata=v_strata, weights=v_weights, n_bootstraps=5000, ci=0.95, method="bca"
    )
    ipw_mean = float(np.sum(v_scores * v_weights) / max(1e-9, np.sum(v_weights)))
    q1, med, q3 = np.percentile(v_scores, [25, 50, 75])
    tier_counts = {t: sum(1 for r in valid_recs if r["tier"] == t) for t in ["I", "II", "III", "IV"]}
    tier_pcts = {t: round(cnt / max(1, len(valid_recs)) * 100.0, 1) for t, cnt in tier_counts.items()}

    return {
        "members": member_keys,
        "quorum_min_models": quorum_min_models,
        "complete_case_n": len(valid_recs),
        "total_notes": len(recs),
        "cq_ds_unweighted_mean": round(float(np.mean(v_scores)), 2),
        "cq_ds_unweighted_std": round(float(np.std(v_scores)), 2),
        "cq_ds_unweighted_bca_95ci": [ci_unw_lo, ci_unw_hi],
        "cq_ds_ipw_weighted_mean": round(ipw_mean, 2),
        "cq_ds_ipw_bca_95ci": [ci_ipw_lo, ci_ipw_hi],
        "median": round(float(med), 2),
        "iqr": round(float(q3 - q1), 2),
        "q1": round(float(q1), 2),
        "q3": round(float(q3), 2),
        "skewness": round(float(stats.skew(v_scores)), 3),
        "ceiling_pct_ge_85": round(float(np.mean(v_scores >= 85.0) * 100.0), 1),
        "tier_distribution_pct": tier_pcts,
        "critical_safety_flag_pct": round(
            sum(1 for r in valid_recs if r["critical_safety_flag"]) / max(1, len(valid_recs)) * 100.0, 1
        ),
        "sample_results_for_sensitivity": [{"scoring": r["scoring"]} for r in valid_recs],
    }


def summarize_rater_distributions(df_merged: pd.DataFrame, df1_full: pd.DataFrame, df2_full: pd.DataFrame, val_pipe: HumanValidationPipeline) -> Dict[str, Any]:
    """Descritivas clínicas dos psiquiatras em n=32 e n=50 sem expor texto bruto."""
    def _dim_stats(df_sub: pd.DataFrame, suffix: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        ov_cols = []
        for col in val_pipe.DIMENSION_KEYS:
            cname = f"{col}{suffix}"
            vals = pd.to_numeric(df_sub[cname], errors="coerce").dropna().values.astype(float)
            ov_cols.append(cname)
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            out[col] = {
                "n": int(len(vals)),
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals, ddof=1)), 2),
                "median": round(float(med), 2),
                "iqr": round(float(q3 - q1), 2),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        ov_vals = df_sub[ov_cols].mean(axis=1, skipna=True).dropna().values.astype(float)
        q1, med, q3 = np.percentile(ov_vals, [25, 50, 75])
        out["overall_mean"] = {
            "n": int(len(ov_vals)),
            "mean": round(float(np.mean(ov_vals)), 2),
            "std": round(float(np.std(ov_vals, ddof=1)), 2),
            "median": round(float(med), 2),
            "iqr": round(float(q3 - q1), 2),
            "min": round(float(np.min(ov_vals)), 2),
            "max": round(float(np.max(ov_vals)), 2),
        }
        return out

    def _time_stats(df_r: pd.DataFrame) -> Optional[Dict[str, Any]]:
        if "tempo_despendido_segundos" not in df_r.columns:
            return None
        t = pd.to_numeric(df_r["tempo_despendido_segundos"], errors="coerce").dropna().values.astype(float)
        t_pos = t[t > 0]
        if len(t_pos) == 0:
            return None
        q1, med, q3 = np.percentile(t_pos, [25, 50, 75])
        return {
            "n_timed": int(len(t_pos)),
            "total_minutes": round(float(np.sum(t_pos) / 60.0), 1),
            "mean_seconds": round(float(np.mean(t_pos)), 1),
            "median_seconds": round(float(med), 1),
            "iqr_seconds": round(float(q3 - q1), 1),
        }

    n_paired = int(len(df_merged))
    return {
        "n_paired": n_paired,
        "paired_strata_distribution": df_merged["preliminary_stratum"].value_counts().to_dict(),
        "physician_1_paired": _dim_stats(df_merged, "_r1"),
        "physician_2_paired": _dim_stats(df_merged, "_r2"),
        "physician_1_n50": _dim_stats(df1_full, "_r1"),
        "timing_physician_1_n50": _time_stats(df1_full),
        "timing_physician_2_paired": _time_stats(df2_full),
    }


def main() -> None:
    print("[1/6] Auditando integridade SHA-256 das coortes e computando Camadas 1-2 em CPU...")
    meta_path = OUTPUT_DIR / "cohort_funnel_metadata.json"
    funnel_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    recal = funnel_meta.get("recalibration_audit_v2", {})

    df_500_meta = pd.read_parquet(
        OUTPUT_DIR / "cohort_experimental_500.parquet",
        columns=["note_id", "subject_id", "preliminary_stratum", "ipw_weight", "word_count"],
    )
    df_50_meta = pd.read_parquet(
        OUTPUT_DIR / "cohort_human_50.parquet",
        columns=["note_id", "subject_id", "preliminary_stratum", "ipw_weight", "word_count"],
    )
    df_500_meta["note_id"] = df_500_meta["note_id"].astype(str)
    df_50_meta["note_id"] = df_50_meta["note_id"].astype(str)

    sha_500 = hashlib.sha256("|".join(df_500_meta["note_id"].tolist()).encode("utf-8")).hexdigest()
    sha_50 = hashlib.sha256("|".join(df_50_meta["note_id"].tolist()).encode("utf-8")).hexdigest()
    assert sha_500 == recal.get("cohort_500_note_ids_sha256"), "SHA-256 N=500 diverge!"
    assert sha_50 == recal.get("cohort_50_note_ids_sha256"), "SHA-256 n=50 diverge!"

    expected_n50_ids = df_50_meta["note_id"].tolist()
    expected_n50_set = set(expected_n50_ids)
    expected_n500_set = set(df_500_meta["note_id"].tolist())

    heur_eval = HeuristicQualityEvaluator()
    score_engine = QualityScoringEngine()

    # Escopo encapsulado DUA: textos lidos apenas para heurísticas determinísticas e descartados
    heur_cache_500: Dict[str, Dict[str, Any]] = {}
    df_500_text = None
    try:
        df_500_text = pd.read_parquet(OUTPUT_DIR / "cohort_experimental_500.parquet", columns=["note_id", "text"])
        for _, row in df_500_text.iterrows():
            heur_cache_500[str(row["note_id"])] = heur_eval.evaluate_all(str(row["text"]))
    finally:
        del df_500_text
        gc.collect()

    heur_cache_n50 = {nid: heur_cache_500[nid] for nid in expected_n50_ids}

    print("[2/6] Carregando checkpoints full_500 e construindo Comitês (N=500 e n=50)...")
    evals_500_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mk in ALL_MODELS:
        evals_500_by_model[mk] = load_dedup_checkpoint(
            CKPT_DIR / f"checkpoint_{mk}_full_500.jsonl",
            allowed_nids=expected_n500_set,
        )

    committee_3_full500 = summarize_committee_full500(
        df_500_meta, heur_cache_500, evals_500_by_model,
        member_keys=["qwen25_7b", "mistral_7b", "openbiollm_8b"],
        score_engine=score_engine, quorum_min_models=2,
    )
    committee_2_full500 = summarize_committee_full500(
        df_500_meta, heur_cache_500, evals_500_by_model,
        member_keys=["qwen25_7b", "mistral_7b"],
        score_engine=score_engine, quorum_min_models=2,
    )

    # Prepara modelos + comitês + Camadas 1-2 na subcoorte n=50
    models_data_n50: Dict[str, List[Dict[str, Any]]] = {}
    for mk in ALL_MODELS:
        recs = []
        for nid in expected_n50_ids:
            ev = evals_500_by_model[mk].get(nid)
            if ev is not None:
                sc = score_engine.calculate_integrated_score(heur_cache_n50[nid], ev)
                recs.append({"note_id": nid, "judge": ev, "scoring": sc})
        models_data_n50[mk] = recs

    models_data_n50["committee_eligible_3"] = [
        build_committee_record(
            nid,
            heur_cache_n50[nid],
            {mk: evals_500_by_model[mk].get(nid, {}) for mk in ["qwen25_7b", "mistral_7b", "openbiollm_8b"]},
            score_engine,
            quorum_min_models=2,
        )
        for nid in expected_n50_ids
    ]
    models_data_n50["committee_general_2"] = [
        build_committee_record(
            nid,
            heur_cache_n50[nid],
            {mk: evals_500_by_model[mk].get(nid, {}) for mk in ["qwen25_7b", "mistral_7b"]},
            score_engine,
            quorum_min_models=2,
        )
        for nid in expected_n50_ids
    ]

    layer12_data_n50 = [
        build_judge_like_layer12_record(
            nid, score_engine.calculate_deterministic_only_score(heur_cache_n50[nid])
        )
        for nid in expected_n50_ids
    ]

    print("[3/6] Executando SAP Primário (a-d) sobre a coorte pareada real...")
    val_pipe = HumanValidationPipeline(output_dir=OUTPUT_GPU_DIR)
    r1_csv = OUTPUT_DIR / "anotacao_cega_medico_1.csv"
    r2_csv = OUTPUT_DIR / "anotacao_cega_medico_2.csv"

    merged_paired = val_pipe.load_physician_sheets(r1_csv, r2_csv, require_both_raters=True)
    merged_paired = pd.merge(
        merged_paired,
        df_50_meta[["note_id", "subject_id", "preliminary_stratum", "ipw_weight", "word_count"]],
        on="note_id",
        how="left",
    )
    n_paired = int(len(merged_paired))
    assert n_paired >= 32, f"Esperado n>=32 pareados, obtido {n_paired}"
    assert merged_paired["note_id"].is_unique, "note_id duplicado em merged_paired!"
    assert merged_paired["subject_id"].is_unique, "subject_id duplicado em merged_paired!"

    df1_50 = val_pipe.load_single_physician_sheet(r1_csv, suffix="_r1")
    df1_50 = pd.merge(
        df1_50,
        df_50_meta[["note_id", "subject_id", "preliminary_stratum", "ipw_weight", "word_count"]],
        on="note_id",
        how="left",
    )
    df2_paired = val_pipe.load_single_physician_sheet(r2_csv, suffix="_r2")
    assert len(df1_50) == 50 and len(df2_paired) == n_paired

    sap_report = val_pipe.compute_four_way_clinical_comparisons(
        merged_physicians_df=merged_paired,
        models_data=models_data_n50,
        layer12_data=layer12_data_n50,
        adjudication_df=None,
        failure_rate_committee_cutoff_pct=5.0,
    )
    sap_report["cohort_n_paired"] = n_paired
    sap_report["cohort_50_sha256"] = sha_50
    sap_report["paired_strata_distribution"] = merged_paired["preliminary_stratum"].value_counts().to_dict()
    assert_no_raw_text_fields(sap_report)

    sap_out = OUTPUT_GPU_DIR / "sap_four_way_clinical_report.json"
    sap_out.write_text(json.dumps(sap_report, indent=2, ensure_ascii=False), encoding="utf-8")

    n_unpaired = int(len(df1_50) - n_paired)
    print(f"[4/6] Executando Análise de Sensibilidade (n=50 Psiquiatra 1, Mann-Whitney {n_paired} vs {n_unpaired}, Ablação vs Humano)...")
    # Sensibilidade n=50 contra Psiquiatra 1
    r1_cols = [f"{c}_r1" for c in val_pipe.DIMENSION_KEYS]
    df1_50["overall_r1"] = df1_50[r1_cols].mean(axis=1, skipna=True)
    m1_full_vs_models: Dict[str, Any] = {}
    all_eval_sets = {**models_data_n50, "layer12_only": layer12_data_n50}
    for mk, r_list in all_eval_sets.items():
        df_m = val_pipe._extract_model_prediction_df(r_list)
        comp_50 = pd.merge(df1_50, df_m, on="note_id")
        n_fail = int(comp_50["is_json_fail"].sum())
        ov_50 = val_pipe._calculate_pair_agreement(
            comp_50["overall_r1"].values, comp_50["overall_m"].values, label=f"{mk} vs M1 (n=50)"
        )
        pen_50 = val_pipe._calculate_pair_agreement(
            comp_50["overall_r1"].values, comp_50["overall_m_penalized"].values, label=f"{mk} vs M1 Penalized (n=50)"
        )
        by_dim_50 = {}
        for idx_d, col_d in enumerate(val_pipe.DIMENSION_KEYS):
            by_dim_50[col_d] = val_pipe._calculate_pair_agreement(
                comp_50[f"{col_d}_r1"].values, comp_50[f"D{idx_d+1}_m"].values, label=col_d
            )
        # Delta frente à coorte pareada
        if mk == "layer12_only":
            comp_p_l12 = pd.merge(merged_paired.assign(overall_r1=merged_paired[r1_cols].mean(axis=1)), df_m, on="note_id")
            ov_p_ref = val_pipe._calculate_pair_agreement(
                comp_p_l12["overall_r1"].values, comp_p_l12["overall_m"].values, label=f"layer12 vs M1 (n={n_paired})"
            )
            r2_cols = [f"{c}_r2" for c in val_pipe.DIMENSION_KEYS]
            comp_p_l12_p2 = pd.merge(merged_paired.assign(overall_r2=merged_paired[r2_cols].mean(axis=1)), df_m, on="note_id")
            ov_p_p2_ref = val_pipe._calculate_pair_agreement(
                comp_p_l12_p2["overall_r2"].values, comp_p_l12_p2["overall_m"].values, label=f"layer12 vs M2 (n={n_paired})"
            )
        else:
            ov_p_ref = sap_report["comparison_b_models_vs_individual_physicians"][mk]["vs_physician_1"]["overall_complete_case"]
            ov_p_p2_ref = sap_report["comparison_b_models_vs_individual_physicians"][mk]["vs_physician_2"]["overall_complete_case"]

        m1_full_vs_models[mk] = {
            "n_total": int(len(comp_50)),
            "valid_complete_cases": int(len(comp_50) - n_fail),
            "overall_n50": ov_50,
            "overall_n50_penalized": pen_50,
            "overall_paired_p1_ref": ov_p_ref,
            "overall_paired_p2_ref": ov_p_p2_ref,
            "delta_n50_minus_paired": {
                "quadratic_kappa": round(float(ov_50["quadratic_kappa"] - ov_p_ref.get("quadratic_kappa", 0.0)), 3),
                "icc_21": round(float(ov_50["icc_21"] - ov_p_ref.get("icc_21", 0.0)), 3),
                "spearman_rho": round(float(ov_50["spearman_rho"] - ov_p_ref.get("spearman_rho", 0.0)), 3),
                "mae": round(float(ov_50["mae"] - ov_p_ref.get("mae", 0.0)), 3),
            },
            "by_dimension_n50": by_dim_50,
        }

    # Viés de espectro: pareados vs. exclusivos do Médico 1
    paired_set = set(merged_paired["note_id"].tolist())
    qwen_n50_scores = {
        r["note_id"]: r["scoring"]["cq_ds_index"] for r in models_data_n50["qwen25_7b"]
    }
    l12_n50_scores = {
        r["note_id"]: r["scoring"]["cq_ds_index"] for r in layer12_data_n50
    }
    df1_50["in_paired"] = df1_50["note_id"].isin(paired_set)
    df1_50["qwen_cq_ds"] = df1_50["note_id"].map(qwen_n50_scores)
    df1_50["l12_cq_ds"] = df1_50["note_id"].map(l12_n50_scores)

    g_paired = df1_50[df1_50["in_paired"]]
    g_unpaired = df1_50[~df1_50["in_paired"]]
    spectrum_comparison: Dict[str, Any] = {
        "n_paired": int(len(g_paired)),
        "n_m1_only": int(len(g_unpaired)),
        "strata_paired": g_paired["preliminary_stratum"].value_counts().to_dict(),
        "strata_m1_only": g_unpaired["preliminary_stratum"].value_counts().to_dict(),
    }
    if len(g_unpaired) > 0:
        for feat_label, col_feat in [
            ("physician_1_overall_likert", "overall_r1"),
            ("layer12_cq_ds", "l12_cq_ds"),
            ("qwen25_7b_cq_ds", "qwen_cq_ds"),
            ("word_count", "word_count"),
        ]:
            a_p = g_paired[col_feat].dropna().values.astype(float)
            a_u = g_unpaired[col_feat].dropna().values.astype(float)
            u_stat, u_p = stats.mannwhitneyu(a_p, a_u, alternative="two-sided")
            spectrum_comparison[feat_label] = {
                "paired_mean": round(float(np.mean(a_p)), 2),
                "paired_median": round(float(np.median(a_p)), 2),
                "paired_iqr": round(float(np.percentile(a_p, 75) - np.percentile(a_p, 25)), 2),
                "m1_only_mean": round(float(np.mean(a_u)), 2),
                "m1_only_median": round(float(np.median(a_u)), 2),
                "m1_only_iqr": round(float(np.percentile(a_u, 75) - np.percentile(a_u, 25)), 2),
                "mann_whitney_u": round(float(u_stat), 1),
                "mann_whitney_p": round(float(u_p), 5),
            }

    # Ablação arquitetural (4 vias) confrontada ao consenso médico pareado
    cons_df = val_pipe.build_adjudicated_consensus(merged_paired)["consensus_df"]
    ablation_vs_human: Dict[str, Any] = {
        "layer12_only": sap_report["comparison_d_layer12_vs_consensus"]["overall_complete_case"],
    }
    ablation_cfgs = [
        ("llm_zero_shot_pdqi9", "ablation4_llm_zero_shot_pdqi9", "judge_only"),
        ("llm_checklist_no_factsheet", "ablation4_llm_checklist_no_factsheet", "judge_only"),
        ("hybrid_full", "ablation4_hybrid_full", "hybrid"),
    ]
    for mk in ["qwen25_7b", "llama3_8b"]:
        ablation_vs_human[mk] = {}
        for cfg_name, ckpt_tag, sc_mode in ablation_cfgs:
            ev_map = load_dedup_checkpoint(CKPT_DIR / f"checkpoint_{mk}_{ckpt_tag}.jsonl", allowed_nids=expected_n50_set)
            recs = []
            for nid in expected_n50_ids:
                if nid in ev_map:
                    sc = score_engine.calculate_integrated_score(heur_cache_n50[nid], ev_map[nid], scoring_mode=sc_mode)
                    recs.append({"note_id": nid, "judge": ev_map[nid], "scoring": sc})
            df_ab = val_pipe._extract_model_prediction_df(recs)
            merged_ab = pd.merge(cons_df, df_ab, on="note_id")
            n_fail_ab = int(merged_ab["is_json_fail"].sum())
            ov_ab = val_pipe._calculate_pair_agreement(
                merged_ab["overall_consensus"].values, merged_ab["overall_m"].values, label=f"{mk}_{cfg_name}"
            )
            ablation_vs_human[mk][cfg_name] = {
                "n_total": int(len(merged_ab)),
                "valid_complete_cases": int(len(merged_ab) - n_fail_ab),
                "overall_vs_consensus_paired": ov_ab,
            }

    print("[5/6] Executando MedJUDGE Eixo (b) (Correlação Parcial) e Sensibilidade de Pesos CQ-DS...")
    # MedJUDGE Eixo (b): correlação parcial controlada pelo consenso médico pareado e Psiquiatra 1 (n=50)
    length_bias_controlled: Dict[str, Any] = {"paired_vs_consensus": {}, "n50_vs_physician_1": {}}
    cons_lookup_paired = pd.merge(
        cons_df[["note_id", "overall_consensus"]],
        df_50_meta[["note_id", "word_count"]],
        on="note_id",
    )
    for mk in ["qwen25_7b", "mistral_7b", "openbiollm_8b", "llama3_8b", "committee_eligible_3", "committee_general_2", "layer12_only"]:
        src_list = all_eval_sets[mk]
        df_sc = pd.DataFrame([
            {
                "note_id": r["note_id"],
                "cq_ds": np.nan if (r["judge"].get("telemetry", {}).get("inference_error") or str(r["judge"].get("clinical_verdict", "")).upper() == "INFERENCE_ERROR") else float(r["scoring"]["cq_ds_index"]),
            }
            for r in src_list
        ])
        m_p_lb = pd.merge(cons_lookup_paired, df_sc, on="note_id").dropna(subset=["cq_ds", "overall_consensus", "word_count"])
        length_bias_controlled["paired_vs_consensus"][mk] = val_pipe.run_length_bias_test(
            token_lengths=m_p_lb["word_count"].tolist(),
            model_scores=m_p_lb["cq_ds"].tolist(),
            human_consensus_scores=m_p_lb["overall_consensus"].tolist(),
            model_name=f"{mk} (n={n_paired})",
        )
        m50_lb = pd.merge(df1_50[["note_id", "word_count", "overall_r1"]], df_sc, on="note_id").dropna(subset=["cq_ds", "overall_r1", "word_count"])
        length_bias_controlled["n50_vs_physician_1"][mk] = val_pipe.run_length_bias_test(
            token_lengths=m50_lb["word_count"].tolist(),
            model_scores=m50_lb["cq_ds"].tolist(),
            human_consensus_scores=m50_lb["overall_r1"].tolist(),
            model_name=f"{mk} (n=50 M1)",
        )

    # Sensibilidade a priori de pesos do CQ-DS (N=500 para Qwen e Mistral + concordância nos 13 esquemas na coorte pareada)
    weight_sensitivity: Dict[str, Any] = {}
    for mk in ["qwen25_7b", "mistral_7b"]:
        valid_500_results = []
        for nid in df_500_meta["note_id"].tolist():
            ev = evals_500_by_model[mk].get(nid)
            if ev and is_valid_eval(ev):
                valid_500_results.append({"scoring": score_engine.calculate_integrated_score(heur_cache_500[nid], ev)})
        w_res_500 = score_engine.run_weight_sensitivity_analysis(valid_500_results)

        human_paired_concordance_by_scheme: Dict[str, Any] = {}
        paired_nids = cons_df["note_id"].astype(str).tolist()
        schemes = w_res_500["weight_schemes_tested"]
        for s_name, w_dict in schemes.items():
            s_preds = []
            for nid in paired_nids:
                ev = evals_500_by_model[mk].get(nid)
                if ev and is_valid_eval(ev):
                    sc_w = score_engine.calculate_integrated_score(heur_cache_n50[nid], ev, weights_override=w_dict)
                    s_preds.append(1.0 + (float(sc_w["cq_ds_index"]) / 100.0) * 4.0)
                else:
                    s_preds.append(np.nan)
            agr = val_pipe._calculate_pair_agreement(cons_df["overall_consensus"].values, np.array(s_preds), label=s_name)
            human_paired_concordance_by_scheme[s_name] = {
                "quadratic_kappa": agr["quadratic_kappa"],
                "spearman_rho": agr["spearman_rho"],
                "mae": agr["mae"],
            }

        weight_sensitivity[mk] = {
            "n_valid_500": len(valid_500_results),
            "min_pairwise_spearman_rho_500": w_res_500["min_pairwise_spearman_rho"],
            "ranking_is_stable_500": w_res_500["ranking_is_stable"],
            "variant_ablation_vs_baseline_500": w_res_500["variant_ablation_vs_baseline"],
            "human_paired_concordance_across_13_schemes": human_paired_concordance_by_scheme,
        }

    print("[6/6] Consolidando piloto BF16 vs NF4 (n=20) e gravando relatório estendido...")
    nf4_p20 = json.loads((OUTPUT_GPU_DIR / "report_pilot_20.json").read_text(encoding="utf-8"))
    bf16_p20 = json.loads((BF16_DIR / "report_pilot_20.json").read_text(encoding="utf-8"))
    nf4_rt20 = json.loads((OUTPUT_GPU_DIR / "report_retest_20.json").read_text(encoding="utf-8"))
    bf16_rt20 = json.loads((BF16_DIR / "report_retest_20.json").read_text(encoding="utf-8"))

    quant_comparison = {}
    for mk in ALL_MODELS:
        a = nf4_p20["by_model"][mk]
        b = bf16_p20["by_model"][mk]
        quant_comparison[mk] = {
            "nf4_4bit": {
                "complete_case_n": a["complete_case_n"],
                "json_valid_pct": a["json_adherence_valid_pct"],
                "literal_grounding_macro_pct": a["literal_grounding_rate_pct"],
                "literal_grounding_micro_pct": a["literal_grounding_micro_rate_pct"],
                "polarity_mismatch_total": a["polarity_mismatch_total"],
                "mean_cq_ds": a["mean_cq_ds"],
                "mean_cq_ds_valid_only": a["mean_cq_ds_valid_only"],
                "mean_latency_s": round(float(a["mean_fresh_latency_s"]), 2),
                "peak_vram_mb": a["peak_gpu_vram_mb"],
            },
            "bf16_full": {
                "complete_case_n": b["complete_case_n"],
                "json_valid_pct": b["json_adherence_valid_pct"],
                "literal_grounding_macro_pct": b["literal_grounding_rate_pct"],
                "literal_grounding_micro_pct": b["literal_grounding_micro_rate_pct"],
                "polarity_mismatch_total": b["polarity_mismatch_total"],
                "mean_cq_ds": b["mean_cq_ds"],
                "mean_cq_ds_valid_only": b["mean_cq_ds_valid_only"],
                "mean_latency_s": round(float(b["mean_fresh_latency_s"]), 2),
                "peak_vram_mb": b["peak_gpu_vram_mb"],
            },
        }

    extended_report = {
        "clinical_cohort_metadata": summarize_rater_distributions(merged_paired, df1_50, df2_paired, val_pipe),
        "committees_full_500": {
            "committee_eligible_3": {k: v for k, v in committee_3_full500.items() if k != "sample_results_for_sensitivity"},
            "committee_general_2": {k: v for k, v in committee_2_full500.items() if k != "sample_results_for_sensitivity"},
        },
        "sensitivity_n50_physician_1": m1_full_vs_models,
        "spectrum_bias_paired_vs_unpaired": spectrum_comparison,
        "ablation_4way_vs_human_paired": ablation_vs_human,
        "medjudge_partial_length_bias": length_bias_controlled,
        "cq_ds_weight_sensitivity": weight_sensitivity,
        "quantization_sensitivity_nf4_vs_bf16_n20": {
            "by_model": quant_comparison,
            "retest_nf4": nf4_rt20.get("by_model"),
            "retest_bf16": bf16_rt20.get("by_model"),
        },
    }
    assert_no_raw_text_fields(extended_report)
    ext_out = OUTPUT_GPU_DIR / "sap_extended_analyses_report.json"
    ext_out.write_text(json.dumps(extended_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[OK] Relatório SAP Primário salvo em: {sap_out}")
    print(f"[OK] Relatório SAP Estendido salvo em: {ext_out}")
    comp_a_ov = sap_report["comparison_a_physician1_vs_physician2"]["overall"]
    print(
        f"-> Inter-psiquiatras (n={n_paired}): QWK={comp_a_ov['quadratic_kappa']} "
        f"{comp_a_ov['quadratic_kappa_ci_str']} | ICC={comp_a_ov['icc_21']} | "
        f"Kripp={comp_a_ov['krippendorff_alpha']} | rho={comp_a_ov['spearman_rho']} | MAE={comp_a_ov['mae']}"
    )
    print(
        f"-> Divergências |r1-r2|>1: "
        f"{sap_report['consensus_metadata']['notes_requiring_adjudication_count']}/{n_paired} "
        f"({sap_report['consensus_metadata']['notes_requiring_adjudication_rate_pct']}%)"
    )


if __name__ == "__main__":
    main()
