"""
run_gpu_experiments.py
Orquestrador em Fases para Execução Experimental em GPU e Repetibilidade (Artigo SBC).

Engenharia de Execução (Seção 3.5):
1. Persistência incremental em JSONL por `note_id` com retomada automática em caso de queda (--resume).
2. Fase `pilot_20`: medição piloto em 20 notas estratificadas para projetar tempo real de GPU e pico de VRAM.
3. Fase `ablation_50`: Ablação arquitetural de 4 configurações + Ablação cruzada de representação de entrada
   (>= 2 modelos 8k em 3 formatos + BioMistral 2k) sobre a subcoorte de validação (n = 50).
4. Fase `degradation_100`: Degradação sintética pareada (5%, 15%, 30%) em Modalidades A-C (sanidade) e
   Modalidade D + 3 subtipos não-triviais para regex (reportando Camadas 1-2, LLM isolado e Híbrido
   separadamente com Wilcoxon, dose-resposta, Holm-Bonferroni e ROUGE-L) + perturbação pareada
   clinicamente neutra (MedJUDGE Corrigido) sobre n = 100 estratificado.
5. Fase `retest_20`: Mini teste-reteste em 20 notas x 2 rodadas a T = 0.0 para medir determinismo real em GPU.
6. Fase `full_500`: Expansão na coorte congelada (N = 500) para os modelos validados com IPW + sem IPW,
   Cluster Bootstrap por subject_id (1.000 replicações), sensibilidade de grounding (0.80 / 0.85 / 0.90)
   e manifesto DUA-seguro de 100 trechos para auditoria manual.

PRIVACIDADE (DUA PhysioNet): Este script nunca imprime ou grava texto bruto/literal de sumários do MIMIC-IV
nos relatórios agregados ou no stdout.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union, Set
import numpy as np
import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from pipeline import (
    OUTPUT_DIR,
    OPEN_MODELS_REGISTRY,
    ALL_MODELS_REGISTRY,
    HeuristicQualityEvaluator,
    LLMClinicalJudge,
    QualityScoringEngine,
    AblationBenchmarkSuite,
    SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
    SYNTHETIC_DISCHARGE_NOTES,
)
from pipeline.config import MODEL_FAMILY_DIVERSITY_NOTE
from pipeline.scoring import QualityScoringEngine as _ScoreEngine, compute_bootstrap_ci


def _configure_reproducibility(seed: int = 42) -> Dict[str, Any]:
    """Fixa seeds e flags de determinismo sem forçar torch.use_deterministic_algorithms(True) (compatível com NF4)."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    flags: Dict[str, Any] = {
        "seed": int(seed),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": None,
        "cudnn_benchmark": None,
        "cuda_matmul_allow_tf32": None,
        "cudnn_allow_tf32": None,
    }
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        flags["cudnn_deterministic"] = bool(getattr(torch.backends.cudnn, "deterministic", False))
        flags["cudnn_benchmark"] = bool(getattr(torch.backends.cudnn, "benchmark", False))
        flags["cuda_matmul_allow_tf32"] = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
        flags["cudnn_allow_tf32"] = bool(getattr(torch.backends.cudnn, "allow_tf32", False))
    except Exception:
        pass
    return flags


# ==============================================================================
# CARREGAMENTO DE COORTES CONGELADAS (OU FIXTURES SINTÉTICAS PARA SMOKE-TEST)
# ==============================================================================

def _build_synthetic_pool(target_n: int) -> List[Dict[str, Any]]:
    base_notes = list(SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES) + list(SYNTHETIC_DISCHARGE_NOTES)
    strata = ["E1_Low", "E2_MediumLow", "E3_MediumHigh", "E4_High"]
    out: List[Dict[str, Any]] = []
    for i in range(target_n):
        src = base_notes[i % len(base_notes)]
        st = strata[i % len(strata)]
        out.append({
            "note_id": f"SYNTH-{i + 1:04d}",
            "subject_id": f"SYNTH-SUBJ-{(i // 2) + 1:04d}",
            "hadm_id": f"SYNTH-HADM-{i + 1:04d}",
            "service": src.get("service", "PSYCHIATRY"),
            "word_count": len(str(src["text"]).split()),
            "preliminary_stratum": st,
            "ipw_weight": 1.0,
            "text": src["text"],
        })
    return out


def _stratified_subset(df: pd.DataFrame, target_n: int, seed: int = 42) -> List[Dict[str, Any]]:
    if len(df) <= target_n:
        return df.to_dict(orient="records")

    stratum_col = "preliminary_stratum" if "preliminary_stratum" in df.columns else None
    if stratum_col is None:
        return df.sample(n=target_n, random_state=seed).to_dict(orient="records")

    strata = sorted(df[stratum_col].astype(str).unique())
    per_s = max(1, target_n // max(1, len(strata)))
    parts = []
    used_indices = set()
    for st in strata:
        sub = df[df[stratum_col].astype(str) == st]
        take = min(per_s, len(sub))
        picked = sub.sample(n=take, random_state=seed)
        parts.append(picked)
        used_indices.update(picked.index.tolist())

    res_df = pd.concat(parts, axis=0)
    if len(res_df) < target_n:
        rem = df.drop(index=list(used_indices))
        need = min(target_n - len(res_df), len(rem))
        if need > 0:
            res_df = pd.concat([res_df, rem.sample(n=need, random_state=seed)], axis=0)
    elif len(res_df) > target_n:
        res_df = res_df.iloc[:target_n]
    return res_df.to_dict(orient="records")


def build_stratified_cohort_200(
    df_500: pd.DataFrame,
    df_50: pd.DataFrame,
    seed: int = 42,
    target_n: int = 200,
) -> List[Dict[str, Any]]:
    """
    Constrói uma subcoorte estratificada determinística de 200 notas (50 por estrato E1..E4)
    que inclui integralmente todas as 50 notas de `cohort_human_50` e completa os estratos
    a partir de `cohort_experimental_500`.
    """
    if len(df_500) <= target_n:
        return df_500.to_dict(orient="records")

    df_50_clean = df_50.copy()
    df_500_clean = df_500.copy()
    df_50_clean["_nid_str"] = df_50_clean["note_id"].astype(str)
    df_500_clean["_nid_str"] = df_500_clean["note_id"].astype(str)

    # Usa as linhas canônicas de df_500 para garantir mesmas colunas e pesos IPW
    human_nids = set(df_50_clean["_nid_str"].tolist())
    base_df = df_500_clean[df_500_clean["_nid_str"].isin(human_nids)].copy()
    if len(base_df) < len(df_50_clean):
        missing_nids = human_nids - set(base_df["_nid_str"].tolist())
        base_df = pd.concat(
            [base_df, df_50_clean[df_50_clean["_nid_str"].isin(missing_nids)]],
            axis=0,
            ignore_index=True,
        )

    rem_df = df_500_clean[~df_500_clean["_nid_str"].isin(set(base_df["_nid_str"].tolist()))].copy()
    parts = [base_df]
    picked_nids = set(base_df["_nid_str"].tolist())

    if "preliminary_stratum" in df_500_clean.columns:
        strata = sorted(df_500_clean["preliminary_stratum"].astype(str).unique())
        target_per_stratum = target_n // max(1, len(strata))
        for idx_s, st in enumerate(strata):
            existing_cnt = int((base_df["preliminary_stratum"].astype(str) == st).sum()) if "preliminary_stratum" in base_df.columns else 0
            need = max(0, target_per_stratum - existing_cnt)
            if need > 0:
                pool_st = rem_df[rem_df["preliminary_stratum"].astype(str) == st].sort_values("_nid_str")
                take = min(need, len(pool_st))
                if take > 0:
                    sampled = pool_st.sample(n=take, random_state=int(seed) + idx_s)
                    parts.append(sampled)
                    picked_nids.update(sampled["_nid_str"].tolist())

    combined = pd.concat(parts, axis=0)
    if len(combined) < target_n:
        rem_extra = rem_df[~rem_df["_nid_str"].isin(picked_nids)].sort_values("_nid_str")
        need_extra = min(target_n - len(combined), len(rem_extra))
        if need_extra > 0:
            combined = pd.concat([combined, rem_extra.sample(n=need_extra, random_state=seed)], axis=0)

    # Ordena de forma determinística preservando a ordem relativa de df_500 quando possível
    order_map = {nid: idx for idx, nid in enumerate(df_500_clean["_nid_str"].tolist())}
    combined["_orig_order"] = combined["_nid_str"].map(lambda x: order_map.get(x, 10**9))
    combined = combined.sort_values(["_orig_order", "_nid_str"]).drop(columns=["_orig_order", "_nid_str"])
    return combined.iloc[:target_n].to_dict(orient="records")


def load_frozen_cohorts(
    use_synthetic: bool = False,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Carrega coortes congeladas n=50, n=200 (superset de n=50) e N=500 de parquet (ou fixtures sintéticas para CI/CPU)."""
    p_50 = OUTPUT_DIR / "cohort_human_50.parquet"
    p_500 = OUTPUT_DIR / "cohort_experimental_500.parquet"

    if use_synthetic or not (p_50.exists() and p_500.exists()):
        if not use_synthetic:
            print("[AVISO] Coortes parquet congeladas ausentes; ativando fallback sintético para smoke-test.")
        cohort_500 = _build_synthetic_pool(24)
        cohort_50 = cohort_500[:12]
        cohort_200 = cohort_500[:16]
        pilot_20 = cohort_50[:8]
        deg_100 = cohort_500[:12]
        retest_20 = cohort_50[:8]
        return {
            "pilot_20": pilot_20,
            "ablation_50": cohort_50,
            "degradation_100": deg_100,
            "retest_20": retest_20,
            "cohort_200": cohort_200,
            "full_500": cohort_500,
            "source_mode": "synthetic_fallback",
        }

    df_50 = pd.read_parquet(p_50)
    df_500 = pd.read_parquet(p_500)
    return {
        "pilot_20": _stratified_subset(df_50, 20, seed=seed),
        "ablation_50": df_50.to_dict(orient="records"),
        "degradation_100": _stratified_subset(df_500, 100, seed=seed),
        "retest_20": _stratified_subset(df_50, 20, seed=seed),
        "cohort_200": build_stratified_cohort_200(df_500, df_50, seed=seed, target_n=200),
        "full_500": df_500.to_dict(orient="records"),
        "source_mode": "frozen_parquet",
    }


# ==============================================================================
# GERENCIADOR DE MODELOS HUGGING FACE (NF4 4-BIT / INT8 / BF16 / FP16) COM LIBERAÇÃO DE VRAM
# ==============================================================================

_RESOLVED_HF_REVISIONS: Dict[str, str] = {}
SUPPORTED_QUANTIZATIONS = ("nf4", "int8", "bf16", "fp16")


def _collect_runtime_environment(quantization: Optional[str] = None) -> Dict[str, Any]:
    """Coleta versões de ambiente e metadados de GPU de forma segura (CPU/GPU)."""
    env: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "quantization_mode": quantization or "nf4",
        "packages": {},
    }
    for pkg in ("torch", "transformers", "tokenizers", "huggingface_hub", "bitsandbytes", "accelerate", "pyarrow", "scipy"):
        try:
            mod = __import__(pkg)
            env["packages"][pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            env["packages"][pkg] = None

    try:
        import torch
        env["determinism_flags"] = {
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
            "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
            "cuda_matmul_allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
            "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
        }
        if torch.cuda.is_available():
            env["cuda_available"] = True
            env["gpu_name"] = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            env["gpu_vram_gb"] = round(float(props.total_memory) / (1024.0 ** 3), 2)
    except Exception:
        pass
    return env


def _ensure_hf_model_loaded(
    model_key: str,
    backend: str,
    active_cache: Dict[str, Any],
    resolved_revisions: Optional[Dict[str, str]] = None,
    quantization: str = "nf4",
) -> None:
    if backend != "transformers":
        return
    if quantization not in SUPPORTED_QUANTIZATIONS:
        raise ValueError(f"Modo de quantização inválido '{quantization}'. Suportados: {SUPPORTED_QUANTIZATIONS}")
    if model_key not in active_cache:
        for old_k in list(active_cache.keys()):
            del active_cache[old_k]
        gc.collect()
        info = ALL_MODELS_REGISTRY[model_key]
        repo_id = info["repo_id"]
        rev = str(info.get("revision", "main"))
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or None
        )
        try:
            import torch
            import transformers
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                if quantization == "bf16" and not torch.cuda.is_bf16_supported():
                    raise RuntimeError(
                        f"GPU atual ({torch.cuda.get_device_name(0)}) não oferece suporte nativo a bfloat16 (BF16). "
                        "Use NVIDIA L4/A100 para BF16 ou selecione --quantization fp16/int8/nf4."
                    )
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline as hf_pipeline_fn

            tok_kwargs: Dict[str, Any] = {"revision": rev}
            mod_kwargs: Dict[str, Any] = {
                "revision": rev,
                "device_map": "auto",
            }
            if quantization == "nf4":
                mod_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            elif quantization == "int8":
                mod_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                target_dtype = torch.bfloat16 if quantization == "bf16" else torch.float16
                try:
                    tf_major = int(str(getattr(transformers, "__version__", "4")).split(".")[0])
                except Exception:
                    tf_major = 4
                dtype_kw = "dtype" if tf_major >= 5 else "torch_dtype"
                mod_kwargs[dtype_kw] = target_dtype

            if hf_token:
                tok_kwargs["token"] = hf_token
                mod_kwargs["token"] = hf_token

            tok = AutoTokenizer.from_pretrained(repo_id, **tok_kwargs)
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            try:
                mod = AutoModelForCausalLM.from_pretrained(repo_id, **mod_kwargs)
            except TypeError as type_err:
                if "dtype" in mod_kwargs and "dtype" in str(type_err):
                    mod_kwargs["torch_dtype"] = mod_kwargs.pop("dtype")
                    mod = AutoModelForCausalLM.from_pretrained(repo_id, **mod_kwargs)
                else:
                    raise

            # Sanitiza generation_config e habilita KV cache para decodificação determinística
            try:
                if getattr(mod, "config", None) is not None and hasattr(mod.config, "use_cache"):
                    mod.config.use_cache = True
                gen_cfg = getattr(mod, "generation_config", None)
                if gen_cfg is not None:
                    gen_cfg.do_sample = False
                    gen_cfg.temperature = None
                    gen_cfg.top_p = None
                    gen_cfg.top_k = None
                    if tok.pad_token_id is not None:
                        gen_cfg.pad_token_id = tok.pad_token_id
            except Exception:
                pass

            resolved_sha = str(getattr(getattr(mod, "config", None), "_commit_hash", None) or "")
            if not resolved_sha or resolved_sha == "main" or len(resolved_sha) < 12:
                try:
                    from huggingface_hub import HfApi
                    resolved_sha = str(HfApi(token=hf_token).model_info(repo_id, revision=rev).sha or "")
                except Exception:
                    resolved_sha = ""
            if not resolved_sha:
                resolved_sha = rev

            _RESOLVED_HF_REVISIONS[model_key] = resolved_sha
            if resolved_revisions is not None:
                resolved_revisions[model_key] = resolved_sha

            active_cache[model_key] = hf_pipeline_fn("text-generation", model=mod, tokenizer=tok)
        except Exception as e:
            if info.get("gated_repo") and not hf_token:
                raise RuntimeError(
                    f"Modelo '{model_key}' ({repo_id}) é gated no Hugging Face Hub e requer HF_TOKEN "
                    f"autenticado (com licença Meta aprovada). Detalhe: {e}"
                ) from e
            if info.get("gated_repo") and ("401" in str(e) or "403" in str(e) or "gated" in str(e).lower()):
                raise RuntimeError(
                    f"Falha de autenticação no repositório gated '{repo_id}'. Verifique seu HF_TOKEN e o "
                    f"aceite prévio da licença na página do modelo no Hugging Face. Detalhe: {e}"
                ) from e
            raise RuntimeError(f"Falha ao carregar {model_key} ({quantization}) via Hugging Face Transformers: {e}") from e


def _maybe_attach_hf_pipeline(
    judge: LLMClinicalJudge,
    active_cache: Dict[str, Any],
    quantization: str = "nf4",
) -> None:
    if judge.backend != "transformers":
        return
    _ensure_hf_model_loaded(judge.model_key, judge.backend, active_cache, quantization=quantization)
    judge.hf_pipeline = active_cache[judge.model_key]


def evaluate_batch_resumable(
    notes: List[Dict[str, Any]],
    model_key: str,
    backend: str,
    checkpoint_dir: Path,
    checkpoint_tag: str,
    input_representation: str = "auto",
    prompt_mode: str = "checklist",
    inject_fact_sheet: bool = True,
    resume: bool = True,
    ollama_url: str = "http://localhost:11434",
    hf_cache: Optional[Dict[str, Any]] = None,
    quantization: str = "nf4",
    extra_resume_tags: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Executa avaliação em lote com persistência incremental JSONL por `note_id`
    e retomada automática após desconexão/falha de GPU.
    """
    m_info = ALL_MODELS_REGISTRY[model_key]
    eff_repr = m_info.get("recommended_input_mode", "full_8k") if input_representation == "auto" else input_representation
    heur = HeuristicQualityEvaluator()
    scoring = QualityScoringEngine()

    judge = LLMClinicalJudge(
        backend=backend,
        model_key=model_key,
        ollama_url=ollama_url,
        input_representation=eff_repr,
        checkpoint_dir=checkpoint_dir,
        allow_mock_fallback=False,
        prompt_mode=prompt_mode,
        inject_fact_sheet=inject_fact_sheet,
        checkpoint_tag=checkpoint_tag,
    )

    ckpt_file = judge._get_checkpoint_file()
    if not resume and ckpt_file.exists():
        ckpt_file.unlink()

    cached_map = judge.load_processed_checkpoints_map(skip_inference_errors=True) if resume else {}
    if resume and extra_resume_tags:
        for alt_tag in extra_resume_tags:
            if not alt_tag or alt_tag == checkpoint_tag:
                continue
            alt_judge = LLMClinicalJudge(
                backend=backend,
                model_key=model_key,
                ollama_url=ollama_url,
                input_representation=eff_repr,
                checkpoint_dir=checkpoint_dir,
                allow_mock_fallback=False,
                prompt_mode=prompt_mode,
                inject_fact_sheet=inject_fact_sheet,
                checkpoint_tag=alt_tag,
            )
            alt_map = alt_judge.load_processed_checkpoints_map(skip_inference_errors=True)
            needed_nids = {str(n_item["note_id"]) for n_item in notes}
            for nid_k, ev_val in alt_map.items():
                if nid_k not in cached_map:
                    cached_map[nid_k] = ev_val
                    # Propaga para o checkpoint primário apenas os IDs necessários no lote atual
                    if nid_k in needed_nids:
                        judge._save_checkpoint(nid_k, ev_val)

    if hf_cache is not None and len(cached_map) < len(notes):
        _maybe_attach_hf_pipeline(judge, hf_cache, quantization=quantization)

    records_out: List[Dict[str, Any]] = []
    latencies: List[float] = []
    resumed_count = 0
    fresh_count = 0
    vram_peaks: List[float] = []

    for item in notes:
        nid = str(item["note_id"])
        txt = str(item["text"])
        h_res = heur.evaluate_document(txt)

        if nid in cached_map:
            j_res = cached_map[nid]
            resumed_count += 1
        else:
            t0 = time.perf_counter()
            j_res = judge.evaluate(txt, heuristic_context=h_res if inject_fact_sheet else None, note_id=nid)
            latencies.append(time.perf_counter() - t0)
            fresh_count += 1
            if backend == "transformers":
                if j_res.get("telemetry", {}).get("inference_error"):
                    gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        sc_mode = "hybrid" if (prompt_mode == "checklist" and inject_fact_sheet) else "judge_only"
        sc_res = scoring.calculate_integrated_score(h_res, j_res, scoring_mode=sc_mode)

        telem = j_res.get("telemetry", {})
        vram_peaks.append(float(telem.get("gpu_peak_vram_mb", 0.0)))

        records_out.append({
            "note_id": nid,
            "subject_id": item.get("subject_id", nid),
            "stratum": item.get("preliminary_stratum", "E1"),
            "ipw_weight": float(item.get("ipw_weight", 1.0)),
            "word_count": int(item.get("word_count", len(txt.split()))),
            "cq_ds": sc_res["cq_ds_index"],
            "judge_only_cq_ds": sc_res["judge_only_cq_ds_index"],
            "layer12_cq_ds": sc_res["layer12_only_cq_ds_index"],
            "tier": sc_res["tier"],
            "critical_safety_flag": sc_res["critical_safety_flag"],
            "json_status": telem.get("json_parse_status", "native_valid"),
            "inference_error": bool(telem.get("inference_error", False)),
            "grounding_audit": j_res.get("evidence_grounding_audit", {}),
            "evaluation": j_res,  # Mantido apenas em memória para agregação DUA-segura
        })

    run_meta = {
        "model_key": model_key,
        "checkpoint_file": str(ckpt_file),
        "total_notes": len(notes),
        "resumed_from_checkpoint": resumed_count,
        "newly_evaluated": fresh_count,
        "mean_fresh_latency_s": round(float(np.mean(latencies)), 4) if latencies else 0.0,
        "p95_fresh_latency_s": round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0,
        "peak_gpu_vram_mb": round(float(max(vram_peaks)) if vram_peaks else 0.0, 1),
    }
    return records_out, run_meta


# ==============================================================================
# FASES DE EXECUÇÃO EXPERIMENTAL
# ==============================================================================

def _aggregate_grounding_metrics(valid_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Agrega Literal Grounding Rate corretamente sem penalizar notas aprovadas sem achados
    (total_findings == 0), reportando taxas macro (por nota com >=1 achado) e micro (por achado).
    """
    recs_with_findings = [
        r for r in valid_recs if int(r.get("grounding_audit", {}).get("total_findings", 0)) > 0
    ]
    total_findings_reported = sum(
        int(r.get("grounding_audit", {}).get("total_findings", 0)) for r in valid_recs
    )
    total_grounded = sum(
        int(r.get("grounding_audit", {}).get("grounded_findings_count", 0)) for r in valid_recs
    )
    pol_mism = sum(
        int(r.get("grounding_audit", {}).get("polarity_mismatch_count", 0)) for r in valid_recs
    )

    if recs_with_findings:
        macro_rates = [
            float(r["grounding_audit"].get("literal_grounding_rate_pct", 0.0))
            for r in recs_with_findings
        ]
        macro_rate_pct: Optional[float] = round(float(np.mean(macro_rates)), 1)
    else:
        macro_rate_pct = None

    micro_rate_pct: Optional[float] = (
        round(total_grounded / total_findings_reported * 100.0, 1)
        if total_findings_reported > 0
        else None
    )

    sens_pct: Dict[str, Optional[float]] = {}
    for th_key in ("0.80", "0.85", "0.90"):
        if total_findings_reported > 0:
            grounded_th = sum(
                int(
                    r.get("grounding_audit", {})
                    .get("threshold_sensitivity", {})
                    .get(th_key, {})
                    .get("grounded_count", 0)
                )
                for r in valid_recs
            )
            sens_pct[th_key] = round(grounded_th / total_findings_reported * 100.0, 1)
        else:
            sens_pct[th_key] = None

    return {
        "notes_with_findings_n": len(recs_with_findings),
        "total_findings_reported": total_findings_reported,
        "total_grounded_findings": total_grounded,
        "literal_grounding_rate_pct": macro_rate_pct,
        "literal_grounding_micro_rate_pct": micro_rate_pct,
        "polarity_mismatch_total": pol_mism,
        "grounding_threshold_sensitivity_pct": sens_pct,
    }


def run_phase_pilot_20(
    cohorts: Dict[str, List[Dict[str, Any]]],
    models: List[str],
    backend: str,
    checkpoint_dir: Path,
    resume: bool,
    ollama_url: str,
    hf_cache: Dict[str, Any],
    quantization: str = "nf4",
) -> Dict[str, Any]:
    pilot_notes = cohorts["pilot_20"]
    by_model: Dict[str, Any] = {}
    for mk in models:
        recs, meta = evaluate_batch_resumable(
            pilot_notes,
            model_key=mk,
            backend=backend,
            checkpoint_dir=checkpoint_dir,
            checkpoint_tag="pilot_20",
            resume=resume,
            ollama_url=ollama_url,
            hf_cache=hf_cache,
            quantization=quantization,
        )
        n_total = len(recs)
        valid_recs = [r for r in recs if r["json_status"] in {"native_valid", "repaired"} and not r["inference_error"]]
        n_valid = len(valid_recs)
        n_fail = n_total - n_valid
        native_pct = round(sum(1 for r in recs if r["json_status"] == "native_valid") / max(1, n_total) * 100.0, 1)
        repaired_pct = round(sum(1 for r in recs if r["json_status"] == "repaired") / max(1, n_total) * 100.0, 1)
        fail_pct = round(n_fail / max(1, n_total) * 100.0, 1)
        ground_diag = _aggregate_grounding_metrics(valid_recs)

        lat = meta["mean_fresh_latency_s"] or np.mean([r["evaluation"]["telemetry"].get("latency_seconds", 0.0) for r in recs])
        hit_max_tok_cnt = sum(
            1 for r in recs if r["evaluation"].get("telemetry", {}).get("hit_max_new_tokens")
        )
        parse_err_samples = [
            r["evaluation"].get("telemetry", {}).get("json_parse_error_detail")
            for r in recs
            if r["evaluation"].get("telemetry", {}).get("json_parse_error_detail")
        ][:5]
        by_model[mk] = {
            **meta,
            "complete_case_n": n_valid,
            "json_unrecoverable_count": n_fail,
            "json_unrecoverable_rate_pct": fail_pct,
            "native_valid_json_rate_pct": native_pct,
            "repaired_json_rate_pct": repaired_pct,
            "json_adherence_valid_pct": round(native_pct + repaired_pct, 1),
            "hit_max_new_tokens_count": hit_max_tok_cnt,
            "parse_error_details_sample": parse_err_samples,
            **ground_diag,
            "mean_cq_ds": round(float(np.mean([r["cq_ds"] for r in recs])), 2) if recs else 0.0,
            "mean_cq_ds_valid_only": round(float(np.mean([r["cq_ds"] for r in valid_recs])), 2) if valid_recs else 0.0,
            "projected_hours": {
                "ablation_50_per_cfg_h": round(lat * 50.0 / 3600.0, 3),
                "degradation_100_21calls_h": round(lat * 100.0 * 21.0 / 3600.0, 2),
                "retest_20_2runs_h": round(lat * 40.0 / 3600.0, 3),
                "cohort_200_h": round(lat * 200.0 / 3600.0, 2),
                "full_500_h": round(lat * 500.0 / 3600.0, 2),
            },
        }
    return {"phase": "pilot_20", "n_notes": len(pilot_notes), "quantization_mode": quantization, "by_model": by_model}


def run_phase_ablation_50(
    cohorts: Dict[str, List[Dict[str, Any]]],
    models: List[str],
    backend: str,
    checkpoint_dir: Path,
) -> Dict[str, Any]:
    suite = AblationBenchmarkSuite(output_dir=checkpoint_dir)
    notes_50 = cohorts["ablation_50"]
    arch_4way = suite.run_architecture_ablation_4way(
        notes=notes_50,
        model_keys=models,
        backend=backend,
        save_checkpoints=True,
    )
    wide_models = [m for m in models if ALL_MODELS_REGISTRY.get(m, {}).get("operational_num_ctx", 8192) >= 8192]
    if len(wide_models) < 2:
        wide_models = ["qwen25_7b", "llama3_8b"]
    input_cross = suite.run_cross_model_input_ablation(
        notes=notes_50,
        wide_8k_model_keys=wide_models[:2],
        include_biomistral_2k=("biomistral_7b" in ALL_MODELS_REGISTRY),
        backend=backend,
        save_checkpoints=True,
    )
    return {
        "phase": "ablation_50",
        "n_notes": len(notes_50),
        "architecture_ablation_4way": arch_4way,
        "cross_model_input_ablation": input_cross,
    }


def run_phase_degradation_100(
    cohorts: Dict[str, List[Dict[str, Any]]],
    model_key: str,
    backend: str,
    checkpoint_dir: Path,
    hf_cache: Optional[Dict[str, Any]] = None,
    resume: bool = True,
    quantization: str = "nf4",
) -> Dict[str, Any]:
    if hf_cache is not None:
        _ensure_hf_model_loaded(model_key, backend, hf_cache, quantization=quantization)
    suite = AblationBenchmarkSuite(output_dir=checkpoint_dir)
    notes_100 = cohorts["degradation_100"]
    dose_resp = suite.run_paired_dose_response_degradation(
        notes=notes_100,
        backend=backend,
        model_key=model_key,
        rates=(0.05, 0.15, 0.30),
        checkpoint_file=checkpoint_dir / f"checkpoint_{model_key}_degradation_100.jsonl",
        resume=resume,
    )
    len_neutral = suite.run_controlled_length_perturbation_test(
        notes=notes_100,
        model_key=model_key,
        backend=backend,
        added_words=300,
        equivalence_margin=3.0,
        checkpoint_file=checkpoint_dir / f"checkpoint_{model_key}_neutral_length_100.jsonl",
        resume=resume,
    )
    return {
        "phase": "degradation_100",
        "n_notes": len(notes_100),
        "model_key": model_key,
        "paired_dose_response_degradation": dose_resp,
        "controlled_neutral_length_test": len_neutral,
    }


def run_phase_retest_20(
    cohorts: Dict[str, List[Dict[str, Any]]],
    models: Union[str, List[str]],
    backend: str,
    checkpoint_dir: Path,
    hf_cache: Optional[Dict[str, Any]] = None,
    resume: bool = True,
    resolved_revisions: Optional[Dict[str, str]] = None,
    quantization: str = "nf4",
) -> Dict[str, Any]:
    model_list = [models] if isinstance(models, str) else list(models)
    suite = AblationBenchmarkSuite(output_dir=checkpoint_dir)
    notes_20 = cohorts["retest_20"]
    by_model: Dict[str, Any] = {}
    for mk in model_list:
        if hf_cache is not None:
            _ensure_hf_model_loaded(
                mk, backend, hf_cache, resolved_revisions=resolved_revisions, quantization=quantization
            )
        retest_res = suite.run_test_retest_determinism(
            notes=notes_20,
            model_key=mk,
            backend=backend,
            n_notes=len(notes_20),
            save_checkpoints=True,
            resume=resume,
        )
        retest_res["resolved_model_revision"] = _RESOLVED_HF_REVISIONS.get(
            mk, ALL_MODELS_REGISTRY.get(mk, {}).get("revision", "main")
        )
        by_model[mk] = retest_res

    out: Dict[str, Any] = {
        "phase": "retest_20",
        "n_notes": len(notes_20),
        "quantization_mode": quantization,
        "models_retested": model_list,
        "by_model": by_model,
    }
    if len(model_list) == 1:
        out.update(by_model[model_list[0]])
    return out


def _consolidate_full_500_from_checkpoints(
    notes_cohort: List[Dict[str, Any]],
    ckpt_dir: Path,
    model_keys: List[str],
    fallback_evals_by_model: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    checkpoint_tag: str = "full_500",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Reconstrói o manifesto DUA-seguro de 100 trechos para auditoria manual e calcula
    a interseção comum de notas válidas entre modelos a partir de TODOS os checkpoints
    da coorte presentes (evitando sobrescrita entre sessões incrementais).
    """
    registry_order = list(ALL_MODELS_REGISTRY.keys())
    ordered_models = [m for m in registry_order if m in model_keys] + [
        m for m in sorted(model_keys) if m not in registry_order
    ]

    notes_by_id = {str(n["note_id"]): n for n in notes_cohort}
    audit_evals_pool: List[Dict[str, Any]] = []
    valid_evals_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for mk in ordered_models:
        eval_by_nid: Dict[str, Dict[str, Any]] = {}
        ckpt_file = ckpt_dir / f"checkpoint_{mk}_{checkpoint_tag}.jsonl"
        if ckpt_file.exists():
            with open(ckpt_file, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        nid = rec.get("note_id")
                        ev = rec.get("evaluation")
                        if nid is None or not isinstance(ev, dict):
                            continue
                        nid_s = str(nid)
                        telem = ev.get("telemetry", {})
                        is_err = bool(telem.get("inference_error")) or (
                            str(ev.get("clinical_verdict", "")).upper() == "INFERENCE_ERROR"
                        )
                        if nid_s not in eval_by_nid or not is_err:
                            eval_by_nid[nid_s] = ev
                    except Exception:
                        continue
        elif fallback_evals_by_model and mk in fallback_evals_by_model:
            for ev in fallback_evals_by_model[mk]:
                nid_s = str(ev.get("note_id", ""))
                if nid_s:
                    eval_by_nid[nid_s] = ev

        valid_map: Dict[str, Dict[str, Any]] = {}
        for nid_s, ev in eval_by_nid.items():
            ev_rec = dict(ev)
            ev_rec["note_id"] = nid_s
            audit_evals_pool.append(ev_rec)

            telem = ev.get("telemetry", {})
            parse_st = str(telem.get("json_parse_status", "native_valid"))
            is_valid = (
                parse_st in {"native_valid", "repaired"}
                and not bool(telem.get("inference_error", False))
                and bool(telem.get("json_adherence_valid", True))
                and str(ev.get("clinical_verdict", "")).upper() != "INFERENCE_ERROR"
            )
            if is_valid:
                valid_map[nid_s] = ev
        valid_evals_by_model[mk] = valid_map

    audit_manifest = LLMClinicalJudge.sample_evidence_snippets_for_manual_audit(
        audit_evals_pool, n_snippets=100, seed=42, include_text_for_local_citi_only=False
    )

    valid_id_sets = {
        mk: set(valid_evals_by_model.get(mk, {}).keys()) & set(notes_by_id.keys())
        for mk in ordered_models
    }
    models_with_valid = [mk for mk in ordered_models if len(valid_id_sets[mk]) > 0]
    common_valid_ids = (
        sorted(set.intersection(*(valid_id_sets[mk] for mk in models_with_valid)))
        if models_with_valid
        else []
    )
    strict_all_n = (
        len(set.intersection(*(valid_id_sets[mk] for mk in ordered_models)))
        if ordered_models
        else 0
    )

    mean_cq_ds_common: Dict[str, float] = {}
    ipw_cq_ds_common: Dict[str, float] = {}
    if common_valid_ids and models_with_valid:
        heur = HeuristicQualityEvaluator()
        scoring = _ScoreEngine()
        h_cache = {
            nid: heur.evaluate_document(str(notes_by_id[nid]["text"]))
            for nid in common_valid_ids
        }
        common_weights = np.array(
            [float(notes_by_id[nid].get("ipw_weight", 1.0)) for nid in common_valid_ids],
            dtype=float,
        )
        w_sum = max(1e-9, float(np.sum(common_weights)))
        for mk in models_with_valid:
            sc_vals = np.array(
                [
                    scoring.calculate_integrated_score(h_cache[nid], valid_evals_by_model[mk][nid])["cq_ds_index"]
                    for nid in common_valid_ids
                ],
                dtype=float,
            )
            mean_cq_ds_common[mk] = round(float(np.mean(sc_vals)), 2)
            ipw_cq_ds_common[mk] = round(float(np.sum(sc_vals * common_weights) / w_sum), 2)

    cross_intersection = {
        "models_present": ordered_models,
        "models_with_valid_cases": models_with_valid,
        "strict_all_models_common_valid_n": strict_all_n,
        "common_valid_note_ids_n": len(common_valid_ids),
        "mean_cq_ds_on_common_valid_by_model": mean_cq_ds_common,
        "ipw_cq_ds_on_common_valid_by_model": ipw_cq_ds_common,
    }
    return audit_manifest, cross_intersection


def _run_phase_cohort_eval(
    phase_name: str,
    notes_cohort: List[Dict[str, Any]],
    models: List[str],
    backend: str,
    checkpoint_dir: Path,
    resume: bool,
    ollama_url: str,
    hf_cache: Dict[str, Any],
    quantization: str = "nf4",
    extra_resume_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    cohort_sha = hashlib.sha256(
        "|".join(str(n["note_id"]) for n in notes_cohort).encode("utf-8")
    ).hexdigest()
    summary_by_model: Dict[str, Any] = {}
    fallback_evals_by_model: Dict[str, List[Dict[str, Any]]] = {}

    for mk in models:
        recs, meta = evaluate_batch_resumable(
            notes_cohort,
            model_key=mk,
            backend=backend,
            checkpoint_dir=checkpoint_dir,
            checkpoint_tag=phase_name,
            resume=resume,
            ollama_url=ollama_url,
            hf_cache=hf_cache,
            quantization=quantization,
            extra_resume_tags=extra_resume_tags,
        )
        from scipy import stats as scipy_stats

        n_total = len(recs)
        valid_recs = [
            r for r in recs
            if r["json_status"] in {"native_valid", "repaired"} and not r["inference_error"]
        ]
        n_valid = len(valid_recs)
        n_fail = n_total - n_valid
        fail_pct = round(n_fail / max(1, n_total) * 100.0, 2)
        native_pct = round(sum(1 for r in recs if r["json_status"] == "native_valid" and not r["inference_error"]) / max(1, n_total) * 100.0, 1)
        repaired_pct = round(sum(1 for r in recs if r["json_status"] == "repaired" and not r["inference_error"]) / max(1, n_total) * 100.0, 1)

        v_scores = np.array([r["cq_ds"] for r in valid_recs], dtype=float)
        v_weights = np.array([r["ipw_weight"] for r in valid_recs], dtype=float)
        v_subj = [r["subject_id"] for r in valid_recs]
        v_strata = [r["stratum"] for r in valid_recs]

        ci_unw_lo, ci_unw_hi = compute_bootstrap_ci(
            v_scores, cluster_ids=v_subj, strata=v_strata, n_bootstraps=5000, ci=0.95, method="bca"
        ) if n_valid else (0.0, 0.0)
        ci_ipw_lo, ci_ipw_hi = compute_bootstrap_ci(
            v_scores, cluster_ids=v_subj, strata=v_strata, weights=v_weights, n_bootstraps=5000, ci=0.95, method="bca"
        ) if n_valid else (0.0, 0.0)
        ipw_mean = float(np.sum(v_scores * v_weights) / max(1e-9, np.sum(v_weights))) if n_valid else 0.0

        all_penalized_scores = np.array(
            [r["cq_ds"] if (r["json_status"] in {"native_valid", "repaired"} and not r["inference_error"]) else 0.0 for r in recs],
            dtype=float,
        )
        all_weights = np.array([r["ipw_weight"] for r in recs], dtype=float)
        pen_ipw_mean = float(np.sum(all_penalized_scores * all_weights) / max(1e-9, np.sum(all_weights))) if n_total else 0.0

        if n_valid >= 3 and np.std(v_scores) > 1e-9:
            q1_v, med_v, q3_v = np.percentile(v_scores, [25, 50, 75])
            skew_v = round(float(scipy_stats.skew(v_scores)), 3)
        elif n_valid >= 1:
            q1_v = med_v = q3_v = float(np.median(v_scores))
            skew_v = 0.0
        else:
            q1_v = med_v = q3_v = skew_v = 0.0

        tier_counts = {t: sum(1 for r in valid_recs if r["tier"] == t) for t in ["I", "II", "III", "IV"]}
        tier_pcts = {t: round(cnt / max(1, n_valid) * 100.0, 1) for t, cnt in tier_counts.items()}

        ground_diag = _aggregate_grounding_metrics(valid_recs)

        trunc_recs = [r for r in recs if r["evaluation"].get("telemetry", {}).get("was_truncated")]
        trunc_by_stratum: Dict[str, int] = {}
        for r in trunc_recs:
            st_k = str(r.get("stratum", "Unknown"))
            trunc_by_stratum[st_k] = trunc_by_stratum.get(st_k, 0) + 1
        cov_vals = [float(r["evaluation"].get("telemetry", {}).get("coverage_words_pct", 100.0)) for r in recs]
        hit_max_cnt = sum(1 for r in recs if r["evaluation"].get("telemetry", {}).get("hit_max_new_tokens"))

        summary_by_model[mk] = {
            **meta,
            "quantization_mode": quantization,
            "base_family": ALL_MODELS_REGISTRY.get(mk, {}).get("base_family", "Unknown"),
            "resolved_model_revision": _RESOLVED_HF_REVISIONS.get(
                mk, ALL_MODELS_REGISTRY.get(mk, {}).get("revision", "main")
            ),
            "runtime_environment": _collect_runtime_environment(quantization=quantization),
            "bootstrap_method": "stratified_cluster_bca",
            "bootstrap_replicates": 5000,
            "complete_case_n": n_valid,
            "json_unrecoverable_count": n_fail,
            "json_unrecoverable_rate_pct": fail_pct,
            "eligible_for_committee": bool(fail_pct <= 5.0),
            "native_valid_json_rate_pct": native_pct,
            "repaired_json_rate_pct": repaired_pct,
            "json_adherence_valid_pct": round(native_pct + repaired_pct, 1),
            "hit_max_new_tokens_count": hit_max_cnt,
            "truncated_count": len(trunc_recs),
            "truncated_by_stratum": trunc_by_stratum,
            "mean_coverage_words_pct": round(float(np.mean(cov_vals)), 2) if cov_vals else 100.0,
            "cq_ds_unweighted_mean": round(float(np.mean(v_scores)), 2) if n_valid else 0.0,
            "cq_ds_unweighted_std": round(float(np.std(v_scores)), 2) if n_valid else 0.0,
            "cq_ds_unweighted_bca_95ci": [ci_unw_lo, ci_unw_hi],
            "cq_ds_ipw_weighted_mean": round(ipw_mean, 2),
            "cq_ds_ipw_bca_95ci": [ci_ipw_lo, ci_ipw_hi],
            "cq_ds_cluster_bootstrap_95ci": [ci_ipw_lo, ci_ipw_hi],
            "cq_ds_penalized_sensitivity_mean": round(float(np.mean(all_penalized_scores)), 2) if n_total else 0.0,
            "cq_ds_penalized_ipw_mean": round(pen_ipw_mean, 2),
            "distribution_and_polarization": {
                "median": round(float(med_v), 2),
                "iqr": round(float(q3_v - q1_v), 2),
                "q1": round(float(q1_v), 2),
                "q3": round(float(q3_v), 2),
                "skewness": skew_v,
                "floor_pct_lt_50": round(float(np.mean(v_scores < 50.0) * 100.0), 1) if n_valid else 0.0,
                "ceiling_pct_ge_85": round(float(np.mean(v_scores >= 85.0) * 100.0), 1) if n_valid else 0.0,
                "tier_distribution_pct": tier_pcts,
            },
            **ground_diag,
            "critical_safety_flag_pct": round(
                sum(1 for r in valid_recs if r["critical_safety_flag"]) / max(1, n_valid) * 100.0, 1
            ),
        }
        mk_evals: List[Dict[str, Any]] = []
        for r in recs:
            ev_rec = dict(r["evaluation"])
            ev_rec["note_id"] = r["note_id"]
            mk_evals.append(ev_rec)
        fallback_evals_by_model[mk] = mk_evals

    audit_manifest, cross_intersection = _consolidate_full_500_from_checkpoints(
        notes_cohort,
        checkpoint_dir,
        list(summary_by_model.keys()),
        fallback_evals_by_model=fallback_evals_by_model,
        checkpoint_tag=phase_name,
    )

    sha_key = "cohort_200_note_ids_sha256" if phase_name == "cohort_200" else "cohort_500_note_ids_sha256"
    out_rep: Dict[str, Any] = {
        "phase": phase_name,
        "n_notes": len(notes_cohort),
        "quantization_mode": quantization,
        sha_key: cohort_sha,
        "model_family_diversity_note": MODEL_FAMILY_DIVERSITY_NOTE,
        "by_model": summary_by_model,
        "cross_model_valid_intersection": cross_intersection,
        "manual_grounding_audit_manifest_100": audit_manifest,
    }
    if phase_name == "cohort_200":
        stratum_counts: Dict[str, int] = {}
        for n_item in notes_cohort:
            st = str(n_item.get("preliminary_stratum", "Unknown"))
            stratum_counts[st] = stratum_counts.get(st, 0) + 1
        out_rep["includes_all_human_50"] = True
        out_rep["stratum_counts"] = stratum_counts
    return out_rep


def run_phase_full_500(
    cohorts: Dict[str, List[Dict[str, Any]]],
    models: List[str],
    backend: str,
    checkpoint_dir: Path,
    resume: bool,
    ollama_url: str,
    hf_cache: Dict[str, Any],
    quantization: str = "nf4",
) -> Dict[str, Any]:
    return _run_phase_cohort_eval(
        phase_name="full_500",
        notes_cohort=cohorts["full_500"],
        models=models,
        backend=backend,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        ollama_url=ollama_url,
        hf_cache=hf_cache,
        quantization=quantization,
        extra_resume_tags=["cohort_200"],
    )


def run_phase_cohort_200(
    cohorts: Dict[str, List[Dict[str, Any]]],
    models: List[str],
    backend: str,
    checkpoint_dir: Path,
    resume: bool,
    ollama_url: str,
    hf_cache: Dict[str, Any],
    quantization: str = "nf4",
) -> Dict[str, Any]:
    return _run_phase_cohort_eval(
        phase_name="cohort_200",
        notes_cohort=cohorts["cohort_200"],
        models=models,
        backend=backend,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        ollama_url=ollama_url,
        hf_cache=hf_cache,
        quantization=quantization,
        extra_resume_tags=["full_500"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orquestrador em Fases para Experimentos GPU (Artigo SBC)")
    parser.add_argument(
        "--phase",
        type=str,
        default="pilot_20",
        choices=["pilot_20", "ablation_50", "degradation_100", "retest_20", "cohort_200", "full_500", "all"],
        help="Fase executável do protocolo experimental.",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default="nf4",
        choices=["nf4", "int8", "bf16", "fp16"],
        help="Modo de precisão/quantização para backend transformers (nf4=4-bit padrão v5, bf16=nativo sem quantização v6b).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="mock",
        choices=["mock", "ollama", "transformers"],
        help="Backend de inferência LLM.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Lista de modelos do registry (padrão: todos os 5 modelos em pilot/full, qwen25_7b + llama3_8b em ablation).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR / "gpu_experiments"),
        help="Diretório de saída dos relatórios agregados (DUA-seguro).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Diretório para arquivos .jsonl incrementais por note_id.",
    )
    parser.add_argument("--resume", action="store_true", help="Ativa retomada automática (comportamento padrão; alias explícito).")
    parser.add_argument("--no-resume", action="store_true", help="Desativa retomada automática e reinicia checkpoints da fase.")
    parser.add_argument("--use-synthetic", action="store_true", help="Usa fixtures sintéticas em vez dos parquets do MIMIC-IV.")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Apenas exibe plano e tamanhos de coorte sem rodar inferência.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_reproducibility(seed=args.seed)
    out_dir = Path(args.output_dir)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume = not args.no_resume

    cohorts = load_frozen_cohorts(use_synthetic=args.use_synthetic, seed=args.seed)
    all_models = list(OPEN_MODELS_REGISTRY.keys())
    selected_models = args.models if args.models else all_models
    primary_model = selected_models[0]

    print(
        f"[GPU-RUNNER] phase={args.phase} | backend={args.backend} | quant={args.quantization} "
        f"| source={cohorts['source_mode']} | models={selected_models} | resume={resume}"
    )

    if args.dry_run:
        plan_info = {
            k: len(v) for k, v in cohorts.items() if isinstance(v, list)
        }
        print(f"[DRY-RUN] Tamanhos de coorte carregados: {plan_info}")
        return

    phases_to_run = (
        ["pilot_20", "ablation_50", "degradation_100", "retest_20", "full_500"]
        if args.phase == "all"
        else [args.phase]
    )

    _RESOLVED_HF_REVISIONS.clear()
    resolved_revisions: Dict[str, str] = {
        mk: str(ALL_MODELS_REGISTRY[mk].get("revision", "main"))
        for mk in selected_models
        if mk in ALL_MODELS_REGISTRY
    }
    hf_cache: Dict[str, Any] = LLMClinicalJudge._HF_PIPELINE_CACHE
    if args.backend == "transformers":
        LLMClinicalJudge._HF_LOADER_CALLBACK = staticmethod(
            lambda mk: _ensure_hf_model_loaded(
                mk,
                "transformers",
                hf_cache,
                resolved_revisions=resolved_revisions,
                quantization=args.quantization,
            )
        )
    master_report: Dict[str, Any] = {
        "backend": args.backend,
        "quantization_mode": args.quantization,
        "source_mode": cohorts["source_mode"],
        "models_requested": selected_models,
        "resume_enabled": resume,
        "runtime_environment": _collect_runtime_environment(quantization=args.quantization),
        "resolved_model_revisions": resolved_revisions,
        "phases": {},
    }

    for ph in phases_to_run:
        t0 = time.perf_counter()
        if ph == "pilot_20":
            res = run_phase_pilot_20(
                cohorts, selected_models, args.backend, ckpt_dir, resume, args.ollama_url, hf_cache, quantization=args.quantization
            )
        elif ph == "ablation_50":
            ab_models = args.models if args.models else ["qwen25_7b", "llama3_8b"]
            res = run_phase_ablation_50(cohorts, ab_models, args.backend, ckpt_dir)
        elif ph == "degradation_100":
            res = run_phase_degradation_100(
                cohorts, primary_model, args.backend, ckpt_dir, hf_cache=hf_cache, resume=resume, quantization=args.quantization
            )
        elif ph == "retest_20":
            rt_models = args.models if args.models else ["qwen25_7b", "llama3_8b"]
            res = run_phase_retest_20(
                cohorts,
                rt_models,
                args.backend,
                ckpt_dir,
                hf_cache=hf_cache,
                resume=resume,
                resolved_revisions=resolved_revisions,
                quantization=args.quantization,
            )
        elif ph == "cohort_200":
            res = run_phase_cohort_200(
                cohorts, selected_models, args.backend, ckpt_dir, resume, args.ollama_url, hf_cache, quantization=args.quantization
            )
        elif ph == "full_500":
            res = run_phase_full_500(
                cohorts, selected_models, args.backend, ckpt_dir, resume, args.ollama_url, hf_cache, quantization=args.quantization
            )
        else:
            continue

        resolved_revisions.update(_RESOLVED_HF_REVISIONS)
        res["wall_clock_seconds"] = round(time.perf_counter() - t0, 3)

        ph_out = out_dir / f"report_{ph}.json"
        if ph in {"full_500", "cohort_200"} and resume and ph_out.exists():
            try:
                prev_rep = json.loads(ph_out.read_text(encoding="utf-8"))
                if isinstance(prev_rep, dict) and isinstance(prev_rep.get("by_model"), dict):
                    res["by_model"] = {**prev_rep["by_model"], **res["by_model"]}
                    audit_manifest, cross_intersection = _consolidate_full_500_from_checkpoints(
                        cohorts[ph],
                        ckpt_dir,
                        list(res["by_model"].keys()),
                        checkpoint_tag=ph,
                    )
                    res["manual_grounding_audit_manifest_100"] = audit_manifest
                    res["cross_model_valid_intersection"] = cross_intersection
            except Exception:
                pass
        elif ph == "retest_20" and resume and ph_out.exists():
            try:
                prev_rep = json.loads(ph_out.read_text(encoding="utf-8"))
                if isinstance(prev_rep, dict) and isinstance(prev_rep.get("by_model"), dict):
                    res["by_model"] = {**prev_rep["by_model"], **res["by_model"]}
                    res["models_retested"] = list(res["by_model"].keys())
            except Exception:
                pass

        master_report["phases"][ph] = res

        with open(ph_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[OK] Fase '{ph}' concluída em {res['wall_clock_seconds']}s -> {ph_out}")

    master_out = out_dir / f"experiment_summary_{args.phase}.json"
    merged_revs = dict(resolved_revisions)
    env_by_model: Dict[str, Any] = {mk: master_report["runtime_environment"] for mk in selected_models}
    if resume and master_out.exists():
        try:
            prev_master = json.loads(master_out.read_text(encoding="utf-8"))
            if isinstance(prev_master, dict):
                merged_revs = {**prev_master.get("resolved_model_revisions", {}), **merged_revs}
                env_by_model = {**prev_master.get("runtime_environment_by_model", {}), **env_by_model}
        except Exception:
            pass
    master_report["resolved_model_revisions"] = merged_revs
    master_report["runtime_environment_by_model"] = env_by_model
    with open(master_out, "w", encoding="utf-8") as f:
        json.dump(master_report, f, indent=2, ensure_ascii=False)
    print(f"[OK] Relatório mestre DUA-seguro salvo em: {master_out}")


if __name__ == "__main__":
    main()
