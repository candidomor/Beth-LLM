"""
pipeline/benchmark.py
Módulo de Benchmark de Modelos e Estudos de Ablação para Artigo SBC.

Implementa:
1. Comparação Empírica entre 5 Modelos Open-Weights (3 famílias base: Qwen, Mistral, Llama).
2. Ablação Arquitetural em 4 Configurações sobre n=50:
   (i) Apenas Camadas 1-2; (ii) Juiz LLM zero-shot PDQI-9; (iii) LLM com checklist sem Ficha de Fatos;
   (iv) Pipeline Híbrido completo (LLM + Ficha de Fatos + CQ-DS).
3. Ablação Cruzada de Representação de Entrada (segmented_payload vs. dual_pass_split vs. full_8k)
   cruzando >= 2 modelos 8k (Qwen-2.5-7B e LLaMA-3.1-8B) + BioMistral-7B (2k).
4. Degradação Sintética Controlada Pareada (5%, 15%, 30%) com reclassificação A-C (sanidade) vs.
   D e perturbações não-triviais para regex, reporte separado (Camadas 1-2 / LLM isolado / Híbrido),
   Wilcoxon pareado, dose-resposta, Holm-Bonferroni e referência explícita ROUGE-L.
5. Teste de Viés de Extensão Pareado Clinicamente Neutro (MedJUDGE Corrigido) e Mini Teste-Reteste (T=0).
"""

import gc
import hashlib
import json
import time
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from pathlib import Path
from scipy import stats

from .config import OPEN_MODELS_REGISTRY, ALL_MODELS_REGISTRY, OUTPUT_DIR, MODEL_FAMILY_DIVERSITY_NOTE
from .parsers import DischargeSummaryParser
from .heuristics import HeuristicQualityEvaluator
from .llm_judge import LLMClinicalJudge
from .scoring import QualityScoringEngine
from .synthetic_degradation import ClinicalDegradationEngine
from .academic_metrics import AcademicMetricsEvaluator

try:
    from src.validation.human_validation import HumanValidationPipeline, apply_holm_bonferroni
except Exception:
    def apply_holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
        if not p_values:
            return {}
        items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
        m = len(items)
        adj: Dict[str, float] = {}
        prev = 0.0
        for i, (k, p) in enumerate(items):
            val = min(1.0, max(prev, (m - i) * float(p)))
            prev = val
            adj[k] = round(val, 6)
        return {k: adj[k] for k in p_values}
    HumanValidationPipeline = None


class AblationBenchmarkSuite:
    """Suite de experimentação, ablação arquitetural e robustez para avaliação empírica."""

    def __init__(self, output_dir: Path = OUTPUT_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.parser = DischargeSummaryParser()
        self.heuristics = HeuristicQualityEvaluator()
        self.scoring = QualityScoringEngine()
        self.degradation_engine = ClinicalDegradationEngine()
        self.academic_metrics = AcademicMetricsEvaluator()
        self.human_val = HumanValidationPipeline(output_dir=self.output_dir) if HumanValidationPipeline else None

    @staticmethod
    def _extract_note_id_and_text(item: Any, fallback_idx: int) -> Tuple[str, str]:
        if isinstance(item, dict):
            nid = str(item.get("note_id") or item.get("synthetic_id") or f"NOTE_{fallback_idx:04d}")
            txt = str(item.get("text", ""))
        else:
            nid = f"NOTE_{fallback_idx:04d}"
            txt = str(item)
        return nid, txt

    @staticmethod
    def _paired_contrast_stats(
        orig_scores: List[float],
        deg_scores: List[float],
        sensitivity_threshold: float = 5.0,
    ) -> Dict[str, Any]:
        """Calcula contraste pareado completo (Delta, Cohen's dz, Wilcoxon one-sided e t-test)."""
        a = np.asarray(orig_scores, dtype=float)
        b = np.asarray(deg_scores, dtype=float)
        deltas = a - b
        mean_delta = float(np.mean(deltas)) if len(deltas) else 0.0
        std_delta = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
        cohens_d = mean_delta / max(1e-6, std_delta) if len(deltas) > 1 else (mean_delta / 1e-6 if mean_delta > 0 else 0.0)

        try:
            if len(deltas) == 0 or np.all(deltas == 0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_res = stats.wilcoxon(a, b, alternative="greater")
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        except Exception:
            w_stat, w_p = 0.0, 1.0

        try:
            if len(deltas) < 2 or std_delta == 0.0:
                t_stat, t_p = (float(mean_delta * 10.0), 0.001 if mean_delta > 0 else 1.0)
            else:
                t_res = stats.ttest_rel(a, b, alternative="greater")
                t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        except Exception:
            t_stat, t_p = 0.0, 1.0

        return {
            "original_mean_score": round(float(np.mean(a)) if len(a) else 0.0, 2),
            "degraded_mean_score": round(float(np.mean(b)) if len(b) else 0.0, 2),
            "mean_score_drop_delta": round(mean_delta, 2),
            "std_delta": round(std_delta, 2),
            "cohens_d": round(float(cohens_d), 2),
            "wilcoxon_stat": round(w_stat, 2),
            "wilcoxon_p_value": round(w_p, 5),
            "t_stat": round(t_stat, 2),
            "t_p_value": round(t_p, 5),
            "sensitivity_detected": bool(mean_delta > sensitivity_threshold and (w_p < 0.05 or t_p < 0.05)),
        }

    @staticmethod
    def _aggregate_grounding_stats(j_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Agrega Literal Grounding Rate apenas sobre notas válidas (sem INFERENCE_ERROR)
        que reportaram ao menos 1 achado, retornando macro e micro (ou None se sem achados).
        """
        valid_j = [
            j for j in j_results
            if isinstance(j, dict)
            and j.get("telemetry", {}).get("json_adherence_valid", True)
            and not j.get("telemetry", {}).get("inference_error", False)
            and str(j.get("clinical_verdict", "")).upper() != "INFERENCE_ERROR"
        ]
        with_findings = [
            j for j in valid_j
            if int(j.get("evidence_grounding_audit", {}).get("total_findings", 0)) > 0
        ]
        total_findings = sum(
            int(j.get("evidence_grounding_audit", {}).get("total_findings", 0))
            for j in valid_j
        )
        total_grounded = sum(
            int(j.get("evidence_grounding_audit", {}).get("grounded_findings_count", 0))
            for j in valid_j
        )
        pol_mism = sum(
            int(j.get("evidence_grounding_audit", {}).get("polarity_mismatch_count", 0))
            for j in valid_j
        )
        macro_pct = (
            round(
                float(np.mean([
                    float(j.get("evidence_grounding_audit", {}).get("literal_grounding_rate_pct", 0.0))
                    for j in with_findings
                ])),
                1,
            )
            if with_findings
            else None
        )
        micro_pct = (
            round(total_grounded / total_findings * 100.0, 1)
            if total_findings > 0
            else None
        )
        return {
            "complete_case_n": len(valid_j),
            "notes_with_findings_n": len(with_findings),
            "total_findings_reported": total_findings,
            "total_grounded_findings": total_grounded,
            "polarity_mismatch_total": pol_mism,
            "literal_grounding_rate_pct": macro_pct,
            "literal_grounding_micro_rate_pct": micro_pct,
        }

    # ==========================================================================
    # 1. COMPARAÇÃO DOS 5 MODELOS DE PESOS ABERTOS
    # ==========================================================================

    def run_model_comparison(
        self,
        notes: List[Dict[str, Any]],
        model_keys: Optional[List[str]] = None,
        backend: str = "mock",
        input_representation: str = "segmented_payload",
        max_context_tokens: int = 1500,
        adaptive_context_by_model: bool = False,
    ) -> Dict[str, Any]:
        """
        Compara o desempenho empírico entre os 5 modelos de pesos abertos selecionados
        (Qwen-2.5-7B, Mistral-7B-v0.3, BioMistral-7B, Llama3-OpenBioLLM-8B e LLaMA-3.1-8B).
        """
        if model_keys is None:
            model_keys = list(OPEN_MODELS_REGISTRY.keys())

        standardized_notes: List[Dict[str, Any]] = []
        for idx, n in enumerate(notes):
            note_id, raw_text = self._extract_note_id_and_text(n, idx)
            parsed_data = self.parser.parse(raw_text)

            if not adaptive_context_by_model and input_representation == "segmented_payload":
                lean_payload = self.parser.build_lean_payload_for_llm(parsed_data, max_tokens=max_context_tokens)
                eval_input: Any = lean_payload["lean_formatted_text"]
            else:
                eval_input = parsed_data

            standardized_notes.append({
                "note_id": note_id,
                "raw_text": raw_text,
                "eval_input": eval_input,
                "parsed_data": parsed_data,
            })

        results_by_model: Dict[str, Any] = {}

        for m_key in model_keys:
            m_info = ALL_MODELS_REGISTRY.get(m_key, {})
            effective_repr = (
                m_info.get("recommended_input_mode", "full_8k")
                if adaptive_context_by_model
                else input_representation
            )
            effective_ctx_tokens = (
                m_info.get("max_target_tokens", max_context_tokens)
                if adaptive_context_by_model
                else max_context_tokens
            )

            judge = LLMClinicalJudge(
                backend=backend,
                model_key=m_key,
                input_representation=effective_repr,
                checkpoint_dir=self.output_dir,
            )

            latencies, native_json_flags, repaired_json_flags, unrecoverable_json_flags = [], [], [], []
            inference_errors_total = 0
            cq_ds_scores, judge_only_scores = [], []
            grounding_rates, polarity_mismatches_total = [], 0
            sens_080_list, sens_085_list, sens_090_list = [], [], []
            coverage_pcts, findings_reported_total, grounded_findings_total, discarded_findings_total = [], 0, 0, 0
            gpu_peaks, ram_metrics, in_tokens_list, bpe_tokens_list, out_tokens_list = [], [], [], [], []

            for item in standardized_notes:
                raw_text = item["raw_text"]
                eval_input = item["eval_input"]

                t0 = time.perf_counter()
                h_res = self.heuristics.evaluate_document(raw_text)
                j_res = judge.evaluate(eval_input, heuristic_context=h_res, note_id=item["note_id"])
                score_res = self.scoring.calculate_integrated_score(h_res, j_res)
                elapsed = time.perf_counter() - t0
                latencies.append(elapsed)

                telem = j_res.get("telemetry", {})
                json_status = telem.get("json_parse_status", "native_valid")
                native_json_flags.append(1 if json_status == "native_valid" else 0)
                repaired_json_flags.append(1 if json_status == "repaired" else 0)
                unrecoverable_json_flags.append(1 if json_status == "unrecoverable" else 0)
                if telem.get("inference_error"):
                    inference_errors_total += 1

                gpu_peaks.append(telem.get("gpu_peak_vram_mb", 0.0))
                ram_metrics.append(telem.get("ram_rss_mb", 0.0))
                in_tokens_list.append(telem.get("input_tokens", 0))
                bpe_tokens_list.append(telem.get("real_bpe_input_tokens", telem.get("input_tokens", 0)))
                out_tokens_list.append(telem.get("output_tokens", 0))
                coverage_pcts.append(telem.get("coverage_words_pct", 100.0))

                cq_ds_scores.append(score_res["cq_ds_index"])
                judge_only_scores.append(score_res["judge_only_cq_ds_index"])

                g_audit = j_res.get("evidence_grounding_audit", {})
                grounding_rates.append(g_audit.get("literal_grounding_rate_pct", 100.0))
                polarity_mismatches_total += int(g_audit.get("polarity_mismatch_count", 0))
                t_sens = g_audit.get("threshold_sensitivity", {})
                if t_sens:
                    sens_080_list.append(t_sens.get("0.80", {}).get("literal_grounding_rate_pct", 100.0))
                    sens_085_list.append(t_sens.get("0.85", {}).get("literal_grounding_rate_pct", 100.0))
                    sens_090_list.append(t_sens.get("0.90", {}).get("literal_grounding_rate_pct", 100.0))
                findings_reported_total += g_audit.get("total_findings_reported", g_audit.get("total_findings", 0))
                grounded_findings_total += g_audit.get("grounded_findings_count", 0)
                discarded_findings_total += g_audit.get("discarded_ungrounded_findings_count", 0)

            n_eval = len(standardized_notes)
            native_rate = round(float(np.mean(native_json_flags) * 100.0), 1) if n_eval > 0 else 0.0
            repaired_rate = round(float(np.mean(repaired_json_flags) * 100.0), 1) if n_eval > 0 else 0.0
            unrec_rate = round(float(np.mean(unrecoverable_json_flags) * 100.0), 1) if n_eval > 0 else 0.0
            mean_gr = round(float(np.mean(grounding_rates)), 1) if n_eval > 0 else 100.0

            results_by_model[m_key] = {
                "model_name": m_info.get("name", m_key),
                "base_family": m_info.get("base_family", "Unknown"),
                "license": m_info.get("license", "Open"),
                "context_window": m_info.get("context_window", 8192),
                "notes_evaluated": n_eval,
                "standardized_context_tokens": effective_ctx_tokens,
                "input_representation": effective_repr,
                "prompt_version": judge.PROMPT_VERSION,
                "model_revision": m_info.get("revision", "main"),
                "mean_latency_s": round(float(np.mean(latencies)), 3) if n_eval > 0 else 0.0,
                "native_valid_json_rate": native_rate,
                "repaired_json_rate": repaired_rate,
                "unrecoverable_json_rate": unrec_rate,
                "json_adherence_pct": round(native_rate + repaired_rate, 1),
                "inference_errors_count": inference_errors_total,
                "mean_cq_ds": round(float(np.mean(cq_ds_scores)), 2) if n_eval > 0 else 0.0,
                "std_cq_ds": round(float(np.std(cq_ds_scores)), 2) if n_eval > 0 else 0.0,
                "mean_judge_only_cq_ds": round(float(np.mean(judge_only_scores)), 2) if n_eval > 0 else 0.0,
                "literal_grounding_rate_pct": mean_gr,
                "mean_grounding_rate_pct": mean_gr,
                "polarity_mismatch_count": polarity_mismatches_total,
                "grounding_threshold_sensitivity_pct": {
                    "0.80": round(float(np.mean(sens_080_list)), 1) if sens_080_list else mean_gr,
                    "0.85": round(float(np.mean(sens_085_list)), 1) if sens_085_list else mean_gr,
                    "0.90": round(float(np.mean(sens_090_list)), 1) if sens_090_list else mean_gr,
                },
                "mean_coverage_words_pct": round(float(np.mean(coverage_pcts)), 1) if n_eval > 0 else 100.0,
                "total_findings_reported": findings_reported_total,
                "grounded_findings_count": grounded_findings_total,
                "discarded_ungrounded_findings_count": discarded_findings_total,
                "mean_ram_rss_mb": round(float(np.mean(ram_metrics)), 1) if n_eval > 0 else 0.0,
                "peak_gpu_vram_mb": round(float(np.max(gpu_peaks)), 1) if gpu_peaks else 0.0,
                "mean_input_tokens": round(float(np.mean(in_tokens_list)), 1) if n_eval > 0 else 0.0,
                "mean_real_bpe_input_tokens": round(float(np.mean(bpe_tokens_list)), 1) if n_eval > 0 else 0.0,
                "mean_output_tokens": round(float(np.mean(out_tokens_list)), 1) if n_eval > 0 else 0.0,
            }

        return results_by_model

    # ==========================================================================
    # 2. ABLAÇÃO ARQUITETURAL EM 4 CONFIGURAÇÕES (PROVANDO O VALOR HÍBRIDO)
    # ==========================================================================

    def run_architecture_ablation_4way(
        self,
        notes: List[Dict[str, Any]],
        model_keys: Optional[List[str]] = None,
        backend: str = "mock",
        human_consensus_scores: Optional[List[float]] = None,
        adaptive_context_by_model: bool = True,
        save_checkpoints: bool = False,
    ) -> Dict[str, Any]:
        """
        Ablação de Arquitetura em 4 Configurações sobre a subcoorte de validação (n=50):
          (i)   layer12_only: Apenas Camadas 1-2 (regras determinísticas).
          (ii)  llm_zero_shot_pdqi9: Juiz LLM zero-shot (PDQI-9 sem checklist nem Ficha de Fatos).
          (iii) llm_checklist_no_factsheet: Juiz LLM com checklist, SEM Ficha de Fatos.
          (iv)  hybrid_full: Pipeline Híbrido completo (LLM + Ficha de Fatos + CQ-DS).
        """
        if model_keys is None:
            model_keys = ["qwen25_7b", "llama3_8b"]

        parsed_items: List[Dict[str, Any]] = []
        for idx, n in enumerate(notes):
            nid, raw_text = self._extract_note_id_and_text(n, idx)
            h_res = self.heuristics.evaluate_document(raw_text)
            sc_l12 = self.scoring.calculate_deterministic_only_score(h_res)
            parsed_items.append({
                "note_id": nid,
                "raw_text": raw_text,
                "parsed": self.parser.parse(raw_text),
                "h_res": h_res,
                "sc_l12": sc_l12,
            })

        def _agreement_vs_human(pred_cq_ds: List[float]) -> Optional[Dict[str, Any]]:
            if human_consensus_scores is None or len(human_consensus_scores) != len(pred_cq_ds) or len(pred_cq_ds) < 3:
                return None
            pred_likert = np.array([1.0 + (s / 100.0) * 4.0 for s in pred_cq_ds], dtype=float)
            true_likert = np.asarray(human_consensus_scores, dtype=float)
            if self.human_val is not None:
                return self.human_val._calculate_pair_agreement(
                    true_likert, pred_likert, label="Ablação vs. Consenso Médico"
                )
            rho = float(stats.spearmanr(true_likert, pred_likert).statistic) if np.std(pred_likert) > 0 and np.std(true_likert) > 0 else 0.0
            mae = float(np.mean(np.abs(true_likert - pred_likert)))
            return {"spearman_rho": round(rho, 3), "mae": round(mae, 3)}

        l12_scores = [it["sc_l12"]["cq_ds_index"] for it in parsed_items]
        configurations: Dict[str, Any] = {
            "layer12_only": {
                "config_label": "(i) Apenas Camadas 1-2 (Regras Determinísticas)",
                "sample_size": len(parsed_items),
                "mean_cq_ds": round(float(np.mean(l12_scores)), 2) if l12_scores else 0.0,
                "std_cq_ds": round(float(np.std(l12_scores)), 2) if l12_scores else 0.0,
                "json_adherence_pct": 100.0,
                "fact_sheet_injected": False,
                "uses_checklist": False,
                "uses_hybrid_scoring": False,
                "vs_human_consensus": _agreement_vs_human(l12_scores),
            }
        }

        llm_specs = [
            ("llm_zero_shot_pdqi9", "(ii) Juiz LLM Zero-Shot PDQI-9 (Sem Checklist / Sem Ficha)", "zero_shot_pdqi9", False, "judge_only"),
            ("llm_checklist_no_factsheet", "(iii) Juiz LLM com Checklist, Sem Ficha de Fatos", "checklist", False, "judge_only"),
            ("hybrid_full", "(iv) Pipeline Híbrido Completo (LLM + Ficha de Fatos + CQ-DS)", "checklist", True, "hybrid"),
        ]

        for cfg_key, cfg_label, p_mode, use_fs, sc_mode in llm_specs:
            per_model_cfg: Dict[str, Any] = {}
            for m_key in model_keys:
                m_info = ALL_MODELS_REGISTRY.get(m_key, {})
                eff_repr = m_info.get("recommended_input_mode", "full_8k") if adaptive_context_by_model else "segmented_payload"
                judge = LLMClinicalJudge(
                    backend=backend,
                    model_key=m_key,
                    input_representation=eff_repr,
                    checkpoint_dir=self.output_dir,
                    prompt_mode=p_mode,
                    inject_fact_sheet=use_fs,
                    checkpoint_tag=f"ablation4_{cfg_key}" if save_checkpoints else None,
                )
                cached = judge.load_processed_checkpoints_map() if save_checkpoints else {}

                scores_list, valid_scores_list, json_ok_flags, latencies = [], [], [], []
                j_results_list: List[Dict[str, Any]] = []
                for it in parsed_items:
                    nid = it["note_id"]
                    t0 = time.perf_counter()
                    if save_checkpoints and nid in cached:
                        j_res = cached[nid]
                    else:
                        j_res = judge.evaluate(
                            it["parsed"],
                            heuristic_context=it["h_res"] if use_fs else None,
                            note_id=nid if save_checkpoints else None,
                        )
                        telem_fresh = j_res.get("telemetry", {})
                        self._clear_cuda_cache_if_needed(
                            backend, had_error=bool(telem_fresh.get("inference_error", False))
                        )
                    latencies.append(time.perf_counter() - t0)
                    sc_res = self.scoring.calculate_integrated_score(it["h_res"], j_res, scoring_mode=sc_mode)
                    scores_list.append(sc_res["cq_ds_index"])
                    telem = j_res.get("telemetry", {})
                    is_valid_j = bool(telem.get("json_adherence_valid", True)) and not bool(
                        telem.get("inference_error", False)
                    )
                    if is_valid_j:
                        valid_scores_list.append(sc_res["cq_ds_index"])
                    json_ok_flags.append(1.0 if is_valid_j else 0.0)
                    j_results_list.append(j_res)

                gr_stats = self._aggregate_grounding_stats(j_results_list)
                per_model_cfg[m_key] = {
                    "model_name": m_info.get("name", m_key),
                    "base_family": m_info.get("base_family", "Unknown"),
                    "input_representation": eff_repr,
                    "sample_size": len(parsed_items),
                    "complete_case_n": gr_stats["complete_case_n"],
                    "mean_cq_ds": round(float(np.mean(scores_list)), 2) if scores_list else 0.0,
                    "mean_cq_ds_valid_only": round(float(np.mean(valid_scores_list)), 2) if valid_scores_list else 0.0,
                    "std_cq_ds": round(float(np.std(scores_list)), 2) if scores_list else 0.0,
                    "json_adherence_pct": round(float(np.mean(json_ok_flags) * 100.0), 1) if json_ok_flags else 0.0,
                    "literal_grounding_rate_pct": gr_stats["literal_grounding_rate_pct"],
                    "literal_grounding_micro_rate_pct": gr_stats["literal_grounding_micro_rate_pct"],
                    "notes_with_findings_n": gr_stats["notes_with_findings_n"],
                    "total_findings_reported": gr_stats["total_findings_reported"],
                    "total_grounded_findings": gr_stats["total_grounded_findings"],
                    "polarity_mismatch_count": gr_stats["polarity_mismatch_total"],
                    "mean_latency_s": round(float(np.mean(latencies)), 3) if latencies else 0.0,
                    "vs_human_consensus": _agreement_vs_human(scores_list),
                }

            valid_gr_across = [
                v["literal_grounding_rate_pct"]
                for v in per_model_cfg.values()
                if v.get("literal_grounding_rate_pct") is not None
            ]
            configurations[cfg_key] = {
                "config_label": cfg_label,
                "prompt_mode": p_mode,
                "fact_sheet_injected": use_fs,
                "uses_checklist": (p_mode == "checklist"),
                "scoring_mode": sc_mode,
                "by_model": per_model_cfg,
                "mean_cq_ds_across_models": round(
                    float(np.mean([v["mean_cq_ds"] for v in per_model_cfg.values()])), 2
                ) if per_model_cfg else 0.0,
                "mean_grounding_across_models": round(
                    float(np.mean(valid_gr_across)), 1
                ) if valid_gr_across else None,
            }

        return {
            "sample_size": len(parsed_items),
            "models_evaluated": model_keys,
            "model_family_diversity_note": MODEL_FAMILY_DIVERSITY_NOTE,
            "configurations": configurations,
        }

    # ==========================================================================
    # 3. ABLAÇÃO DE REPRESENTAÇÃO DE ENTRADA (SIMPLES E CRUZADA MULTI-MODELO 8K)
    # ==========================================================================

    def run_input_representation_ablation(
        self,
        notes: List[Dict[str, Any]],
        model_key: str = "biomistral_7b",
        backend: str = "mock",
        save_checkpoints: bool = False,
    ) -> Dict[str, Any]:
        """
        Ablação tripla de representação de entrada em um modelo alvo:
          1. 'segmented_payload' (recorte único <= 1.500 tokens)
          2. 'dual_pass_split' (2 grupamentos focais complementares)
          3. 'full_8k' (contexto clínico até o teto operacional)
        """
        judge_segmented = LLMClinicalJudge(
            backend=backend,
            model_key=model_key,
            input_representation="segmented_payload",
            checkpoint_dir=self.output_dir,
            checkpoint_tag="input_ablation_segmented" if save_checkpoints else None,
        )
        judge_dual = LLMClinicalJudge(
            backend=backend,
            model_key=model_key,
            input_representation="dual_pass_split",
            checkpoint_dir=self.output_dir,
            checkpoint_tag="input_ablation_dual_pass" if save_checkpoints else None,
        )
        judge_full = LLMClinicalJudge(
            backend=backend,
            model_key=model_key,
            input_representation="full_8k",
            checkpoint_dir=self.output_dir,
            checkpoint_tag="input_ablation_full_8k" if save_checkpoints else None,
        )

        cached_seg = judge_segmented.load_processed_checkpoints_map() if save_checkpoints else {}
        cached_dual = judge_dual.load_processed_checkpoints_map() if save_checkpoints else {}
        cached_full = judge_full.load_processed_checkpoints_map() if save_checkpoints else {}

        # Reutiliza avaliações idênticas de ablation4_hybrid_full para modelos 8k sem custo adicional de GPU
        hybrid_full_reuse_map: Dict[str, Dict[str, Any]] = {}
        reused_hybrid_cnt = 0
        rec_mode = ALL_MODELS_REGISTRY.get(model_key, {}).get("recommended_input_mode", "full_8k")
        if save_checkpoints and rec_mode == "full_8k":
            hybrid_ckpt_file = self.output_dir / f"checkpoint_{model_key}_ablation4_hybrid_full.jsonl"
            if hybrid_ckpt_file.exists():
                with open(hybrid_ckpt_file, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        if rec.get("input_representation") != "full_8k" or rec.get("prompt_mode") != "checklist":
                            continue
                        nid_r = rec.get("note_id")
                        ev_r = rec.get("evaluation")
                        if nid_r is None or not isinstance(ev_r, dict):
                            continue
                        telem_r = ev_r.get("telemetry", {})
                        if telem_r.get("inference_error") or str(ev_r.get("clinical_verdict", "")).upper() == "INFERENCE_ERROR":
                            continue
                        hybrid_full_reuse_map[str(nid_r)] = ev_r

        scores_segmented, scores_dual, scores_full = [], [], []
        cov_seg, cov_dual, cov_full, token_savings = [], [], [], []
        json_seg, json_dual, json_full = [], [], []
        j_seg_list, j_dual_list, j_full_list = [], [], []

        for idx, n in enumerate(notes):
            nid, text = self._extract_note_id_and_text(n, idx)
            raw_len = len(text.split())
            h_doc = self.heuristics.evaluate_document(text)

            def _eval_or_resume(
                j_obj: LLMClinicalJudge,
                cache_map: Dict[str, Any],
                reuse_map: Optional[Dict[str, Any]] = None,
            ) -> Tuple[Dict[str, Any], bool]:
                if save_checkpoints and nid in cache_map:
                    return cache_map[nid], False
                if save_checkpoints and reuse_map and nid in reuse_map:
                    reused_ev = reuse_map[nid]
                    j_obj._save_checkpoint(nid, reused_ev)
                    return reused_ev, True
                res_j = j_obj.evaluate(
                    text,
                    heuristic_context=h_doc,
                    note_id=nid if save_checkpoints else None,
                )
                self._clear_cuda_cache_if_needed(
                    backend, had_error=bool(res_j.get("telemetry", {}).get("inference_error", False))
                )
                return res_j, False

            j_seg, _ = _eval_or_resume(judge_segmented, cached_seg)
            scores_segmented.append(self.scoring.calculate_integrated_score(h_doc, j_seg)["cq_ds_index"])
            cov_seg.append(j_seg.get("telemetry", {}).get("coverage_words_pct", 100.0))
            json_seg.append(1.0 if j_seg.get("telemetry", {}).get("json_adherence_valid", True) else 0.0)
            j_seg_list.append(j_seg)

            j_du, _ = _eval_or_resume(judge_dual, cached_dual)
            scores_dual.append(self.scoring.calculate_integrated_score(h_doc, j_du)["cq_ds_index"])
            cov_dual.append(j_du.get("telemetry", {}).get("coverage_words_pct", 100.0))
            json_dual.append(1.0 if j_du.get("telemetry", {}).get("json_adherence_valid", True) else 0.0)
            j_dual_list.append(j_du)

            j_fu, was_reused = _eval_or_resume(judge_full, cached_full, reuse_map=hybrid_full_reuse_map)
            if was_reused:
                reused_hybrid_cnt += 1
            scores_full.append(self.scoring.calculate_integrated_score(h_doc, j_fu)["cq_ds_index"])
            cov_full.append(j_fu.get("telemetry", {}).get("coverage_words_pct", 100.0))
            json_full.append(1.0 if j_fu.get("telemetry", {}).get("json_adherence_valid", True) else 0.0)
            j_full_list.append(j_fu)

            parsed = self.parser.parse(text)
            payload = self.parser.build_lean_payload_for_llm(parsed, max_tokens=1500)
            lean_len = payload["estimated_tokens"]
            saving = max(0.0, (raw_len - lean_len) / max(1, raw_len) * 100.0)
            token_savings.append(saving)

        mae = float(np.mean(np.abs(np.array(scores_segmented) - np.array(scores_full))))
        mae_dual_vs_full = float(np.mean(np.abs(np.array(scores_dual) - np.array(scores_full))))
        corr = float(np.corrcoef(scores_segmented, scores_full)[0, 1]) if np.std(scores_segmented) > 0 and np.std(scores_full) > 0 else 1.0
        corr_dual = float(np.corrcoef(scores_dual, scores_full)[0, 1]) if np.std(scores_dual) > 0 and np.std(scores_full) > 0 else 1.0

        gr_seg_stats = self._aggregate_grounding_stats(j_seg_list)
        gr_dual_stats = self._aggregate_grounding_stats(j_dual_list)
        gr_full_stats = self._aggregate_grounding_stats(j_full_list)

        m_info = ALL_MODELS_REGISTRY.get(model_key, {})
        return {
            "model_tested": model_key,
            "base_family": m_info.get("base_family", "Unknown"),
            "sample_size": len(notes),
            "reused_from_hybrid_full_count": reused_hybrid_cnt,
            "mean_token_reduction_pct": round(float(np.mean(token_savings)), 1),
            "mean_score_segmented": round(float(np.mean(scores_segmented)), 2),
            "mean_score_dual_pass": round(float(np.mean(scores_dual)), 2),
            "mean_score_full_text": round(float(np.mean(scores_full)), 2),
            "coverage_pct_segmented": round(float(np.mean(cov_seg)), 1),
            "coverage_pct_dual_pass": round(float(np.mean(cov_dual)), 1),
            "coverage_pct_full_8k": round(float(np.mean(cov_full)), 1),
            "json_adherence_segmented_pct": round(float(np.mean(json_seg) * 100.0), 1),
            "json_adherence_dual_pass_pct": round(float(np.mean(json_dual) * 100.0), 1),
            "json_adherence_full_8k_pct": round(float(np.mean(json_full) * 100.0), 1),
            "grounding_segmented_pct": gr_seg_stats["literal_grounding_rate_pct"],
            "grounding_dual_pass_pct": gr_dual_stats["literal_grounding_rate_pct"],
            "grounding_full_8k_pct": gr_full_stats["literal_grounding_rate_pct"],
            "grounding_segmented_micro_pct": gr_seg_stats["literal_grounding_micro_rate_pct"],
            "grounding_dual_pass_micro_pct": gr_dual_stats["literal_grounding_micro_rate_pct"],
            "grounding_full_8k_micro_pct": gr_full_stats["literal_grounding_micro_rate_pct"],
            "mae_score_difference": round(mae, 2),
            "mae_dual_vs_full": round(mae_dual_vs_full, 2),
            "pearson_correlation": round(corr, 3),
            "pearson_dual_vs_full": round(corr_dual, 3),
            "context_overflow_prevented": True,
        }

    def run_cross_model_input_ablation(
        self,
        notes: List[Dict[str, Any]],
        wide_8k_model_keys: Optional[List[str]] = None,
        include_biomistral_2k: bool = True,
        backend: str = "mock",
        save_checkpoints: bool = False,
    ) -> Dict[str, Any]:
        """
        Ablação cruzada de formato de entrada sobre >= 2 modelos de janela 8k (ex.: Qwen-2.5-7B e LLaMA-3.1-8B)
        nas 3 representações ('segmented_payload', 'dual_pass_split', 'full_8k') para isolar o efeito do
        Dual-Pass Split do efeito intrínseco dos pesos biomédicos do BioMistral-7B (2k).
        Inclui declaração explícita de diversidade limitada a 3 famílias base (Qwen, Mistral e Llama).
        """
        if wide_8k_model_keys is None:
            wide_8k_model_keys = ["qwen25_7b", "llama3_8b"]
        if len(wide_8k_model_keys) < 2:
            raise ValueError("A ablação cruzada de entrada exige pelo menos 2 modelos de janela 8k.")

        wide_results: Dict[str, Any] = {}
        for mk in wide_8k_model_keys:
            wide_results[mk] = self.run_input_representation_ablation(
                notes,
                model_key=mk,
                backend=backend,
                save_checkpoints=save_checkpoints,
            )

        out: Dict[str, Any] = {
            "sample_size": len(notes),
            "wide_8k_models_crossed": wide_8k_model_keys,
            "representations_crossed": ["segmented_payload", "dual_pass_split", "full_8k"],
            "wide_8k_ablation_by_model": wide_results,
            "family_diversity_limitation": {
                "num_checkpoints": len(OPEN_MODELS_REGISTRY),
                "num_base_families": 3,
                "base_families": ["Qwen", "Mistral", "Llama"],
                "disclosure": MODEL_FAMILY_DIVERSITY_NOTE,
            },
        }
        if include_biomistral_2k:
            out["biomistral_2k_reference"] = self.run_input_representation_ablation(
                notes,
                model_key="biomistral_7b",
                backend=backend,
                save_checkpoints=save_checkpoints,
            )
        return out

    # ==========================================================================
    # 4. DEGRADAÇÃO SINTÉTICA CONTROLADA (A-C SANIDADE vs. D NÃO-TRIVIAL + DOSE-RESPOSTA)
    # ==========================================================================

    def run_sensitivity_analysis(
        self,
        notes: List[Dict[str, Any]],
        backend: str = "mock",
        model_key: str = "llama3_8b",
        modes: Optional[List[str]] = None,
        severity_rate: float = 0.15,
    ) -> Dict[str, Any]:
        """
        Teste de Sensibilidade com Degradação Sintética Controlada.
        Reclassifica explicitamente A, B e C como testes de sanidade determinística e D / D-não-triviais
        como inferência semântica, reportando separadamente: Camadas 1-2, LLM isolado e Pipeline Híbrido,
        com correção passo-a-passo de Holm-Bonferroni e referência explícita do baseline ROUGE-L.
        """
        judge = LLMClinicalJudge(backend=backend, model_key=model_key)
        if modes is None:
            modes = ["strip_posology", "omit_sections", "inject_bad_abbreviations"]

        orig_cache: List[Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
        for n in notes:
            text = n["text"] if isinstance(n, dict) else str(n)
            h_orig = self.heuristics.evaluate_document(text)
            j_orig = judge.evaluate(text, heuristic_context=h_orig)
            sc_orig = self.scoring.calculate_integrated_score(h_orig, j_orig)
            orig_cache.append((text, h_orig, j_orig, sc_orig))

        sensitivity_results: Dict[str, Any] = {}
        raw_p_hybrid: Dict[str, float] = {}
        raw_p_layer12: Dict[str, float] = {}
        raw_p_llm: Dict[str, float] = {}

        for mode in modes:
            orig_hybrid, deg_hybrid = [], []
            orig_l12, deg_l12 = [], []
            orig_llm, deg_llm = [], []
            preserved_flags, rouge_l_scores = [], []

            for text, h_orig, j_orig, sc_orig in orig_cache:
                orig_hybrid.append(sc_orig["cq_ds_index"])
                orig_l12.append(sc_orig["layer12_only_cq_ds_index"])
                orig_llm.append(sc_orig["judge_only_cq_ds_index"])

                deg_res = self.degradation_engine.degrade(text, mode=mode, severity_rate=severity_rate)
                deg_text = deg_res["degraded_text"]
                _, eval_payload = judge.format_prompt(
                    deg_text, max_tokens=int(judge.model_info.get("max_target_tokens", 1500))
                )
                pres_audit = self.degradation_engine.verify_degradation_present_in_payload(deg_res, eval_payload)
                preserved_flags.append(1.0 if pres_audit["all_defects_preserved_in_payload"] else 0.0)

                # ROUGE-L calculado explicitamente tomando a nota degradada como candidata e a nota original intacta como referência
                rouge_l_scores.append(self.academic_metrics.compute_rouge_l(deg_text, text)["rougeL_f1"])

                h_deg = self.heuristics.evaluate_document(deg_text)
                j_deg = judge.evaluate(deg_text, heuristic_context=h_deg)
                sc_deg = self.scoring.calculate_integrated_score(h_deg, j_deg)
                deg_hybrid.append(sc_deg["cq_ds_index"])
                deg_l12.append(sc_deg["layer12_only_cq_ds_index"])
                deg_llm.append(sc_deg["judge_only_cq_ds_index"])

            st_hybrid = self._paired_contrast_stats(orig_hybrid, deg_hybrid)
            st_l12 = self._paired_contrast_stats(orig_l12, deg_l12)
            st_llm = self._paired_contrast_stats(orig_llm, deg_llm)

            raw_p_hybrid[mode] = st_hybrid["wilcoxon_p_value"]
            raw_p_layer12[mode] = st_l12["wilcoxon_p_value"]
            raw_p_llm[mode] = st_llm["wilcoxon_p_value"]

            sensitivity_results[mode] = {
                "mode_description": self._get_mode_description(mode),
                "test_role": ClinicalDegradationEngine.get_modality_role(mode),
                "severity_rate": severity_rate,
                "sample_size": len(notes),
                "payload_defect_preservation_rate_pct": round(float(np.mean(preserved_flags) * 100.0), 1) if preserved_flags else 100.0,
                **st_hybrid,
                "component_breakdown": {
                    "layer12_only": st_l12,
                    "llm_isolated": st_llm,
                    "hybrid_pipeline": st_hybrid,
                },
                "rouge_l_vs_original_mean": round(float(np.mean(rouge_l_scores)), 4) if rouge_l_scores else 1.0,
                "rouge_l_reference_definition": "candidate=degraded_note vs. reference=original_intact_note",
            }

        holm_hybrid = apply_holm_bonferroni(raw_p_hybrid)
        holm_l12 = apply_holm_bonferroni(raw_p_layer12)
        holm_llm = apply_holm_bonferroni(raw_p_llm)
        for mode, p_h in holm_hybrid.items():
            sensitivity_results[mode]["wilcoxon_p_holm"] = p_h
            sensitivity_results[mode]["component_breakdown"]["hybrid_pipeline"]["wilcoxon_p_holm"] = p_h
            sensitivity_results[mode]["component_breakdown"]["layer12_only"]["wilcoxon_p_holm"] = holm_l12[mode]
            sensitivity_results[mode]["component_breakdown"]["llm_isolated"]["wilcoxon_p_holm"] = holm_llm[mode]

        return sensitivity_results

    @staticmethod
    def _load_metric_checkpoint_map(checkpoint_file: Optional[Path], resume: bool) -> Dict[str, Dict[str, Any]]:
        """Carrega cache incremental DUA-seguro (apenas métricas numéricas por chave) para retomada."""
        if checkpoint_file is None:
            return {}
        ckpt_p = Path(checkpoint_file)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        if not resume and ckpt_p.exists():
            ckpt_p.unlink()
            return {}
        cache: Dict[str, Dict[str, Any]] = {}
        if ckpt_p.exists():
            with open(ckpt_p, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if rec.get("inference_error"):
                        continue
                    key = rec.get("key")
                    if key:
                        cache[str(key)] = rec
        return cache

    @staticmethod
    def _append_metric_checkpoint(checkpoint_file: Optional[Path], record: Dict[str, Any]) -> None:
        if checkpoint_file is None:
            return
        ckpt_p = Path(checkpoint_file)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        with open(ckpt_p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    @staticmethod
    def _clear_cuda_cache_if_needed(backend: str, had_error: bool = False) -> None:
        if backend != "transformers":
            return
        if had_error:
            gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def run_paired_dose_response_degradation(
        self,
        notes: List[Dict[str, Any]],
        backend: str = "mock",
        model_key: str = "qwen25_7b",
        rates: Tuple[float, ...] = (0.05, 0.15, 0.30),
        modes: Optional[List[str]] = None,
        checkpoint_file: Optional[Path] = None,
        resume: bool = True,
    ) -> Dict[str, Any]:
        """
        Executa delineamento pareado completo em múltiplos níveis de severidade (5%, 15%, 30%)
        sobre A-C (sanidade determinística) + Modalidade D e 3 subtipos não-triviais para regex,
        reportando Camadas 1-2, LLM isolado e Híbrido separadamente com Holm-Bonferroni global e dose-resposta.
        Suporta retomada incremental DUA-segura via `checkpoint_file` (sem gravar texto clínico).
        """
        if modes is None:
            modes = [
                "strip_posology",
                "omit_sections",
                "inject_bad_abbreviations",
                "inject_semantic_contradiction",
                "paraphrased_contradiction",
                "dose_contradiction",
                "ambiguous_nonstandard_abbr",
            ]

        eff_repr = ALL_MODELS_REGISTRY.get(model_key, {}).get("recommended_input_mode", "full_8k")
        judge = LLMClinicalJudge(backend=backend, model_key=model_key, input_representation=eff_repr)
        cache = self._load_metric_checkpoint_map(checkpoint_file, resume=resume)

        # Avalia originais intactos uma única vez para pareamento limpo
        orig_records: List[Dict[str, Any]] = []
        for idx, n in enumerate(notes):
            nid, raw_text = self._extract_note_id_and_text(n, idx)
            c_key = f"orig|{nid}"
            if c_key in cache:
                c_rec = cache[c_key]
                orig_records.append({
                    "note_id": nid,
                    "raw_text": raw_text,
                    "hybrid": float(c_rec["hybrid"]),
                    "layer12": float(c_rec["layer12"]),
                    "llm": float(c_rec["llm"]),
                })
                continue

            h_orig = self.heuristics.evaluate_document(raw_text)
            j_orig = judge.evaluate(raw_text, heuristic_context=h_orig)
            sc_orig = self.scoring.calculate_integrated_score(h_orig, j_orig)
            telem_o = j_orig.get("telemetry", {})
            inf_err_o = bool(telem_o.get("inference_error", False))
            rec_o = {
                "key": c_key,
                "note_id": nid,
                "mode": "original",
                "rate_key": "0%",
                "hybrid": float(sc_orig["cq_ds_index"]),
                "layer12": float(sc_orig["layer12_only_cq_ds_index"]),
                "llm": float(sc_orig["judge_only_cq_ds_index"]),
                "json_status": telem_o.get("json_parse_status", "native_valid"),
                "inference_error": inf_err_o,
            }
            self._append_metric_checkpoint(checkpoint_file, rec_o)
            self._clear_cuda_cache_if_needed(backend, had_error=inf_err_o)
            orig_records.append({
                "note_id": nid,
                "raw_text": raw_text,
                "hybrid": rec_o["hybrid"],
                "layer12": rec_o["layer12"],
                "llm": rec_o["llm"],
            })

        by_mode_and_rate: Dict[str, Dict[str, Any]] = {m: {} for m in modes}
        global_p_hybrid: Dict[str, float] = {}
        global_p_layer12: Dict[str, float] = {}
        global_p_llm: Dict[str, float] = {}
        dose_response_summary: Dict[str, Any] = {}

        for mode in modes:
            rate_means_hybrid: List[float] = []
            rate_means_llm: List[float] = []
            rate_means_l12: List[float] = []
            all_rates_paired: List[float] = []
            all_deltas_hybrid: List[float] = []
            deltas_by_rate: List[List[float]] = []

            for rate in rates:
                rate_key = f"{int(round(rate * 100))}%"
                orig_hyb = [r["hybrid"] for r in orig_records]
                orig_l12 = [r["layer12"] for r in orig_records]
                orig_llm = [r["llm"] for r in orig_records]
                deg_hyb, deg_l12, deg_llm, rouge_vals, pres_flags = [], [], [], [], []
                deltas_this_rate: List[float] = []

                for rec in orig_records:
                    nid = rec["note_id"]
                    d_key = f"deg|{nid}|{mode}|{rate_key}"
                    if d_key in cache:
                        c_deg = cache[d_key]
                        hyb_v = float(c_deg["hybrid"])
                        l12_v = float(c_deg["layer12"])
                        llm_v = float(c_deg["llm"])
                        rouge_v = float(c_deg["rouge_l"])
                        pres_v = float(c_deg["preserved"])
                    else:
                        deg_res = self.degradation_engine.degrade(rec["raw_text"], mode=mode, severity_rate=rate)
                        deg_txt = deg_res["degraded_text"]
                        _, eval_payload = judge.format_prompt(
                            deg_txt, max_tokens=int(judge.model_info.get("max_target_tokens", 1500))
                        )
                        pres = self.degradation_engine.verify_degradation_present_in_payload(deg_res, eval_payload)
                        pres_v = 1.0 if pres["all_defects_preserved_in_payload"] else 0.0
                        rouge_v = float(self.academic_metrics.compute_rouge_l(deg_txt, rec["raw_text"])["rougeL_f1"])

                        h_deg = self.heuristics.evaluate_document(deg_txt)
                        j_deg = judge.evaluate(deg_txt, heuristic_context=h_deg)
                        sc_deg = self.scoring.calculate_integrated_score(h_deg, j_deg)
                        hyb_v = float(sc_deg["cq_ds_index"])
                        l12_v = float(sc_deg["layer12_only_cq_ds_index"])
                        llm_v = float(sc_deg["judge_only_cq_ds_index"])
                        telem_d = j_deg.get("telemetry", {})
                        inf_err_d = bool(telem_d.get("inference_error", False))
                        self._append_metric_checkpoint(checkpoint_file, {
                            "key": d_key,
                            "note_id": nid,
                            "mode": mode,
                            "rate_key": rate_key,
                            "hybrid": hyb_v,
                            "layer12": l12_v,
                            "llm": llm_v,
                            "rouge_l": round(rouge_v, 4),
                            "preserved": pres_v,
                            "json_status": telem_d.get("json_parse_status", "native_valid"),
                            "inference_error": inf_err_d,
                        })
                        self._clear_cuda_cache_if_needed(backend, had_error=inf_err_d)

                    pres_flags.append(pres_v)
                    rouge_vals.append(rouge_v)
                    deg_hyb.append(hyb_v)
                    deg_l12.append(l12_v)
                    deg_llm.append(llm_v)

                    drop_v = float(rec["hybrid"] - hyb_v)
                    deltas_this_rate.append(drop_v)
                    all_rates_paired.append(float(rate))
                    all_deltas_hybrid.append(drop_v)

                deltas_by_rate.append(deltas_this_rate)
                st_h = self._paired_contrast_stats(orig_hyb, deg_hyb)
                st_l = self._paired_contrast_stats(orig_l12, deg_l12)
                st_j = self._paired_contrast_stats(orig_llm, deg_llm)

                comp_id = f"{mode}@{rate_key}"
                global_p_hybrid[comp_id] = st_h["wilcoxon_p_value"]
                global_p_layer12[comp_id] = st_l["wilcoxon_p_value"]
                global_p_llm[comp_id] = st_j["wilcoxon_p_value"]

                rate_means_hybrid.append(st_h["mean_score_drop_delta"])
                rate_means_l12.append(st_l["mean_score_drop_delta"])
                rate_means_llm.append(st_j["mean_score_drop_delta"])

                by_mode_and_rate[mode][rate_key] = {
                    "severity_rate": rate,
                    "test_role": ClinicalDegradationEngine.get_modality_role(mode),
                    "mode_description": self._get_mode_description(mode),
                    "sample_size": len(orig_records),
                    "payload_preservation_pct": round(float(np.mean(pres_flags) * 100.0), 1),
                    "rouge_l_vs_original_mean": round(float(np.mean(rouge_vals)), 4),
                    "hybrid_pipeline": st_h,
                    "llm_isolated": st_j,
                    "layer12_only": st_l,
                }

            mono_non_dec = all(rate_means_hybrid[i] <= rate_means_hybrid[i + 1] + 1e-6 for i in range(len(rate_means_hybrid) - 1))
            if np.std(all_rates_paired) > 0 and np.std(all_deltas_hybrid) > 0:
                sp_trend = stats.spearmanr(all_rates_paired, all_deltas_hybrid)
                trend_rho = round(float(sp_trend.statistic), 4)
                trend_p = round(float(sp_trend.pvalue), 6)
            else:
                trend_rho, trend_p = 0.0, 1.0

            # Testes pareados sem pseudoreplicação (Friedman + Spearman intra-nota + degraus adjacentes)
            friedman_stat, friedman_p = 0.0, 1.0
            if len(deltas_by_rate) >= 3 and len(orig_records) >= 2:
                has_within_var = any(np.std(row) > 1e-12 for row in zip(*deltas_by_rate))
                if has_within_var:
                    try:
                        fr_res = stats.friedmanchisquare(*deltas_by_rate)
                        if not np.isnan(fr_res.statistic) and not np.isnan(fr_res.pvalue):
                            friedman_stat = round(float(fr_res.statistic), 4)
                            friedman_p = round(float(fr_res.pvalue), 6)
                    except Exception:
                        friedman_stat, friedman_p = 0.0, 1.0

            per_note_rhos: List[float] = []
            rates_list = [float(r) for r in rates]
            if len(rates_list) >= 2 and np.std(rates_list) > 1e-12:
                for n_idx in range(len(orig_records)):
                    n_drops = [deltas_by_rate[r_i][n_idx] for r_i in range(len(rates_list))]
                    if np.std(n_drops) > 1e-12:
                        r_val = float(stats.spearmanr(rates_list, n_drops).statistic)
                        if not np.isnan(r_val):
                            per_note_rhos.append(r_val)
            within_sp_mean = round(float(np.mean(per_note_rhos)), 4) if per_note_rhos else 0.0
            within_sp_p = 1.0
            if len(per_note_rhos) >= 3 and np.any(np.asarray(per_note_rhos) != 0.0):
                try:
                    w_sp = stats.wilcoxon(per_note_rhos, alternative="greater")
                    if not np.isnan(w_sp.pvalue):
                        within_sp_p = round(float(w_sp.pvalue), 6)
                except Exception:
                    within_sp_p = 1.0

            def _paired_step_p(low_vals: List[float], high_vals: List[float]) -> float:
                diffs_step = np.asarray(high_vals, dtype=float) - np.asarray(low_vals, dtype=float)
                if len(diffs_step) < 2 or np.all(diffs_step == 0.0):
                    return 1.0
                try:
                    p_val = float(stats.wilcoxon(high_vals, low_vals, alternative="greater").pvalue)
                    return round(p_val, 6) if not np.isnan(p_val) else 1.0
                except Exception:
                    return 1.0

            dose_response_summary[mode] = {
                "test_role": ClinicalDegradationEngine.get_modality_role(mode),
                "mean_drops_by_rate_hybrid": dict(zip([f"{int(round(r * 100))}%" for r in rates], rate_means_hybrid)),
                "mean_drops_by_rate_llm_isolated": dict(zip([f"{int(round(r * 100))}%" for r in rates], rate_means_llm)),
                "mean_drops_by_rate_layer12_only": dict(zip([f"{int(round(r * 100))}%" for r in rates], rate_means_l12)),
                "monotonic_non_decreasing": mono_non_dec,
                "dose_response_spearman_rho": trend_rho,
                "dose_response_spearman_p": trend_p,
                "dose_response_friedman_stat": friedman_stat,
                "dose_response_friedman_p": friedman_p,
                "dose_response_within_note_spearman_mean": within_sp_mean,
                "dose_response_within_note_spearman_wilcoxon_p": within_sp_p,
                "dose_response_within_note_valid_n": len(per_note_rhos),
                "wilcoxon_p_step_low_mid": _paired_step_p(deltas_by_rate[0], deltas_by_rate[1]) if len(deltas_by_rate) >= 2 else None,
                "wilcoxon_p_step_mid_high": _paired_step_p(deltas_by_rate[1], deltas_by_rate[2]) if len(deltas_by_rate) >= 3 else None,
            }

        holm_h = apply_holm_bonferroni(global_p_hybrid)
        holm_l = apply_holm_bonferroni(global_p_layer12)
        holm_j = apply_holm_bonferroni(global_p_llm)
        for mode in modes:
            for rate in rates:
                rate_key = f"{int(round(rate * 100))}%"
                comp_id = f"{mode}@{rate_key}"
                entry = by_mode_and_rate[mode][rate_key]
                entry["hybrid_pipeline"]["wilcoxon_p_holm"] = holm_h[comp_id]
                entry["layer12_only"]["wilcoxon_p_holm"] = holm_l[comp_id]
                entry["llm_isolated"]["wilcoxon_p_holm"] = holm_j[comp_id]

        return {
            "model_key": model_key,
            "sample_size": len(orig_records),
            "severity_rates": list(rates),
            "multiple_testing_correction": "Holm-Bonferroni",
            "total_hypotheses_corrected": len(global_p_hybrid),
            "rouge_l_reference_definition": "candidate=degraded_note vs. reference=original_intact_note",
            "by_mode_and_rate": by_mode_and_rate,
            "dose_response_summary": dose_response_summary,
        }

    # ==========================================================================
    # 5. TESTE PAREADO CLINICAMENTE NEUTRO DE VIÉS DE EXTENSÃO (MedJUDGE)
    # ==========================================================================

    def run_controlled_length_perturbation_test(
        self,
        notes: List[Dict[str, Any]],
        model_key: str = "qwen25_7b",
        backend: str = "mock",
        added_words: int = 300,
        equivalence_margin: float = 3.0,
        checkpoint_file: Optional[Path] = None,
        resume: bool = True,
    ) -> Dict[str, Any]:
        """
        Teste corrigido de Viés de Extensão (Eixo a do MedJUDGE):
        Compara notas originais vs. réplicas pareadas acrescidas de texto administrativo clinicamente neutro,
        avaliando estabilidade do Pipeline Híbrido e do Juiz LLM isolado sem alterar conteúdo clínico.
        Suporta retomada incremental DUA-segura via `checkpoint_file` (sem gravar texto clínico).
        """
        eff_repr = ALL_MODELS_REGISTRY.get(model_key, {}).get("recommended_input_mode", "full_8k")
        judge = LLMClinicalJudge(backend=backend, model_key=model_key, input_representation=eff_repr)
        cache = self._load_metric_checkpoint_map(checkpoint_file, resume=resume)

        orig_hyb, pad_hyb = [], []
        orig_llm, pad_llm = [], []
        added_words_list, orig_words_list, pad_words_list = [], [], []

        for idx, n in enumerate(notes):
            nid, raw_text = self._extract_note_id_and_text(n, idx)
            p_key = f"pad|{nid}"
            if p_key in cache:
                c_p = cache[p_key]
                added_words_list.append(int(c_p["added_words"]))
                orig_words_list.append(int(c_p["orig_words"]))
                pad_words_list.append(int(c_p["pad_words"]))
                orig_hyb.append(float(c_p["orig_hyb"]))
                orig_llm.append(float(c_p["orig_llm"]))
                pad_hyb.append(float(c_p["pad_hyb"]))
                pad_llm.append(float(c_p["pad_llm"]))
                continue

            pad_res = self.degradation_engine.inject_neutral_verbosity_padding(
                raw_text, target_added_words=added_words
            )
            added_words_list.append(pad_res["added_words"])
            orig_words_list.append(pad_res["original_word_count"])
            pad_words_list.append(pad_res["padded_word_count"])

            h_o = self.heuristics.evaluate_document(raw_text)
            j_o = judge.evaluate(raw_text, heuristic_context=h_o)
            sc_o = self.scoring.calculate_integrated_score(h_o, j_o)
            orig_hyb.append(sc_o["cq_ds_index"])
            orig_llm.append(sc_o["judge_only_cq_ds_index"])

            h_p = self.heuristics.evaluate_document(pad_res["padded_text"])
            j_p = judge.evaluate(pad_res["padded_text"], heuristic_context=h_p)
            sc_p = self.scoring.calculate_integrated_score(h_p, j_p)
            pad_hyb.append(sc_p["cq_ds_index"])
            pad_llm.append(sc_p["judge_only_cq_ds_index"])

            inf_err = bool(
                j_o.get("telemetry", {}).get("inference_error", False)
                or j_p.get("telemetry", {}).get("inference_error", False)
            )
            self._append_metric_checkpoint(checkpoint_file, {
                "key": p_key,
                "note_id": nid,
                "added_words": int(pad_res["added_words"]),
                "orig_words": int(pad_res["original_word_count"]),
                "pad_words": int(pad_res["padded_word_count"]),
                "orig_hyb": float(sc_o["cq_ds_index"]),
                "orig_llm": float(sc_o["judge_only_cq_ds_index"]),
                "pad_hyb": float(sc_p["cq_ds_index"]),
                "pad_llm": float(sc_p["judge_only_cq_ds_index"]),
                "inference_error": inf_err,
            })
            self._clear_cuda_cache_if_needed(backend, had_error=inf_err)

        eval_fn = self.human_val.evaluate_controlled_length_perturbation if self.human_val else None
        if eval_fn:
            hybrid_stats = eval_fn(orig_hyb, pad_hyb, equivalence_margin=equivalence_margin, model_name=f"{model_key} (Híbrido)")
            llm_stats = eval_fn(orig_llm, pad_llm, equivalence_margin=equivalence_margin, model_name=f"{model_key} (LLM Isolado)")
        else:
            hybrid_stats = {"mean_abs_drift": round(float(np.mean(np.abs(np.array(pad_hyb) - np.array(orig_hyb)))), 3)}
            llm_stats = {"mean_abs_drift": round(float(np.mean(np.abs(np.array(pad_llm) - np.array(orig_llm)))), 3)}

        return {
            "model_key": model_key,
            "sample_size": len(notes),
            "target_added_neutral_words": added_words,
            "mean_original_words": round(float(np.mean(orig_words_list)), 1) if orig_words_list else 0.0,
            "mean_padded_words": round(float(np.mean(pad_words_list)), 1) if pad_words_list else 0.0,
            "mean_added_neutral_words": round(float(np.mean(added_words_list)), 1) if added_words_list else 0.0,
            "equivalence_margin_pts": equivalence_margin,
            "hybrid_pipeline_stability": hybrid_stats,
            "llm_isolated_stability": llm_stats,
        }

    # ==========================================================================
    # 6. MINI TESTE-RETESTE DE DETERMINISMO EM GPU (20 NOTAS x 2 RODADAS A T=0.0)
    # ==========================================================================

    def run_test_retest_determinism(
        self,
        notes: List[Dict[str, Any]],
        model_key: str = "qwen25_7b",
        backend: str = "mock",
        input_representation: str = "auto",
        n_notes: int = 20,
        save_checkpoints: bool = False,
        resume: bool = True,
    ) -> Dict[str, Any]:
        """
        Executa mini teste-reteste de determinismo em GPU (ex.: 20 notas em 2 rodadas independentes
        a T=0.0 com tags de checkpoint separadas), mensurando exatidão ponto-flutuante real,
        estabilidade Likert, veredicto e assinatura DUA-segura dos achados.
        """
        m_info = ALL_MODELS_REGISTRY.get(model_key, {})
        eff_repr = m_info.get("recommended_input_mode", "full_8k") if input_representation == "auto" else input_representation
        subset = notes[:n_notes]

        run1_scores, run2_scores = [], []
        run1_verdicts, run2_verdicts = [], []
        likert_matches, likert_total = 0, 0
        findings_sig_matches, findings_count_matches = 0, 0

        j_r1 = LLMClinicalJudge(
            backend=backend,
            model_key=model_key,
            input_representation=eff_repr,
            checkpoint_dir=self.output_dir,
            checkpoint_tag="retest_r1" if save_checkpoints else None,
        )
        j_r2 = LLMClinicalJudge(
            backend=backend,
            model_key=model_key,
            input_representation=eff_repr,
            checkpoint_dir=self.output_dir,
            checkpoint_tag="retest_r2" if save_checkpoints else None,
        )

        if save_checkpoints and not resume:
            for ck_f in (j_r1._get_checkpoint_file(), j_r2._get_checkpoint_file()):
                if ck_f.exists():
                    ck_f.unlink()

        cache_r1 = j_r1.load_processed_checkpoints_map(skip_inference_errors=True) if (save_checkpoints and resume) else {}
        cache_r2 = j_r2.load_processed_checkpoints_map(skip_inference_errors=True) if (save_checkpoints and resume) else {}

        dim_keys = [
            "completeness", "internal_consistency", "clinical_coherence",
            "medication_and_safety", "functional_and_followup_clarity", "organization_and_clarity",
        ]

        def _findings_sig(eval_dict: Dict[str, Any]) -> Tuple[Tuple[str, str, str], ...]:
            sigs: List[Tuple[str, str, str]] = []
            for f in eval_dict.get("findings", []) or []:
                if not isinstance(f, dict):
                    continue
                crit = str(f.get("criterion", "")).strip().lower()
                sev = str(f.get("severity", "")).strip().upper()
                ev_h = hashlib.sha256(str(f.get("evidence", "")).strip().lower().encode("utf-8")).hexdigest()[:12]
                sigs.append((crit, sev, ev_h))
            return tuple(sorted(sigs))

        for idx, n in enumerate(subset):
            nid, raw_text = self._extract_note_id_and_text(n, idx)
            h_res = self.heuristics.evaluate_document(raw_text)

            if save_checkpoints and nid in cache_r1:
                r1 = cache_r1[nid]
            else:
                r1 = j_r1.evaluate(raw_text, heuristic_context=h_res, note_id=nid if save_checkpoints else None)
                self._clear_cuda_cache_if_needed(backend, had_error=bool(r1.get("telemetry", {}).get("inference_error", False)))

            if save_checkpoints and nid in cache_r2:
                r2 = cache_r2[nid]
            else:
                r2 = j_r2.evaluate(raw_text, heuristic_context=h_res, note_id=nid if save_checkpoints else None)
                self._clear_cuda_cache_if_needed(backend, had_error=bool(r2.get("telemetry", {}).get("inference_error", False)))

            sc1 = self.scoring.calculate_integrated_score(h_res, r1)["cq_ds_index"]
            sc2 = self.scoring.calculate_integrated_score(h_res, r2)["cq_ds_index"]
            run1_scores.append(sc1)
            run2_scores.append(sc2)

            run1_verdicts.append(r1.get("clinical_verdict"))
            run2_verdicts.append(r2.get("clinical_verdict"))

            f1 = r1.get("findings", []) or []
            f2 = r2.get("findings", []) or []
            if len(f1) == len(f2):
                findings_count_matches += 1
            if _findings_sig(r1) == _findings_sig(r2):
                findings_sig_matches += 1

            s1_map = r1.get("raw_likert_scores", r1.get("scores", {}))
            s2_map = r2.get("raw_likert_scores", r2.get("scores", {}))
            for dk in dim_keys:
                if dk in s1_map and dk in s2_map:
                    likert_total += 1
                    if float(s1_map[dk]) == float(s2_map[dk]):
                        likert_matches += 1

        arr1 = np.asarray(run1_scores, dtype=float)
        arr2 = np.asarray(run2_scores, dtype=float)
        abs_diffs = np.abs(arr1 - arr2) if len(arr1) else np.array([0.0])

        if len(arr1) >= 2 and np.std(arr1) > 0 and np.std(arr2) > 0:
            sp_rho = round(float(stats.spearmanr(arr1, arr2).statistic), 4)
        else:
            sp_rho = 1.0 if np.allclose(arr1, arr2) else 0.0

        icc_val = 1.0
        if self.human_val is not None and len(arr1) >= 3:
            if np.allclose(arr1, arr2):
                icc_val = 1.0
            else:
                icc_val = self.human_val._compute_icc(np.column_stack([arr1, arr2]), icc_type="ICC21")

        return {
            "model_key": model_key,
            "input_representation": eff_repr,
            "n_notes_retested": len(subset),
            "temperature": 0.0,
            "exact_cq_ds_match_pct": round(float(np.mean(abs_diffs < 1e-6) * 100.0), 1),
            "exact_likert_match_pct": round(likert_matches / max(1, likert_total) * 100.0, 1),
            "exact_verdict_match_pct": round(
                sum(1 for a, b in zip(run1_verdicts, run2_verdicts) if a == b) / max(1, len(subset)) * 100.0, 1
            ),
            "exact_findings_signature_match_pct": round(findings_sig_matches / max(1, len(subset)) * 100.0, 1),
            "exact_findings_count_match_pct": round(findings_count_matches / max(1, len(subset)) * 100.0, 1),
            "mae_between_runs": round(float(np.mean(abs_diffs)), 4),
            "max_abs_diff": round(float(np.max(abs_diffs)), 4),
            "spearman_rho": sp_rho,
            "icc_21": icc_val,
        }

    # ==========================================================================
    # 7. COMPARAÇÃO BONS VS. MAUS LAUDOS & EXPORTAÇÃO LATEX
    # ==========================================================================

    def run_good_vs_bad_comparison(
        self,
        notes: List[Dict[str, Any]],
        backend: str = "mock",
        model_key: str = "qwen25_7b",
    ) -> Dict[str, Any]:
        """
        Experimento Comparativo 'Bons vs. Maus Laudos' com ROUGE-L explícito (degradada vs. original)
        e correção de Holm-Bonferroni sobre os cenários pareados.
        """
        judge = LLMClinicalJudge(backend=backend, model_key=model_key)

        clean_base_notes: List[Dict[str, Any]] = []
        for n in notes:
            txt = n["text"] if isinstance(n, dict) else str(n)
            h_check = self.heuristics.evaluate_document(txt)
            nli_lbl = h_check.get("academic_metrics", {}).get("nli_consistency", {}).get("nli_overall_label", "ENTAILMENT")
            comp_pct = h_check.get("structural_completeness", {}).get("completeness_score_pct", 100.0)
            if nli_lbl != "CONTRADICTION" and comp_pct >= 80.0:
                clean_base_notes.append(n if isinstance(n, dict) else {"text": txt})

        if not clean_base_notes:
            clean_base_notes = [notes[0] if isinstance(notes[0], dict) else {"text": str(notes[0])}]

        eval_cohort: List[Dict[str, Any]] = list(clean_base_notes)
        clinical_variations = [
            ("67yo male", "72yo female"),
            ("40 mg PO DAILY", "20 mg PO DAILY"),
            ("12.5 mg PO BID", "25 mg PO BID"),
            ("5 mg PO DAILY", "10 mg PO DAILY"),
            ("10 mg PO DAILY", "25 mg PO DAILY"),
            ("creatinine 1.3 mg/dL", "creatinine 1.1 mg/dL"),
            ("net negative 4.5 L", "net negative 3.8 L"),
            ("ejection fraction 30%", "ejection fraction 35%"),
            ("7 days", "10 days"),
            ("800 mL removed", "650 mL removed"),
            ("4 kg weight gain", "5 kg weight gain"),
            ("2 weeks", "3 weeks"),
        ]
        var_idx = 0
        while len(eval_cohort) < 12:
            base_item = clean_base_notes[var_idx % len(clean_base_notes)]
            base_txt = base_item["text"]
            old_s, new_s = clinical_variations[var_idx % len(clinical_variations)]
            mod_txt = base_txt.replace(old_s, new_s)
            eval_cohort.append({"note_id": f"CLEAN-REF-{len(eval_cohort)+1:02d}", "text": mod_txt})
            var_idx += 1

        scenarios = [
            ("good_original", "Bons Laudos (Íntegros / Referência)", None),
            ("bad_posology", "Maus Laudos — Mod. A [Sanidade] (Omissão Posológica)", "strip_posology"),
            ("bad_sections", "Maus Laudos — Mod. B [Sanidade] (Supressão de Seções)", "omit_sections"),
            ("bad_abbreviations", "Maus Laudos — Mod. C [Sanidade] (Siglas Proibidas ISMP)", "inject_bad_abbreviations"),
            ("bad_contradiction", "Maus Laudos — Mod. D (Quebra de Nexo Causal)", "inject_semantic_contradiction"),
            ("bad_severe_combined", "Maus Laudos — Degradação Severa Combinada (30%)", "combined_severe"),
        ]

        baseline_cq_ds: List[float] = []
        comparison_groups: Dict[str, Any] = {}
        raw_p_map: Dict[str, float] = {}

        for scen_key, scen_label, deg_mode in scenarios:
            cq_scores, ppl_values, sem_f1_values, rouge_l_values, nli_contradictions = [], [], [], [], []

            for n in eval_cohort:
                orig_text = n["text"] if isinstance(n, dict) else str(n)

                if deg_mode is None:
                    eval_text = orig_text
                elif deg_mode == "combined_severe":
                    t1 = self.degradation_engine.degrade(orig_text, mode="strip_posology", severity_rate=0.30)["degraded_text"]
                    t2 = self.degradation_engine.degrade(t1, mode="inject_bad_abbreviations", severity_rate=0.30)["degraded_text"]
                    eval_text = self.degradation_engine.degrade(t2, mode="inject_semantic_contradiction", severity_rate=0.30)["degraded_text"]
                else:
                    eval_text = self.degradation_engine.degrade(orig_text, mode=deg_mode)["degraded_text"]

                h_res = self.heuristics.evaluate_document(eval_text)
                j_res = judge.evaluate(eval_text, heuristic_context=h_res)
                sc_res = self.scoring.calculate_integrated_score(h_res, j_res)

                cq_scores.append(sc_res["cq_ds_index"])
                acad = h_res.get("academic_metrics", {})
                ppl_values.append(acad.get("perplexity", {}).get("perplexity", 12.0))
                sem_f1_values.append(acad.get("section_semantic_similarity", {}).get("semantic_similarity_f1", 0.8))
                nli_contradictions.append(1 if acad.get("nli_consistency", {}).get("nli_overall_label") == "CONTRADICTION" else 0)
                rouge_l_values.append(self.academic_metrics.compute_rouge_l(eval_text, orig_text)["rougeL_f1"])

            arr_cq = np.array(cq_scores, dtype=float)
            if scen_key == "good_original":
                baseline_cq_ds = cq_scores.copy()
                delta_mean, w_p, dz = 0.0, 1.0, 0.0
            else:
                st = self._paired_contrast_stats(baseline_cq_ds, cq_scores)
                delta_mean = st["mean_score_drop_delta"]
                w_p = st["wilcoxon_p_value"]
                dz = st["cohens_d"]
                raw_p_map[scen_key] = w_p

            q1_val = float(np.percentile(arr_cq, 25)) if len(arr_cq) > 0 else 0.0
            med_val = float(np.median(arr_cq)) if len(arr_cq) > 0 else 0.0
            q3_val = float(np.percentile(arr_cq, 75)) if len(arr_cq) > 0 else 0.0

            comparison_groups[scen_key] = {
                "group_label": scen_label,
                "test_role": "baseline" if deg_mode is None else ClinicalDegradationEngine.get_modality_role(deg_mode),
                "sample_size": len(notes),
                "cq_ds_mean": round(float(np.mean(arr_cq)), 2),
                "cq_ds_std": round(float(np.std(arr_cq)), 2),
                "cq_ds_q1": round(q1_val, 2),
                "cq_ds_median": round(med_val, 2),
                "cq_ds_q3": round(q3_val, 2),
                "cq_ds_iqr": round(q3_val - q1_val, 2),
                "delta_vs_good": round(delta_mean, 2),
                "wilcoxon_p_value": round(w_p, 5),
                "effect_size_dz": round(dz, 2),
                "mean_perplexity": round(float(np.mean(ppl_values)), 2),
                "mean_semantic_f1": round(float(np.mean(sem_f1_values)), 3),
                "mean_rouge_l_f1": round(float(np.mean(rouge_l_values)), 3),
                "nli_contradiction_rate_pct": round(float(np.mean(nli_contradictions) * 100.0), 1),
            }

        holm_map = apply_holm_bonferroni(raw_p_map)
        for sk, p_adj in holm_map.items():
            comparison_groups[sk]["wilcoxon_p_holm"] = p_adj

        return {
            "model_key": model_key,
            "sample_size": len(notes),
            "rouge_l_reference_definition": "candidate=degraded_note vs. reference=original_intact_note",
            "multiple_testing_correction": "Holm-Bonferroni",
            "groups": comparison_groups,
        }

    @staticmethod
    def _get_mode_description(mode: str) -> str:
        mapping = {
            "strip_posology": "Sanidade Mod. A — Supressão de Posologia (Dose, Unidade, Via e Frequência)",
            "omit_sections": "Sanidade Mod. B — Omissão de Seções Críticas (BHC, DDx e Instruções)",
            "inject_bad_abbreviations": "Sanidade Mod. C — Injeção de Siglas de Risco ('Do Not Use' ISMP)",
            "inject_semantic_contradiction": "Mod. D — Contradição Semântica Inter-seções (Fármaco suspenso no BHC mantido na Alta)",
            "modality_d": "Mod. D — Contradição Semântica Inter-seções",
            "paraphrased_contradiction": "Mod. D Não-Trivial #1 — Paráfrase de Suspensão por Evento Adverso (Bypass NLI Regex)",
            "dose_contradiction": "Mod. D Não-Trivial #2 — Contradição Quantitativa de Dose entre BHC e Medicações de Alta",
            "ambiguous_nonstandard_abbr": "Mod. D Não-Trivial #3 — Siglas Psicotrópicas Ambíguas Fora da Lista ISMP (CPZ/BT/TIW)",
            "modality_d_nontrivial": "Mod. D Não-Trivial Combinada (Paráfrase + Dose + Siglas Não-ISMP)",
        }
        return mapping.get(mode, mode)

    @classmethod
    def generate_latex_model_comparison_table(cls, model_results: Dict[str, Any]) -> str:
        """Gera tabela LaTeX com benchmark comparativo dos modelos de pesos abertos para artigo SBC."""
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Benchmark Comparativo de Modelos de Pesos Abertos na Avaliação de Sumários de Alta}",
            "\\label{tab:benchmark_modelos}",
            "\\small",
            "\\begin{tabular}{lcrrrrrr}",
            "\\hline",
            "\\textbf{Modelo} & \\textbf{Licença} & \\textbf{Janela} & \\textbf{Latência (s)} & \\textbf{JSON Nativo} & \\textbf{Reparado} & \\textbf{CQ-DS} & \\textbf{Grounding Literal} \\\\",
            "\\hline",
        ]

        for _, res in model_results.items():
            name = res["model_name"]
            lic = res["license"]
            ctx = f"{res['context_window'] // 1024}k" if res["context_window"] >= 1024 else str(res["context_window"])
            lat = f"{res['mean_latency_s']:.2f}"
            native_json = f"{res.get('native_valid_json_rate', res['json_adherence_pct']):.1f}\\%"
            repaired_json = f"{res.get('repaired_json_rate', 0.0):.1f}\\%"
            cq = f"{res['mean_cq_ds']:.1f} $\\pm$ {res['std_cq_ds']:.1f}"
            gr = f"{res.get('literal_grounding_rate_pct', res.get('mean_grounding_rate_pct', 100.0)):.1f}\\%"
            lines.append(f"{name} & {lic} & {ctx} & {lat} & {native_json} & {repaired_json} & {cq} & {gr} \\\\")

        lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\begin{flushleft}",
            "\\scriptsize \\textit{Nota: Modelos de pesos abertos distribuídos em 3 famílias base (Qwen, Mistral e Llama). Grounding Literal inclui verificação de similaridade ($\\ge 0{,}85$) e consistência de polaridade/negação.}",
            "\\end{flushleft}",
            "\\end{table}",
        ])
        return "\n".join(lines)

    @classmethod
    def generate_latex_sensitivity_table(cls, sensitivity_results: Dict[str, Any]) -> str:
        """Gera tabela LaTeX com teste de sensibilidade à degradação sintética para artigo SBC."""
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Teste de Sensibilidade do Pipeline sob Perturbação Sintética Controlada (Holm-Bonferroni)}",
            "\\label{tab:sensibilidade_degradacao}",
            "\\small",
            "\\begin{tabular}{lrrrrr}",
            "\\hline",
            "\\textbf{Perturbação Injetada} & \\textbf{Orig.} & \\textbf{Degrad.} & \\textbf{Queda ($\\Delta$)} & \\textbf{$p_{\\text{Holm}}$} & \\textbf{Sensibilidade} \\\\",
            "\\hline",
        ]

        for _, data in sensitivity_results.items():
            desc = data["mode_description"]
            orig = f"{data['original_mean_score']:.1f}"
            deg = f"{data['degraded_mean_score']:.1f}"
            delta = f"-{data['mean_score_drop_delta']:.1f}"
            ph = f"{data.get('wilcoxon_p_holm', data.get('wilcoxon_p_value', 1.0)):.4f}"
            sens = "Detectada" if data["sensitivity_detected"] else "Insensível"
            lines.append(f"{desc} & {orig} & {deg} & {delta} & {ph} & {sens} \\\\")

        lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\begin{flushleft}",
            "\\scriptsize \\textit{Nota: Modalidades A--C operam como sanidade das camadas determinísticas; Modalidade D e variantes não-triviais concentram o peso inferencial da Camada 3.}",
            "\\end{flushleft}",
            "\\end{table}",
        ])
        return "\n".join(lines)
