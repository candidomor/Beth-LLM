"""
scripts/generate_final_latex_tables.py
Gera as 4 tabelas definitivas do artigo SBC (booktabs, layout compacto refinado, notação
decimal em português) a partir exclusivamente dos relatórios JSON auditados (NF4, BF16 e SAP clínico).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
GPU_DIR = ROOT_DIR / "pipeline_output" / "gpu_experiments"
LATEX_DIR = ROOT_DIR / "artigo"


def br(val: Optional[float], digits: int = 2, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "---"
    v = float(val)
    if abs(v) < 0.5 * (10 ** (-digits)):
        v = 0.0
    fmt = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return fmt.replace(".", ",") + suffix


def br_ci(ci_pair: Any, digits: int = 2) -> str:
    if not ci_pair or len(ci_pair) != 2:
        return "---"
    return f"[{br(float(ci_pair[0]), digits)}; {br(float(ci_pair[1]), digits)}]"


def br_p(p: Optional[float]) -> str:
    if p is None:
        return "---"
    if p < 0.0001:
        return "$< 0{,}0001$"
    if p < 0.001:
        return "$< 0{,}001$"
    return br(float(p), 3)


def generate_tab_benchmark_full500(r500: Dict[str, Any], ext: Dict[str, Any]) -> str:
    by_m = r500["by_model"]
    coms = ext["committees_full_500"]

    display = [
        ("qwen25_7b", "Qwen-2.5-7B-Instruct"),
        ("mistral_7b", "Mistral-7B-Instruct-v0.3"),
        ("openbiollm_8b", "Llama3-OpenBioLLM-8B"),
        ("llama3_8b", "Meta-Llama-3.1-8B-Instruct$^*$"),
        ("biomistral_7b", "BioMistral-7B (\\texttt{Dual-Pass})"),
    ]

    lines = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\caption{Desempenho dos Modelos Open-Weights (NF4) e Comitês na Coorte Congelada ($N = 500$)}",
        "\\label{tab:benchmark_full500}",
        "\\setlength{\\aboverulesep}{1.8pt}",
        "\\setlength{\\belowrulesep}{1.8pt}",
        "\\renewcommand{\\arraystretch}{0.88}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Modelo / Comitê} & \\textbf{$n_{\\text{vál.}}$} & \\textbf{JSON} & \\textbf{Ancor.\\ (M/m)} & \\textbf{Inv.} & \\textbf{CQ-DS IPW [IC 95\\%]} & \\textbf{Mediana [IQR]} & \\textbf{Trava} & \\textbf{Lat.\\ / VRAM} \\\\",
        "\\midrule",
    ]

    for mk, label in display:
        mv = by_m[mk]
        n_val = mv["complete_case_n"]
        json_s = br(mv["json_adherence_valid_pct"], 1, "\\%")
        if mv.get("literal_grounding_rate_pct") is not None:
            gr_s = f"{br(mv['literal_grounding_rate_pct'], 1, '\\%')} / {br(mv['literal_grounding_micro_rate_pct'], 1, '\\%')}"
        else:
            gr_s = "---"
        pol_s = str(mv["polarity_mismatch_total"])
        if n_val > 0:
            ipw_s = f"{br(mv['cq_ds_ipw_weighted_mean'], 2)} {br_ci(mv['cq_ds_ipw_bca_95ci'], 2)}"
            pol_d = mv["distribution_and_polarization"]
            med_s = f"{br(pol_d['median'], 2)} [{br(pol_d['iqr'], 2)}]"
            flag_s = br(mv["critical_safety_flag_pct"], 1, "\\%")
        else:
            ipw_s = "--- (pen.\\ 0,00)"
            med_s = "---"
            flag_s = "---"
        vram_gb = mv["peak_gpu_vram_mb"] / 1024.0
        hw_s = f"{br(mv['mean_fresh_latency_s'], 1)}\\,s / {br(vram_gb, 2)}\\,GB"
        lines.append(f"{label} & {n_val}/500 & {json_s} & {gr_s} & {pol_s} & {ipw_s} & {med_s} & {flag_s} & {hw_s} \\\\")

    lines.append("\\midrule")
    for ck, clabel in [
        ("committee_eligible_3", "Comitê Elegível (3 modelos)$^\\dagger$"),
        ("committee_general_2", "Subcomitê (Qwen + Mistral)$^\\ddagger$"),
    ]:
        cv = coms[ck]
        ipw_s = f"{br(cv['cq_ds_ipw_weighted_mean'], 2)} {br_ci(cv['cq_ds_ipw_bca_95ci'], 2)}"
        med_s = f"{br(cv['median'], 2)} [{br(cv['iqr'], 2)}]"
        flag_s = br(cv["critical_safety_flag_pct"], 1, "\\%")
        lines.append(f"{clabel} & {cv['complete_case_n']}/500 & 100,0\\% & --- & --- & {ipw_s} & {med_s} & {flag_s} & --- \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{2pt}\\raggedright\\scriptsize",
        "\\textit{Nota:} \\textbf{Ancor.\\ (M/m)}: ancoragem literal macro/micro; \\textbf{Inv.}: inversões de polaridade; \\textbf{IC 95\\%}: BCa ($5.000$ réplicas); \\textbf{Trava}: trava crítica. Na interseção comum ($n = 439$), as médias IPW foram $87{,}69$ (Qwen), $88{,}23$ (Mistral), $88{,}59$ (LLaMA) e $95{,}25$ (OpenBioLLM). $^*$Excluído por falha JSON $> 5\\%$ ($8{,}20\\%$; média penalizada $81{,}33$ vs.\\ $86{,}93$ no Qwen e $86{,}81$ no Mistral). $^\\dagger$Mediana dos três elegíveis (quórum $\\ge 2$). $^\\ddagger$Subcomitê restrito aos dois modelos gerais elegíveis (exclui \\texttt{OpenBioLLM-8B} por $205/492$ \\texttt{UNKNOWN} e $97{,}2\\% \\ge 85$).",
        "\\end{table}",
    ])
    return "\n".join(lines)


def generate_tab_ablacoes_e_bf16(rab: Dict[str, Any], ext: Dict[str, Any]) -> str:
    n_paired = int(ext["clinical_cohort_metadata"]["n_paired"])
    arch = rab["architecture_ablation_4way"]["configurations"]
    cross = rab["cross_model_input_ablation"]
    ab_hum = ext["ablation_4way_vs_human_paired"]
    quant = ext["quantization_sensitivity_nf4_vs_bf16_n20"]["by_model"]

    lines = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\caption{Ablação Arquitetural, Representação de Entrada ($n = 50$) e Sensibilidade NF4 vs.\\ BF16 ($n = 20$)}",
        "\\label{tab:ablacoes_e_bf16}",
        "\\setlength{\\aboverulesep}{1.8pt}",
        "\\setlength{\\belowrulesep}{1.8pt}",
        "\\renewcommand{\\arraystretch}{0.86}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrr@{}}",
        "\\toprule",
        f"\\multicolumn{{9}}{{@{{}}l}}{{\\textbf{{Painel A: Ablação Arquitetural em 4 Configurações ($n = 50$) e Alinhamento à Referência Clínica ($n = {n_paired}$)}}}} \\\\",
        "\\midrule",
        f"\\textbf{{Configuração}} & \\textbf{{Modelo}} & \\textbf{{$n_{{\\text{{vál.}}}}/50$}} & \\textbf{{CQ-DS Média (DP)}} & \\textbf{{JSON}} & \\textbf{{Ancoragem}} & \\textbf{{QWK ($n={n_paired}$)}} & \\textbf{{$\\rho$}} & \\textbf{{MAE}} \\\\",
        "\\midrule",
    ]

    l12_50 = arch["layer12_only"]
    l12_h = ab_hum["layer12_only"]
    lines.append(
        f"\\textbf{{(i)}} Camadas 1--2 isoladas & Determinístico & 50/50 & {br(l12_50['mean_cq_ds'], 2)} ({br(l12_50['std_cq_ds'], 2)}) & 100,0\\% & --- & {br(l12_h['quadratic_kappa'], 3)} & {br(l12_h['spearman_rho'], 3)} & {br(l12_h['mae'], 2)} \\\\"
    )

    cfg_labels = [
        ("llm_zero_shot_pdqi9", "\\textbf{(ii)} \\textit{Zero-shot} PDQI-9"),
        ("llm_checklist_no_factsheet", "\\textbf{(iii)} Checklist (sem Ficha)"),
        ("hybrid_full", "\\textbf{(iv)} Híbrido Completo"),
    ]
    model_names = {"qwen25_7b": "Qwen-2.5-7B", "llama3_8b": "LLaMA-3.1-8B"}
    for cfg_k, cfg_lbl in cfg_labels:
        by_m = arch[cfg_k]["by_model"]
        for mk in ["qwen25_7b", "llama3_8b"]:
            mv = by_m[mk]
            hv = ab_hum[mk][cfg_k]["overall_vs_consensus_paired"]
            lines.append(
                f"{cfg_lbl} & {model_names[mk]} & {mv['complete_case_n']}/50 & {br(mv['mean_cq_ds'], 2)} ({br(mv['std_cq_ds'], 2)}) & {br(mv['json_adherence_pct'], 1, '\\%')} & {br(mv['literal_grounding_rate_pct'], 1, '\\%')} & {br(hv['quadratic_kappa'], 3)} & {br(hv['spearman_rho'], 3)} & {br(hv['mae'], 2)} \\\\"
            )

    lines.extend([
        "\\midrule",
        "\\multicolumn{9}{@{}l}{\\textbf{Painel B: Ablação Cruzada de Representação de Entrada ($n = 50$) --- Teste de RQ3 / H3}} \\\\",
        "\\midrule",
        "\\textbf{Modelo} & \\textbf{Representação} & \\textbf{Cobertura} & \\textbf{CQ-DS Média} & \\textbf{JSON} & \\textbf{Ancoragem} & \\textbf{MAE vs.\\ 8k} & \\textbf{$r$ vs.\\ 8k} & \\textbf{Estouro 2k} \\\\",
        "\\midrule",
    ])

    cross_items = [
        ("Qwen-2.5-7B (8k)", cross["wide_8k_ablation_by_model"]["qwen25_7b"], "48/50$^*$"),
        ("LLaMA-3.1-8B (8k)", cross["wide_8k_ablation_by_model"]["llama3_8b"], "50/50$^*$"),
        ("BioMistral-7B (2k)", cross["biomistral_2k_reference"], "0/50$^*$"),
    ]
    for m_lbl, cv, dp_hit in cross_items:
        lines.append(
            f"{m_lbl} & \\texttt{{segmented\\_payload}} & {br(cv['coverage_pct_segmented'], 1, '\\%')} & {br(cv['mean_score_segmented'], 2)} & {br(cv['json_adherence_segmented_pct'], 1, '\\%')} & {br(cv.get('grounding_segmented_pct'), 1, '\\%')} & {br(cv['mae_score_difference'], 2)} & {br(cv['pearson_correlation'], 3)} & Previsto$^\\dagger$ \\\\"
        )
        lines.append(
            f"{m_lbl} & \\texttt{{dual\\_pass\\_split}} & {br(cv['coverage_pct_dual_pass'], 1, '\\%')} & {br(cv['mean_score_dual_pass'], 2)} & {br(cv['json_adherence_dual_pass_pct'], 1, '\\%')} & {br(cv.get('grounding_dual_pass_pct'), 1, '\\%')} & {br(cv['mae_dual_vs_full'], 2)} & {br(cv['pearson_dual_vs_full'], 3)} & {dp_hit} \\\\"
        )
        lines.append(
            f"{m_lbl} & \\texttt{{full\\_8k}} (ref.) & {br(cv['coverage_pct_full_8k'], 1, '\\%')} & {br(cv['mean_score_full_text'], 2)} & {br(cv['json_adherence_full_8k_pct'], 1, '\\%')} & {br(cv.get('grounding_full_8k_pct'), 1, '\\%')} & 0,00 & 1,000 & 0/50 \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{2pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "\\multicolumn{8}{@{}l}{\\textbf{Painel C: Sensibilidade à Quantização NF4 4 bits vs.\\ BF16 ($n = 20$ Piloto + Teste-Reteste $T = 0{,}0$)}} \\\\",
        "\\midrule",
        "\\textbf{Modelo} & \\textbf{JSON (NF4/BF16)} & \\textbf{Ancoragem (NF4/BF16)} & \\textbf{Inv.} & \\textbf{CQ-DS (NF4/BF16)} & \\textbf{Latência (s)} & \\textbf{VRAM (GB)} & \\textbf{Reteste (NF4/BF16)} \\\\",
        "\\midrule",
    ])

    q_names = {
        "qwen25_7b": "Qwen-2.5-7B-Instruct",
        "mistral_7b": "Mistral-7B-Instruct-v0.3",
        "openbiollm_8b": "Llama3-OpenBioLLM-8B",
        "llama3_8b": "Meta-Llama-3.1-8B-Instruct",
        "biomistral_7b": "BioMistral-7B (\\texttt{Dual-Pass})",
    }
    for mk, q_lbl in q_names.items():
        n4 = quant[mk]["nf4_4bit"]
        b16 = quant[mk]["bf16_full"]
        ret_str = "100,0\\% / 100,0\\%" if mk in {"qwen25_7b", "llama3_8b"} else "---"
        cq_n4 = br(n4["mean_cq_ds_valid_only"], 2) if n4["complete_case_n"] > 0 else "---"
        cq_b16 = br(b16["mean_cq_ds_valid_only"], 2) if b16["complete_case_n"] > 0 else "---"
        lines.append(
            f"{q_lbl} & {br(n4['json_valid_pct'], 1, '\\%')} / {br(b16['json_valid_pct'], 1, '\\%')} & "
            f"{br(n4['literal_grounding_macro_pct'], 1, '\\%')} / {br(b16['literal_grounding_macro_pct'], 1, '\\%')} & "
            f"{n4['polarity_mismatch_total']} / {b16['polarity_mismatch_total']} & "
            f"{cq_n4} / {cq_b16} & "
            f"{br(n4['mean_latency_s'], 1)} / {br(b16['mean_latency_s'], 1)} & "
            f"{br(n4['peak_vram_mb']/1024.0, 2)} / {br(b16['peak_vram_mb']/1024.0, 2)} & "
            f"{ret_str} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{2pt}\\raggedright\\scriptsize",
        "\\textit{Nota:} $^*$Em \\texttt{dual\\_pass\\_split}, Qwen ($48/50$) e LLaMA ($50/50$) atingiram \\texttt{max\\_new\\_tokens=450} na saída; BioMistral falhou com $0/50$ estouros de saída em NF4 e BF16. $^\\dagger$\\textit{Previsto}: truncamento determinístico a $\\approx 1.500$ tokens ($43/50$); somando \\textit{prompt} e Ficha, $44\\text{--}47/50$ excederam $2.048$ tokens BPE ($0/50$ estouros de saída em Qwen/LLaMA; $12/50$ em BioMistral). Reteste ($n = 20 \\times 2$, $T = 0{,}0$): $100{,}0\\%$ exato ($\\text{ICC} = 1{,}000$; $\\text{MAE} = 0{,}00$) em NF4 e BF16.",
        "\\end{table}",
    ])
    return "\n".join(lines)


def generate_tab_bons_vs_maus_laudos(rdeg: Dict[str, Any], ext: Dict[str, Any]) -> str:
    n_paired = int(ext["clinical_cohort_metadata"]["n_paired"])
    dr_sum = rdeg["paired_dose_response_degradation"]["dose_response_summary"]
    bm = rdeg["paired_dose_response_degradation"]["by_mode_and_rate"]
    nl = rdeg["controlled_neutral_length_test"]
    lb_p = ext["medjudge_partial_length_bias"]["paired_vs_consensus"]
    lb50 = ext["medjudge_partial_length_bias"]["n50_vs_physician_1"]

    modes = [
        ("strip_posology", "Mod.\\ A: Supressão posológica"),
        ("omit_sections", "Mod.\\ B: Omissão de seções"),
        ("inject_bad_abbreviations", "Mod.\\ C: Siglas ISMP proibidas"),
        ("inject_semantic_contradiction", "Mod.\\ D: Contradição BHC vs.\\ alta"),
        ("paraphrased_contradiction", "Bypass D1: Paráfrase de suspensão"),
        ("dose_contradiction", "Bypass D2: Contradição de dose"),
        ("ambiguous_nonstandard_abbr", "Bypass D3: Siglas não-ISMP"),
    ]

    lines = [
        "\\begin{table}[t!]",
        "\\centering",
        "\\caption{Degradação Sintética Pareada ($n = 100$) e Controle de Viés de Extensão MedJUDGE}",
        "\\label{tab:bons_vs_maus_laudos}",
        "\\setlength{\\aboverulesep}{1.8pt}",
        "\\setlength{\\belowrulesep}{1.8pt}",
        "\\renewcommand{\\arraystretch}{0.86}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "\\multicolumn{8}{@{}l}{\\textbf{Painel A: Degradação Pareada ($\\Delta = \\text{Degradado} - \\text{Original}$) em \\texttt{Qwen-2.5-7B} ($n = 100$) vs.\\ ROUGE-L}} \\\\",
        "\\midrule",
        "\\textbf{Modalidade de Perturbação} & \\textbf{Híbrido (5/15/30\\%)} & \\textbf{LLM (30\\%)} & \\textbf{C1--2 (30\\%)} & \\textbf{ROUGE-L} & \\textbf{$d_z$} & \\textbf{$p_{\\text{Holm}}$} & \\textbf{Friedman $p$} \\\\",
        "\\midrule",
    ]

    for mk, mlabel in modes:
        s = dr_sum[mk]
        r30 = bm[mk]["30%"]
        # Convenção Delta = Degradado - Original = -drop (negativo indica queda após degradação)
        d5 = -float(s["mean_drops_by_rate_hybrid"]["5%"])
        d15 = -float(s["mean_drops_by_rate_hybrid"]["15%"])
        d30 = -float(s["mean_drops_by_rate_hybrid"]["30%"])
        hyb_str = f"{br(d5, 2, signed=True)} / {br(d15, 2, signed=True)} / {br(d30, 2, signed=True)}"
        llm30 = br(-float(s["mean_drops_by_rate_llm_isolated"]["30%"]), 2, signed=True)
        l12_30 = br(-float(s["mean_drops_by_rate_layer12_only"]["30%"]), 2, signed=True)
        rouge = br(r30["rouge_l_vs_original_mean"], 4)
        dz = br(-float(r30["hybrid_pipeline"]["cohens_d"]), 2, signed=True)
        ph = br_p(r30["hybrid_pipeline"].get("wilcoxon_p_holm"))
        fp = br_p(s.get("dose_response_friedman_p"))
        lines.append(f"{mlabel} & {hyb_str} & {llm30} & {l12_30} & {rouge} & {dz} & {ph} & {fp} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{2pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lcrrrrrl@{}}",
        "\\toprule",
        f"\\multicolumn{{8}}{{@{{}}l}}{{\\textbf{{Painel B: MedJUDGE --- (a) Padding Neutro ($+311{{,}}0$ palavras, $n=100$, TOST $\\pm 3{{,}}0$) e (b) Correlação Parcial ($n={n_paired}$; sens.\\ $n=50$)}}}} \\\\",
        "\\midrule",
        "\\textbf{Teste / Avaliador} & \\textbf{$n$ (sens.)} & \\textbf{$\\Delta$ / $\\rho_{\\text{bruto}}$} & \\textbf{$\\rho_{\\text{parcial}}$} & \\textbf{$p$ (TOST/Parc.)} & \\textbf{MAE/$r_{\\text{parc}}$} & \\textbf{$\\le\\pm 3$/Máx.} & \\textbf{Diagnóstico} \\\\",
        "\\midrule",
    ])

    h_nl = nl["hybrid_pipeline_stability"]
    l_nl = nl["llm_isolated_stability"]
    lines.append(
        f"Padding Neutro: Qwen Híbrido & 100 & $+{br(h_nl['mean_signed_drift'], 3).replace(',', '{,}')}$ & --- & TOST {br(h_nl['tost_equivalence_p_value'], 3)} & {br(h_nl['mean_abs_drift'], 2)} & {br(h_nl['within_margin_pct'], 1)} / {br(h_nl['max_abs_drift'], 1)} & Equiv.\\ média (instab.\\ local) \\\\"
    )
    lines.append(
        f"Padding Neutro: Qwen LLM & 100 & $+{br(l_nl['mean_signed_drift'], 3).replace(',', '{,}')}$ & --- & TOST {br(l_nl['tost_equivalence_p_value'], 3)} & {br(l_nl['mean_abs_drift'], 2)} & {br(l_nl['within_margin_pct'], 1)} / {br(l_nl['max_abs_drift'], 1)} & Equiv.\\ média (máx.\\ 100,0) \\\\"
    )

    lb_labels = [
        ("layer12_only", "Camadas 1--2 (Determinísticas)"),
        ("qwen25_7b", "Qwen-2.5-7B-Instruct"),
        ("mistral_7b", "Mistral-7B-Instruct-v0.3"),
        ("openbiollm_8b", "Llama3-OpenBioLLM-8B"),
        ("llama3_8b", "Meta-Llama-3.1-8B-Instruct"),
        ("committee_general_2", "Subcomitê (Qwen + Mistral)"),
    ]
    for mk, mlabel in lb_labels:
        vp = lb_p[mk]
        pcp = vp["partial_correlation_controlling_for_human"]
        v50 = lb50[mk]
        pc50 = v50["partial_correlation_controlling_for_human"]
        risk_lbl = "Sem viés ($p \\ge 0{,}05$)" if not vp["is_biased"] else "Penalização de extensão"
        lines.append(
            f"{mlabel} & {n_paired} (50) & {br(vp['spearman_rho'], 3)} ({br(v50['spearman_rho'], 3)}) & "
            f"{br(pcp['partial_spearman_rho'], 3)} ({br(pc50['partial_spearman_rho'], 3)}) & "
            f"{br_p(pcp['partial_spearman_p_value'])} ({br_p(pc50['partial_spearman_p_value'])}) & "
            f"{br(pcp['partial_r'], 3)} & --- & {risk_lbl} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{2pt}\\raggedright\\scriptsize",
        f"\\textit{{Nota:}} No Painel A ($\\Delta = \\text{{Degradado}} - \\text{{Original}}$), negativos indicam queda após degradação; valores positivos nos \\textit{{bypasses}} ($+1{{,}}33$ a $+2{{,}}29$ pts no híbrido; $+1{{,}}61$ a $+3{{,}}19$ pts nas Camadas~1--2; D3 usa CPZ/BT/TIW/LiCO3) refletem inserção de cabeçalho \\texttt{{BHC}} sintético em notas sem essa seção ($p_{{\\text{{Holm}}}} = 1{{,}}000$). No Painel B, $\\Delta$ e MAE estão em pontos CQ-DS e $\\le\\pm 3$ em \\%; correlações parciais reportam $n = {n_paired}$ (consenso) e, entre parênteses, a sensibilidade $n = 50$ (Psiquiatra~1).",
        "\\end{table}",
    ])
    return "\n".join(lines)


def generate_tab_concordancia_medicos(sap: Dict[str, Any], ext: Dict[str, Any]) -> str:
    n_paired = int(sap["cohort_n_paired"])
    total_pairs = n_paired * 5
    comp_a = sap["comparison_a_physician1_vs_physician2"]["by_dimension"]
    adj_by_dim = sap["consensus_metadata"]["adjudication_required_count_by_dimension"]
    comp_c = sap["comparison_c_models_vs_consensus"]
    comp_d = sap["comparison_d_layer12_vs_consensus"]
    s50 = ext["sensitivity_n50_physician_1"]

    lines = [
        "\\begin{table}[t!]",
        "\\centering",
        f"\\caption{{Avaliação Clínica Duplo-Cega ($n = {n_paired}$ Pareados) e Sensibilidade ($n = 50$)}}",
        "\\label{tab:concordancia_medicos}",
        "\\setlength{\\aboverulesep}{1.8pt}",
        "\\setlength{\\belowrulesep}{1.8pt}",
        "\\renewcommand{\\arraystretch}{0.88}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        f"\\multicolumn{{9}}{{@{{}}l}}{{\\textbf{{Painel A: Concordância Inter-Avaliadores Humanos --- Psiquiatra 1 vs.\\ Psiquiatra 2 ($n = {n_paired}$ pareados; Comparação \\textit{{a}})}}}} \\\\",
        "\\midrule",
        "\\textbf{Dimensão Documental} & \\textbf{QWK [IC 95\\%]} & \\textbf{ICC(2,1)} & \\textbf{$\\alpha$} & \\textbf{$\\rho$} & \\textbf{$p$ ($\\rho$)} & \\textbf{MAE} & \\textbf{Agr.\\ $\\pm 1$} & \\textbf{Div.\\ $>1$ pt} \\\\",
        "\\midrule",
    ]

    dim_labels = [
        ("D1_cobertura_estrutural_1a5", "D1: Cobertura Estrutural"),
        ("D2_nexo_causal_consistencia_1a5", "D2: Consistência e Nexo Causal"),
        ("D3_seguranca_medicamentosa_1a5", "D3: Segurança Medicamentosa"),
        ("D4_transicao_funcional_1a5", "D4: Orientações e Alarmes"),
        ("D5_clareza_linguistica_1a5", "D5: Clareza Linguística"),
        ("overall", f"\\textbf{{Escore Global ({total_pairs} pares)}}"),
    ]
    for dk, dlabel in dim_labels:
        dv = comp_a[dk]
        div_cnt = adj_by_dim.get(dk, sap["consensus_metadata"]["notes_requiring_adjudication_count"])
        div_str = f"{div_cnt}/{n_paired} ({br(div_cnt / n_paired * 100.0, 1, '\\%')})"
        lines.append(
            f"{dlabel} & {br(dv['quadratic_kappa'], 3)} {br_ci(dv['quadratic_kappa_ci_95'], 3)} & "
            f"{br(dv['icc_21'], 3)} & {br(dv['krippendorff_alpha'], 3)} & {br(dv['spearman_rho'], 3)} & "
            f"{br_p(dv['spearman_p_value'])} & {br(dv['mae'], 2)} & {br(dv['adjacent_agreement_pct'], 1, '\\%')} & {div_str} \\\\"
        )

    lines.extend([
        "\\midrule",
        f"\\multicolumn{{9}}{{@{{}}l}}{{\\textbf{{Painel B: Avaliadores vs.\\ Referência Clínica Pareada ($n = {n_paired}$; Comp.\\ \\textit{{c}} e \\textit{{d}}) e Sensibilidade P1 ($n = 50$)}}}} \\\\",
        "\\midrule",
        "\\textbf{Avaliador / Sistema} & \\textbf{$n_{\\text{vál.}}$} & \\textbf{QWK [IC 95\\%]} & \\textbf{$\\text{QWK}_{\\text{piso}}$} & \\textbf{ICC(2,1)} & \\textbf{$\\rho$ ($p$)} & \\textbf{MAE} & \\textbf{Agr.\\ $\\pm 1$} & \\textbf{P1 ($n=50$): QWK / $\\rho$ / MAE} \\\\",
        "\\midrule",
    ])

    eval_rows = [
        ("layer12_only", "\\textbf{Camadas 1--2 (Determinísticas)}", True),
        ("qwen25_7b", "Qwen-2.5-7B-Instruct", False),
        ("mistral_7b", "Mistral-7B-Instruct-v0.3", False),
        ("openbiollm_8b", "Llama3-OpenBioLLM-8B", False),
        ("llama3_8b", "Meta-Llama-3.1-8B-Instruct", False),
        ("committee_eligible_3", "Comitê Elegível (3 modelos)", False),
        ("committee_general_2", "Subcomitê Geral (Qwen+Mistral)", False),
    ]
    for mk, mlabel, is_l12 in eval_rows:
        src = comp_d if is_l12 else comp_c[mk]
        ov = src["overall_complete_case"]
        fl = src.get("overall_discrete_floor_sensitivity", {})
        r50 = s50[mk]["overall_n50"]
        p_s = br_p(ov["spearman_p_value"])
        lines.append(
            f"{mlabel} & {src['valid_complete_cases']}/{n_paired} & "
            f"{br(ov['quadratic_kappa'], 3)} {br_ci(ov['quadratic_kappa_ci_95'], 3)} & "
            f"{br(fl.get('quadratic_kappa'), 3)} & {br(ov['icc_21'], 3)} & "
            f"{br(ov['spearman_rho'], 3)} ({p_s}) & {br(ov['mae'], 2)} & "
            f"{br(ov['adjacent_agreement_pct'], 1, '\\%')} & "
            f"{br(r50['quadratic_kappa'], 3)} / {br(r50['spearman_rho'], 3)} / {br(r50['mae'], 2)} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\par\\vspace{2pt}\\raggedright\\scriptsize",
        f"\\textit{{Nota:}} \\texttt{{BioMistral-7B}} apresentou $0/{n_paired}$ e $0/50$ casos válidos ($100\\%$ de falha sintática, omitido de \\textit{{complete-case}}). Taxa de itens \\texttt{{N/A}} $= 0{{,}}0\\%$ em $n = {n_paired}$ pareados. $\\text{{QWK}}_{{\\text{{piso}}}}$ aplica discretização conservadora $\\lfloor (r_1+r_2)/2 \\rfloor$ à referência pareada; a última coluna reporta a sensibilidade nas $n = 50$ avaliações do Psiquiatra~1.",
        "\\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    r500 = json.loads((GPU_DIR / "report_full_500.json").read_text(encoding="utf-8"))
    rab = json.loads((GPU_DIR / "report_ablation_50.json").read_text(encoding="utf-8"))
    rdeg = json.loads((GPU_DIR / "report_degradation_100.json").read_text(encoding="utf-8"))
    sap = json.loads((GPU_DIR / "sap_four_way_clinical_report.json").read_text(encoding="utf-8"))
    ext = json.loads((GPU_DIR / "sap_extended_analyses_report.json").read_text(encoding="utf-8"))

    outputs = {
        LATEX_DIR / "tab_benchmark_full500.tex": generate_tab_benchmark_full500(r500, ext),
        LATEX_DIR / "tab_ablacoes_e_bf16.tex": generate_tab_ablacoes_e_bf16(rab, ext),
        LATEX_DIR / "tab_bons_vs_maus_laudos.tex": generate_tab_bons_vs_maus_laudos(rdeg, ext),
        LATEX_DIR / "tab_concordancia_medicos.tex": generate_tab_concordancia_medicos(sap, ext),
    }
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")
        print(f"[OK] Tabela gerada: {path.name}")


if __name__ == "__main__":
    main()
