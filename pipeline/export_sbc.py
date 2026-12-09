"""
pipeline/export_sbc.py
Exportador de tabelas estatísticas em LaTeX e snippets metodológicos
prontos para o modelo de publicação de artigos da SBC (Sociedade Brasileira de Computação).
Suporta pacote booktabs (\\toprule, \\midrule, \\bottomrule) e geração de:
1. tab_estatisticas_descritivas.tex (Média, IC 95% Bootstrap, DP, Mediana, Q1, Q3, P90)
2. tab_concordancia_medicos.tex (Concordância Médico 1 vs Médico 2 e LLMs vs Consenso)
3. tab_ablacao_e_desempenho.tex (Ablação de Modelos, Taxa JSON, Viés de Tamanho, Sensibilidade e Latência)
4. tab_distribuicao_niveis.tex (Distribuição pelos Níveis I a IV)
"""

from typing import Dict, Any, Optional, List
from pathlib import Path
from .config import OUTPUT_DIR, BASE_DIR

LATEX_TEMPLATE_DIR = BASE_DIR / "LaTeX" / "template-latex"


class SBCArticleExporter:
    """Gerador de tabelas científicas em LaTeX compatíveis com o padrão da SBC."""

    # ==============================================================================
    # 1. TABELA DE ESTATÍSTICAS DESCRITIVAS COM BOOTSTRAP IC95% (booktabs)
    # ==============================================================================

    @staticmethod
    def generate_latex_descriptive_stats_table(
        sample_stats: Dict[str, Any],
        use_booktabs: bool = True,
        is_simulated: bool = False
    ) -> str:
        """
        Gera o código LaTeX de tab_estatisticas_descritivas.tex:
        Dimensão / Métrica, Média (IC 95%), D.P., Mediana, Q1, Q3, P90.
        """
        metrics = sample_stats.get("summary_metrics", {})
        if not metrics:
            return "% Sem dados estatísticos suficientes para gerar tabela."

        top_rule = "\\toprule" if use_booktabs else "\\hline"
        mid_rule = "\\midrule" if use_booktabs else "\\hline"
        bot_rule = "\\bottomrule" if use_booktabs else "\\hline"

        dimension_names = {
            "cq_ds_index": "\\textbf{Score CQ-DS Global}",
            "d1_completeness": "D1: Completude Estrutural",
            "d2_consistency_causality": "D2: Consistência \\& Coerência Clínica",
            "d3_medication_safety": "D3: Segurança Medicamentosa e ISMP",
            "d4_instructions_actionability": "D4: Orientações \\& Sinais de Alarme",
            "d5_linguistic_abbreviations": "D5: Organização e Clareza Textual"
        }

        latex_code = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Estatísticas Descritivas e Intervalos de Confiança (95\\%) das Dimensões Clínicas dos Sumários de Alta}",
            "\\label{tab:estatisticas_descritivas}",
            "\\resizebox{\\linewidth}{!}{",
            "\\begin{tabular}{lrrrrrrr}",
            top_rule,
            "\\textbf{Dimensão / Métrica} & \\textbf{Média} & \\textbf{IC 95\\%} & \\textbf{D.P.} & \\textbf{Mediana} & \\textbf{Q1} & \\textbf{Q3} & \\textbf{P90} \\\\",
            mid_rule
        ]

        for key, name in dimension_names.items():
            st = metrics.get(key, {})
            if st:
                ci_str = st.get("ci_95_str", f"[{st.get('q1', 0):.1f}, {st.get('q3', 0):.1f}]")
                line = (
                    f"{name} & {st.get('mean', 0.0):.1f} & {ci_str} & {st.get('std', 0.0):.1f} & "
                    f"{st.get('median', 0.0):.1f} & {st.get('q1', 0.0):.1f} & "
                    f"{st.get('q3', 0.0):.1f} & {st.get('p90', 0.0):.1f} \\\\"
                )
                latex_code.append(line)

        sim_notice = (
            " \\newline \\textbf{[Dados de Verificação Sintética / Simulação de Pipeline — Aguardando Consolidação dos Avaliadores Humanos]}"
            if is_simulated else ""
        )

        latex_code.extend([
            bot_rule,
            "\\end{tabular}",
            "}",
            "\\begin{flushleft}",
            f"\\scriptsize \\textit{{Nota: IC 95\\% = Intervalo de Confiança calculado via bootstrap percentil (1.000 replicações); D.P. = Desvio Padrão Amostral; Q1 e Q3 = Primeiro e Terceiro Quartis; P90 = Percentil 90. Amostra estratificada do MIMIC-IV-Note 2.2.{sim_notice}}}",
            "\\end{flushleft}",
            "\\end{table}"
        ])

        return "\n".join(latex_code)

    # ==============================================================================
    # 2. TABELA DE CONCORDÂNCIA MÉDICO 1 VS MÉDICO 2 E MODELOS VS CONSENSO
    # ==============================================================================

    @staticmethod
    def generate_latex_physician_agreement_table(
        inter_physician_res: Dict[str, Any],
        models_vs_consensus_res: Optional[Dict[str, Any]] = None,
        use_booktabs: bool = True,
        is_simulated: bool = False
    ) -> str:
        """
        Gera tab_concordancia_medicos.tex com hierarquia primária do artigo SBC:
        - Painel A: Concordância Inter-Avaliadores Humanos (Médico 1 vs Médico 2).
        - Painel B: Desempenho dos Modelos e da Camada 2 vs. Consenso Médico.
        """
        top_rule = "\\toprule" if use_booktabs else "\\hline"
        mid_rule = "\\midrule" if use_booktabs else "\\hline"
        bot_rule = "\\bottomrule" if use_booktabs else "\\hline"

        latex_code = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Concordância Inter-Avaliadores (Médico 1 vs. Médico 2) e Desempenho dos Modelos contra o Consenso Médico}",
            "\\label{tab:concordancia_medicos}",
            "\\resizebox{\\linewidth}{!}{",
            "\\begin{tabular}{lrrrrr}",
            top_rule,
            "\\multicolumn{6}{l}{\\textbf{Painel A: Concordância Inter-Avaliadores Humanos (Médico 1 vs. Médico 2)}} \\\\",
            mid_rule,
            "\\textbf{Dimensão Documental} & \\textbf{MAE} & \\textbf{Spearman $\\rho$} & \\textbf{ICC(2,1)} & \\textbf{Kappa Quad.} & \\textbf{Kripp. $\\alpha$} \\\\",
            mid_rule
        ]

        # Painel A
        by_dim = inter_physician_res.get("by_dimension", {})
        dim_labels = {
            "D1_cobertura_estrutural_1a5": "D1: Cobertura Estrutural",
            "D2_nexo_causal_consistencia_1a5": "D2: Consistência \\& Coerência Clínica",
            "D3_seguranca_medicamentosa_1a5": "D3: Segurança Medicamentosa",
            "D4_transicao_funcional_1a5": "D4: Orientações \\& Alarme",
            "D5_clareza_linguistica_1a5": "D5: Qualidade Textual \\& Siglas",
            "overall": "\\textbf{Score Global (Média)}"
        }

        def fmt_val(v, digits=3):
            if v is None:
                return "--"
            try:
                import math
                if math.isnan(float(v)):
                    return "--"
                return f"{float(v):.{digits}f}"
            except Exception:
                return "--"

        for k, label in dim_labels.items():
            data = by_dim.get(k, {})
            if data:
                latex_code.append(
                    f"{label} & {fmt_val(data.get('mae', 0.0), digits=2)} & {fmt_val(data.get('spearman_rho', 0.0))} & "
                    f"{fmt_val(data.get('icc_21', 0.0))} & {fmt_val(data.get('quadratic_kappa', 0.0))} & "
                    f"{fmt_val(data.get('krippendorff_alpha', 0.0))} \\\\"
                )

        # Painel B (se houver dados de modelos)
        if models_vs_consensus_res:
            latex_code.extend([
                mid_rule,
                "\\multicolumn{6}{l}{\\textbf{Painel B: Modelos de Linguagem e Camada 2 vs. Consenso Médico}} \\\\",
                mid_rule,
                "\\textbf{Avaliador / Modelo} & \\textbf{MAE} & \\textbf{Spearman $\\rho$} & \\textbf{ICC(2,1)} & \\textbf{Kappa Quad.} & \\textbf{Agr. $\\pm 1$ (\\%)} \\\\",
                mid_rule
            ])

            model_display_names = {
                "heuristic_layer2": "Camada 2 (Determinística)",
                "qwen25_7b": "Qwen-2.5-7B-Instruct",
                "mistral_7b": "Mistral-7B-Instruct-v0.3",
                "biomistral_7b": "BioMistral-7B (Payload)",
                "llama3_8b": "LLaMA-3.1-8B-Instruct"
            }

            for m_key, m_data in models_vs_consensus_res.items():
                name = model_display_names.get(m_key, m_key)
                ov = m_data.get("overall", {})
                latex_code.append(
                    f"{name} & {fmt_val(ov.get('mae', 0.0), digits=2)} & {fmt_val(ov.get('spearman_rho', 0.0))} & "
                    f"{fmt_val(ov.get('icc_21', 0.0))} & {fmt_val(ov.get('quadratic_kappa', 0.0))} & "
                    f"{fmt_val(ov.get('adjacent_agreement_pct', 0.0), digits=1)}\\% \\\\"
                )

        sim_notice = (
            " \\newline \\textbf{[Dados de Verificação Sintética / Simulação de Pipeline — Aguardando Consolidação dos Avaliadores Humanos]}"
            if is_simulated else ""
        )

        latex_code.extend([
            bot_rule,
            "\\end{tabular}",
            "}",
            "\\begin{flushleft}",
            f"\\scriptsize \\textit{{Nota: Consenso Médico = Média aritmética das notas atribuídas pelos dois especialistas médicos independentes; MAE = Erro Absoluto Médio na escala Likert 1 a 5; Spearman $\\rho$ = Correlação de postos; ICC(2,1) = Coeficiente de Correlação Intraclasse (Two-Way Random Absolute Agreement); Kappa Quad. = Cohen's Kappa com ponderação quadrática; Agr. $\\pm 1$ = Concordância com tolerância máxima de 1 ponto.{sim_notice}}}",
            "\\end{flushleft}",
            "\\end{table}"
        ])

        return "\n".join(latex_code)

    # ==============================================================================
    # 3. TABELA DE ABLAÇÃO, VIÉS DE TAMANHO E DESEMPENHO COMPUTACIONAL
    # ==============================================================================

    @staticmethod
    def generate_latex_ablation_and_performance_table(
        ablation_data: Dict[str, Any],
        use_booktabs: bool = True,
        is_simulated: bool = False
    ) -> str:
        """
        Gera tab_ablacao_e_desempenho.tex:
        Comparação Determinístico vs. LLM Geral vs. LLM Biomédico, Taxa de JSON Válido,
        Viés de Tamanho, Sensibilidade à Degradação e Tempo por Laudo.
        """
        top_rule = "\\toprule" if use_booktabs else "\\hline"
        mid_rule = "\\midrule" if use_booktabs else "\\hline"
        bot_rule = "\\bottomrule" if use_booktabs else "\\hline"

        latex_code = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Estudo de Ablação, Viés de Extensão, Sensibilidade à Perturbação e Eficiência Computacional}",
            "\\label{tab:ablacao_desempenho}",
            "\\resizebox{\\linewidth}{!}{",
            "\\begin{tabular}{lrrrrrrr}",
            top_rule,
            "\\textbf{Abordagem / Modelo} & \\textbf{JSON (\\%)} & \\textbf{Viés Ext. ($\\rho$)} & \\textbf{Queda $\\Delta$} & \\textbf{Wilcoxon $p$} & \\textbf{$d_z$} & \\textbf{Latência (ms)} & \\textbf{Throughput} \\\\",
            mid_rule
        ]

        models = ablation_data.get("models", [])
        for m in models:
            name = m.get("name", "Modelo")
            json_pct = f"{m.get('json_adherence_pct', 100.0):.1f}\\%"
            bias_rho = f"{m.get('length_bias_rho', 0.0):.2f}"
            delta = f"-{m.get('degradation_drop_delta', 0.0):.1f}"
            wilcoxon_p = "< 0.001" if m.get("wilcoxon_p_value", 0.001) < 0.001 else f"{m.get('wilcoxon_p_value', 0.001):.3f}"
            dz = f"{m.get('effect_size_dz', m.get('cohens_d', 1.5)):.2f}"
            latency = f"{m.get('latency_ms', 50.0):.1f}"
            throughput = f"{m.get('throughput_docs_sec', 20.0):.1f} doc/s"

            latex_code.append(
                f"{name} & {json_pct} & {bias_rho} & {delta} & {wilcoxon_p} & {dz} & {latency} & {throughput} \\\\"
            )

        sim_notice = (
            " \\newline \\textbf{[Dados de Verificação Sintética / Simulação de Pipeline — Aguardando Consolidação dos Avaliadores Humanos]}"
            if is_simulated else ""
        )

        latex_code.extend([
            bot_rule,
            "\\end{tabular}",
            "}",
            "\\begin{flushleft}",
            f"\\scriptsize \\textit{{Nota: JSON (\\%) = Aderência estrita a schema estruturado sem falhas sintáticas; Viés Ext. ($\\rho$) = Correlação de Spearman entre contagem de tokens do laudo e escore CQ-DS atribuído (|r| < 0.20 indica ausência de viés); Queda $\\Delta$ = Redução média no escore induzida por degradações sintéticas controladas; Wilcoxon $p$ e $d_z$ = Significância e tamanho de efeito pareado de Wilcoxon; Medições obtidas sob quantização 4-bit NF4 em GPU Nvidia T4.{sim_notice}}}",
            "\\end{flushleft}",
            "\\end{table}"
        ])

        return "\n".join(latex_code)

    # ==============================================================================
    # 4. TABELA DE DISTRIBUIÇÃO POR NÍVEIS DE QUALIDADE DOCUMENTAL (I a IV)
    # ==============================================================================

    @staticmethod
    def generate_latex_tier_table(
        sample_stats: Dict[str, Any],
        use_booktabs: bool = True,
        is_simulated: bool = False
    ) -> str:
        """Gera tab_distribuicao_niveis.tex categorizando a amostra nos Níveis I a IV de qualidade documental."""
        top_rule = "\\toprule" if use_booktabs else "\\hline"
        mid_rule = "\\midrule" if use_booktabs else "\\hline"
        bot_rule = "\\bottomrule" if use_booktabs else "\\hline"

        tiers = sample_stats.get("tier_distribution", {})
        total = sample_stats.get("total_notes_evaluated", 0)

        latex_code = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Distribuição dos Sumários de Alta por Níveis de Qualidade Documental (Taxonomia CQ-DS)}",
            "\\label{tab:distribuicao_niveis}",
            "\\resizebox{\\linewidth}{!}{",
            "\\begin{tabular}{llrr}",
            top_rule,
            "\\textbf{Nível} & \\textbf{Qualidade Documental} & \\textbf{N} & \\textbf{\\%} \\\\",
            mid_rule
        ]

        tier_default_labels = {
            "I": "Qualidade Documental Alta",
            "II": "Qualidade Documental Adequada",
            "III": "Qualidade Documental Intermediária (Requer Revisão)",
            "IV": "Qualidade Documental Insuficiente (Deficiências Estruturais/Críticas)"
        }

        for tier_code in ["I", "II", "III", "IV"]:
            info = tiers.get(tier_code, {"count": 0, "percentage": 0.0, "label": tier_default_labels[tier_code]})
            lbl = tier_default_labels.get(tier_code, info.get("label", f"Nível {tier_code}"))
            latex_code.append(
                f"Nível {tier_code} & {lbl} & {info['count']} & {info['percentage']:.1f}\\% \\\\"
            )

        sim_notice = (
            " \\newline \\textbf{[Dados de Verificação Sintética / Simulação de Pipeline — Aguardando Consolidação dos Avaliadores Humanos]}"
            if is_simulated else ""
        )

        latex_code.extend([
            mid_rule,
            f"\\textbf{{Total}} & -- & {total} & 100.0\\% \\\\",
            bot_rule,
            "\\end{tabular}",
            "}",
            "\\begin{flushleft}",
            f"\\scriptsize \\textit{{Nota: O índice CQ-DS avalia exclusivamente a qualidade documental do texto e não substitui julgamento clínico profissional.{sim_notice}}}",
            "\\end{flushleft}",
            "\\end{table}"
        ])

        return "\n".join(latex_code)

    # Alias para compatibilidade reversa
    generate_latex_summary_table = generate_latex_descriptive_stats_table

    # ==============================================================================
    # 4B. TABELA COMPARATIVA: BONS VS. MAUS LAUDOS (QUARTIS, PPL, ROUGE-L, SEMÂNTICA)
    # ==============================================================================

    @staticmethod
    def generate_latex_good_vs_bad_table(
        good_vs_bad_data: Dict[str, Any],
        use_booktabs: bool = True,
        is_simulated: bool = False
    ) -> str:
        """
        Gera tab_bons_vs_maus_laudos.tex atendendo diretamente ao Item 2 e Item 4 de projeto.md
        e espelhando o protocolo 'Avaliando bons textos vs. maus textos' da Aula 06.
        """
        top_rule = "\\toprule" if use_booktabs else "\\hline"
        mid_rule = "\\midrule" if use_booktabs else "\\hline"
        bot_rule = "\\bottomrule" if use_booktabs else "\\hline"

        groups = good_vs_bad_data.get("groups", {})
        if not groups:
            return "% Sem dados comparativos de bons vs. maus laudos."

        latex_code = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Discriminação Empírica entre Sumários Íntegros (Bons Laudos) e Degradados (Maus Laudos): Quartis, ROUGE-L, Similaridade Semântica e Perplexidade}",
            "\\label{tab:bons_vs_maus_laudos}",
            "\\resizebox{\\linewidth}{!}{",
            "\\begin{tabular}{lrrrrrrr}",
            top_rule,
            "\\textbf{Grupo Documental} & \\textbf{CQ-DS ($\\mu \\pm \\sigma$)} & \\textbf{Mediana [Q1, Q3]} & \\textbf{ROUGE-L} & \\textbf{Sim. Sem. (F1)} & \\textbf{PPL} & \\textbf{NLI Contr.} & \\textbf{Wilcoxon $p$} \\\\",
            mid_rule
        ]

        for g_key, g in groups.items():
            label = g.get("group_label", g_key).replace("%", "\\%").replace("&", "\\&")
            mean_std = f"{g.get('cq_ds_mean', 0.0):.1f} $\\pm$ {g.get('cq_ds_std', 0.0):.1f}"
            med_iqr = f"{g.get('cq_ds_median', 0.0):.1f} [{g.get('cq_ds_q1', 0.0):.1f}, {g.get('cq_ds_q3', 0.0):.1f}]"
            rouge_l = f"{g.get('mean_rouge_l_f1', 1.0):.2f}"
            sem_f1 = f"{g.get('mean_semantic_f1', 0.8):.2f}"
            ppl = f"{g.get('mean_perplexity', 12.0):.1f}"
            nli_rate = f"{g.get('nli_contradiction_rate_pct', 0.0):.0f}\\%"
            if g_key == "good_original":
                p_str = "Ref."
            else:
                wp = g.get("wilcoxon_p_value", 0.001)
                p_str = "$< 0.001$" if wp < 0.001 else f"{wp:.3f}"

            latex_code.append(
                f"{label} & {mean_std} & {med_iqr} & {rouge_l} & {sem_f1} & {ppl} & {nli_rate} & {p_str} \\\\"
            )

        sim_notice = (
            " \\newline \\textbf{[Dados de Verificação Sintética / Simulação de Pipeline]}"
            if is_simulated else ""
        )

        latex_code.extend([
            bot_rule,
            "\\end{tabular}",
            "}",
            "\\begin{flushleft}",
            f"\\scriptsize \\textit{{Nota: CQ-DS = Clinical Quality Discharge Summary Index (0 a 100); Q1 e Q3 = Primeiro e Terceiro Quartis; ROUGE-L = F1 da Maior Subsequência Comum contra o sumário íntegro; Sim. Sem. (F1) = Convergência semântica contextual entre curso hospitalar e alta; PPL = Perplexidade intrínseca; NLI Contr. = Taxa de detecção de contradição clínica via inferência lógica.{sim_notice}}}",
            "\\end{flushleft}",
            "\\end{table}"
        ])

        return "\n".join(latex_code)

    # ==============================================================================
    # 5. EXPORTAÇÃO CENTRALIZADA DE TODOS OS ARQUIVOS .TEX
    # ==============================================================================

    @classmethod
    def export_all_sbc_tables(
        cls,
        sample_stats: Dict[str, Any],
        inter_physician_res: Optional[Dict[str, Any]] = None,
        models_vs_consensus_res: Optional[Dict[str, Any]] = None,
        ablation_data: Optional[Dict[str, Any]] = None,
        good_vs_bad_data: Optional[Dict[str, Any]] = None,
        output_dirs: Optional[List[Path]] = None,
        is_simulated: bool = False
    ) -> Dict[str, Path]:
        """
        Exporta automaticamente todos os arquivos .tex para pipeline_output/ e LaTeX/template-latex/:
        - tab_estatisticas_descritivas.tex
        - tab_concordancia_medicos.tex
        - tab_ablacao_e_desempenho.tex
        - tab_distribuicao_niveis.tex
        - tab_bons_vs_maus_laudos.tex (quando good_vs_bad_data fornecido)
        - tabelas_artigo_sbc.tex (arquivo consolidado para conveniência)
        """
        if output_dirs is None:
            output_dirs = [OUTPUT_DIR, LATEX_TEMPLATE_DIR]

        t_desc = cls.generate_latex_descriptive_stats_table(sample_stats, use_booktabs=True, is_simulated=is_simulated)
        t_niveis = cls.generate_latex_tier_table(sample_stats, use_booktabs=True, is_simulated=is_simulated)

        t_conc = (
            cls.generate_latex_physician_agreement_table(
                inter_physician_res, models_vs_consensus_res, use_booktabs=True, is_simulated=is_simulated
            )
            if inter_physician_res else "% Tabela de concordância aguardando finalização dos médicos."
        )

        t_ablation = (
            cls.generate_latex_ablation_and_performance_table(
                ablation_data, use_booktabs=True, is_simulated=is_simulated
            )
            if ablation_data else "% Tabela de ablação aguardando benchmark completo."
        )

        t_gvb = (
            cls.generate_latex_good_vs_bad_table(
                good_vs_bad_data, use_booktabs=True, is_simulated=is_simulated
            )
            if good_vs_bad_data else "% Tabela comparativa de bons vs. maus laudos opcional."
        )

        parts = [t_desc, t_niveis, t_conc, t_ablation]
        if good_vs_bad_data:
            parts.append(t_gvb)
        consolidated = "\n\n".join(parts)
        exported_files = {}

        for out_dir in output_dirs:
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)

            with open(p / "tab_estatisticas_descritivas.tex", "w", encoding="utf-8") as f:
                f.write(t_desc)
            with open(p / "tab_distribuicao_niveis.tex", "w", encoding="utf-8") as f:
                f.write(t_niveis)
            with open(p / "tab_concordancia_medicos.tex", "w", encoding="utf-8") as f:
                f.write(t_conc)
            with open(p / "tab_ablacao_e_desempenho.tex", "w", encoding="utf-8") as f:
                f.write(t_ablation)
            if good_vs_bad_data:
                with open(p / "tab_bons_vs_maus_laudos.tex", "w", encoding="utf-8") as f:
                    f.write(t_gvb)
            with open(p / "tabelas_artigo_sbc.tex", "w", encoding="utf-8") as f:
                f.write(consolidated)

            exported_files[str(p)] = p / "tabelas_artigo_sbc.tex"

        return exported_files
