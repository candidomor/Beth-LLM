"""
run_pipeline.py
Script CLI de orquestração para executar a Pipeline de Avaliação de Qualidade
em lotes de sumários de alta hospitalar (MIMIC-IV-Note 2.2).
Suporta execução heurística rápida e inferência completa com LLM-as-a-Judge.
"""

import argparse
import sqlite3
import json
import time
import sys
from pathlib import Path
import pandas as pd
from rich.console import Console
from rich.table import Table

# Suporte seguro a UTF-8 no terminal Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

console = Console(highlight=False)

from pipeline import (
    DB_PATH,
    OUTPUT_DIR,
    OPEN_MODELS_REGISTRY,
    HeuristicQualityEvaluator,
    LLMClinicalJudge,
    QualityScoringEngine,
    SBCArticleExporter
)

console = Console()

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de Avaliação de Qualidade de Sumários de Alta Psiquiátricos (MIMIC-IV-Note)")
    parser.add_argument("--sample_size", type=int, default=10, help="Quantidade de sumários a avaliar (padrão: 10)")
    parser.add_argument("--backend", type=str, default="mock", choices=["mock", "ollama", "transformers"], help="Backend do Juiz LLM")
    parser.add_argument("--model", type=str, default="llama3_8b", choices=list(OPEN_MODELS_REGISTRY.keys()), help="Modelo aberto selecionado")
    parser.add_argument("--input_representation", type=str, default="auto", choices=["auto", "full_8k", "dual_pass_split", "segmented_payload", "full_text"], help="Estratégia de preparo do texto para a LLM")
    parser.add_argument("--service", type=str, default=None, help="Filtrar por especialidade médica (padrão: Psiquiatria quando disponível)")
    parser.add_argument("--heuristic_only", action="store_true", help="Executar apenas Camadas 1 e 2 (sem LLM)")
    parser.add_argument("--output_file", type=str, default="evaluation_results.json", help="Nome do arquivo JSON de saída")
    return parser.parse_args()

def main():
    args = parse_args()

    console.print("\n[bold cyan]====================================================================[/bold cyan]")
    console.print("[bold white][+] PIPELINE DE QUALIDADE DE SUMÁRIOS DE ALTA - PSIQUIATRIA (MIMIC-IV-Note 2.2)[/bold white]")
    console.print("[bold cyan]====================================================================[/bold cyan]\n")

    if not DB_PATH.exists():
        console.print(f"[bold red]Erro:[/bold red] Banco {DB_PATH} não encontrado. Execute 'python prepare_db.py' primeiro.")
        return

    # 1. Carregar sumários de Psiquiatria (priorizando psychiatry_discharge_notes)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='psychiatry_discharge_notes';")
    target_table = "psychiatry_discharge_notes" if cur.fetchone() else "discharge_notes"

    query = f"SELECT note_id, subject_id, hadm_id, service, word_count, text FROM {target_table}"
    params = []
    if args.service:
        query += " WHERE service = ?"
        params.append(args.service)
    query += " LIMIT ?"
    params.append(args.sample_size)

    df_notes = pd.read_sql_query(query, conn, params=params)
    conn.close()

    m_info = OPEN_MODELS_REGISTRY.get(args.model, {})
    input_repr = m_info.get("recommended_input_mode", "full_8k") if args.input_representation == "auto" else args.input_representation

    total_notes = len(df_notes)
    console.print(f"-> Carregados [bold green]{total_notes}[/bold green] sumários de alta ({target_table}) para auditoria.")
    console.print(f"-> Backend Selecionado: [yellow]{args.backend}[/yellow] | Modelo: [yellow]{args.model}[/yellow] | Entrada: [yellow]{input_repr}[/yellow]")
    console.print(f"-> Modo: [magenta]{'Apenas Heurístico (Camadas 1 e 2)' if args.heuristic_only else 'Pipeline Completa (Camadas 1, 2, 3 e 4)'}[/magenta]\n")

    # 2. Inicializar componentes
    heuristic_evaluator = HeuristicQualityEvaluator()
    judge = LLMClinicalJudge(backend=args.backend, model_key=args.model, input_representation=input_repr)
    scoring_engine = QualityScoringEngine()

    results = []
    t0 = time.time()

    for idx, row in df_notes.iterrows():
        note_id = row["note_id"]
        text = row["text"]

        # Camada 2: Avaliação Heurística Rápida
        heur_res = heuristic_evaluator.evaluate_all(text)

        # Camada 3: Juiz LLM
        if args.heuristic_only:
            judge_res = {
                "d1_completeness_score": 4,
                "d2_causality_score": 4,
                "d3_medication_score": 4,
                "d4_instructions_score": 4,
                "d5_linguistic_score": 4,
                "inconsistencies": [],
                "functional_restrictions_identified": ["Heurística Only"],
                "clinical_verdict": "HEURISTIC_ONLY"
            }
        else:
            judge_res = judge.evaluate(text, heur_res)

        # Camada 4: Consolidação do Score CQ-DS
        score_res = scoring_engine.calculate_integrated_score(heur_res, judge_res)

        results.append({
            "note_id": note_id,
            "subject_id": row["subject_id"],
            "hadm_id": row["hadm_id"],
            "service": row["service"],
            "word_count": row["word_count"],
            "scoring": score_res,
            "heuristics": {
                "structural_completeness": heur_res["structural_completeness"],
                "readability": heur_res["readability"],
                "abbreviations": heur_res["abbreviations_audit"],
                "medications": heur_res["medication_reconciliation"],
                "safety": heur_res["safety_indicators"]
            },
            "judge_verdict": judge_res.get("clinical_verdict")
        })

    elapsed = time.time() - t0
    docs_per_sec = total_notes / max(0.001, elapsed)
    latency_per_doc = elapsed / max(1, total_notes)
    console.print(f"\n[bold green]Auditoria concluída em {elapsed:.2f}s (desempenho empírico: {docs_per_sec:.2f} doc/s | latência média: {latency_per_doc*1000:.1f} ms)![/bold green]\n")

    # 3. Estatísticas Amostrais e Tabela Rich
    sample_stats = scoring_engine.compute_sample_statistics(results)
    sample_stats["empirical_performance"] = {
        "total_elapsed_sec": round(elapsed, 3),
        "docs_per_sec": round(docs_per_sec, 2),
        "latency_mean_sec": round(latency_per_doc, 3)
    }

    table = Table(title="Resultados da Amostra Auditada (Métricas CQ-DS)")
    table.add_column("Note ID", style="cyan")
    table.add_column("Serviço", style="magenta")
    table.add_column("Score CQ-DS", justify="right", style="green")
    table.add_column("Nível", justify="center")
    table.add_column("Completude", justify="right")
    table.add_column("Nexo Causal", justify="right")
    table.add_column("Segurança Meds", justify="right")
    table.add_column("Orientações", justify="right")
    table.add_column("Siglas/Clareza", justify="right")

    for r in results:
        sc = r["scoring"]
        ds = sc["dimension_scores"]
        tier_val = sc.get("tier", "I")
        tier_color = "green" if str(tier_val) in ["I", "A", "Nível I"] else ("blue" if str(tier_val) in ["II", "B", "Nível II"] else ("yellow" if str(tier_val) in ["III", "C", "Nível III"] else "red"))
        table.add_row(
            r["note_id"],
            str(r["service"]),
            f"{sc['cq_ds_index']:.1f}",
            f"[{tier_color}]{tier_val}[/{tier_color}]",
            f"{ds['d1_completeness']:.1f}",
            f"{ds['d2_consistency_causality']:.1f}",
            f"{ds['d3_medication_safety']:.1f}",
            f"{ds['d4_instructions_actionability']:.1f}",
            f"{ds['d5_linguistic_abbreviations']:.1f}"
        )

    console.print(table)

    # 4. Salvar resultados e exportar LaTeX para SBC
    out_json_path = OUTPUT_DIR / args.output_file
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump({"sample_stats": sample_stats, "notes": results}, f, indent=2, ensure_ascii=False)
    console.print(f"\n[bold green][OK][/bold green] Relatório JSON exportado para: [cyan]{out_json_path}[/cyan]")

    # Exportação de todas as tabelas no padrão SBC
    SBCArticleExporter.export_all_sbc_tables(sample_stats)
    console.print(f"[bold green][OK][/bold green] Tabelas LaTeX (SBC com booktabs) exportadas para: [cyan]{OUTPUT_DIR}[/cyan] e [cyan]LaTeX/template-latex/[/cyan]\n")

if __name__ == "__main__":
    main()
