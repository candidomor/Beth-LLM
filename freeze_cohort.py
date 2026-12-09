"""
freeze_cohort.py
Script CLI para execução da Etapa 0:
- Congela a coorte experimental estratificada (N = 500) do MIMIC-IV-Note com seed reprodutível.
- Extrai a amostra padrão-ouro para validação clínica (n = 50).
- Gera as planilhas de anotação médica cega (anotacao_cega_medico_1.csv e anotacao_cega_medico_2.csv)
  e o guia formal de anotação (guia_anotacao_medica_sbc.md).
- Salva os metadados do funil de seleção e arquivos consolidados para auditoria científica.
"""

import argparse
import json
import time
from pathlib import Path
import pandas as pd
from rich.console import Console
from rich.table import Table

from pipeline import (
    DB_PATH,
    OUTPUT_DIR,
    StratifiedCorpusSampler
)

console = Console()

def parse_args():
    parser = argparse.ArgumentParser(description="Etapa 0: Congelamento da Coorte Experimental e Planilhas Cegas")
    parser.add_argument("--n_llm", type=int, default=500, help="Tamanho da amostra experimental para LLMs (padrão: 500)")
    parser.add_argument("--n_human", type=int, default=50, help="Tamanho do subconjunto para validação médica (padrão: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Seed reprodutível (padrão: 42)")
    parser.add_argument("--candidate_pool", type=int, default=7131, help="Tamanho do pool de candidatos (padrão: 7131)")
    parser.add_argument("--min_words", type=int, default=150, help="Extensão mínima de palavras (padrão: 150)")
    parser.add_argument("--recalibrate_only", action="store_true", help="Recalibra metadados da Camada 1/2 sobre a coorte congelada SEM alterar os note_ids")
    parser.add_argument("--force_new_sample", action="store_true", help="Força nova amostragem (CUIDADO: substitui a coorte congelada)")
    return parser.parse_args()

def main():
    args = parse_args()

    console.print("\n[bold cyan]====================================================================[/bold cyan]")
    console.print("[bold white][+] ETAPA 0: COORTE EXPERIMENTAL DE PSIQUIATRIA (MIMIC-IV-Note v2.2)[/bold white]")
    console.print("[bold cyan]====================================================================[/bold cyan]\n")

    file_sample_500_parquet = OUTPUT_DIR / "cohort_experimental_500.parquet"
    file_human_50_parquet = OUTPUT_DIR / "cohort_human_50.parquet"
    file_funnel_json = OUTPUT_DIR / "cohort_funnel_metadata.json"

    if args.recalibrate_only:
        console.print("-> Modo [bold green]--recalibrate_only[/bold green]: preservando 100% dos note_ids congelados em anotação médica...")
        sampler = StratifiedCorpusSampler(db_path=DB_PATH, random_seed=args.seed)
        audit = sampler.recalibrate_frozen_cohort_metadata(
            cohort_500_path=file_sample_500_parquet,
            cohort_50_path=file_human_50_parquet,
            funnel_json_path=file_funnel_json,
        )
        cov = audit["parser_v2_anchor_coverage"]
        l2 = audit["layer2_psychiatry_recalibrated_metrics"]
        t_rec = Table(title="Auditoria Recalibrada da Coorte Congelada (Imutabilidade Preservada)")
        t_rec.add_column("Métrica", style="cyan")
        t_rec.add_column("Valor", justify="right", style="green")
        t_rec.add_row("Pacientes Únicos (N=500 / n=50)", f"{audit['unique_subjects_500']} / {audit['unique_subjects_50']}")
        t_rec.add_row("SHA-256 note_ids (N=500)", audit["cohort_500_note_ids_sha256"][:16] + "...")
        t_rec.add_row("Brief Hospital Course Documentado", f"{cov['brief_hospital_course_documented']}/500")
        t_rec.add_row("Mediana Palavras BHC Capturadas", f"{cov['brief_hospital_course_median_words']} palavras")
        t_rec.add_row("Mental Status Exam Extraído", f"{cov['mental_status_exam_documented']}/500")
        t_rec.add_row("Discharge Condition Documentado", f"{cov['discharge_condition_documented']}/500")
        t_rec.add_row("Prescrições Estritas Completas (Multi-linha)", f"{l2['multiline_strict_rx_complete']}/{l2['multiline_strict_rx_total']}")
        t_rec.add_row("Red Flags Psiquiátricos Detectados", f"{l2['psychiatry_red_flags_detected_notes']}/500")
        t_rec.add_row("Orientações Funcionais Psiquiátricas", f"{l2['psychiatry_functional_guidance_detected_notes']}/500")
        console.print(t_rec)
        return

    if file_sample_500_parquet.exists() and not args.force_new_sample:
        console.print("[bold yellow][PROTEÇÃO DE COORTE][/bold yellow] A coorte já está congelada e em anotação médica!")
        console.print("Use [bold cyan]python freeze_cohort.py --recalibrate_only[/bold cyan] para atualizar os metadados mantendo os mesmos note_ids,")
        console.print("ou passe --force_new_sample se desejar explicitamente substituir os arquivos congelados.")
        return

    if not DB_PATH.exists():
        console.print(f"[bold red]Erro:[/bold red] Banco de dados {DB_PATH} não encontrado.")
        return

    t0 = time.time()
    console.print(f"-> Inicializando Amostrador Estratificado com Seed = [bold yellow]{args.seed}[/bold yellow]...")
    sampler = StratifiedCorpusSampler(db_path=DB_PATH, random_seed=args.seed)

    # 1. Executar amostragem estratificada
    console.print(f"-> Auditando funil do corpus e selecionando N = [bold green]{args.n_llm}[/bold green] sumários...")
    df_sample_500 = sampler.sample_experimental_corpus(
        n_llm=args.n_llm,
        min_words=args.min_words,
        candidate_pool_size=args.candidate_pool
    )

    # 2. Extrair subconjunto padrão-ouro para validação clínica
    console.print(f"-> Extraindo subconjunto padrão-ouro de n = [bold green]{args.n_human}[/bold green] sumários para os médicos...")
    df_human_50 = sampler.extract_human_validation_subset(df_sample_500, n_human=args.n_human)

    # 3. Exportar planilhas cegas para os médicos
    console.print(f"-> Exportando planilhas cegas com governança PhysioNet DUA em [bold cyan]{OUTPUT_DIR}[/bold cyan]...")
    p1_path, p2_path, guide_path = sampler.export_physician_blind_sheets(df_human_50, output_dir=OUTPUT_DIR)

    # 4. Salvar arquivos congelados da coorte
    file_sample_500_parquet = OUTPUT_DIR / "cohort_experimental_500.parquet"
    file_sample_500_csv = OUTPUT_DIR / "cohort_experimental_500_metadata.csv"
    file_human_50_parquet = OUTPUT_DIR / "cohort_human_50.parquet"
    file_funnel_json = OUTPUT_DIR / "cohort_funnel_metadata.json"

    # Salva parquet completo com texto para uso nos benchmarks
    df_sample_500.to_parquet(file_sample_500_parquet, index=False)
    df_human_50.to_parquet(file_human_50_parquet, index=False)

    # Salva CSV apenas com metadados (sem o texto integral para inspeção leve)
    cols_meta = [c for c in df_sample_500.columns if c != "text"]
    df_sample_500[cols_meta].to_csv(file_sample_500_csv, index=False, sep=";")

    # Metadados consolidados
    funnel_stats = df_sample_500.attrs.get("corpus_funnel_stats", {})
    funnel_metadata = {
        "timestamp_freeze": time.strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": args.seed,
        "n_experimental_llm": len(df_sample_500),
        "n_human_validation": len(df_human_50),
        "corpus_funnel_stats": funnel_stats,
        "stratum_population_weights": df_sample_500.attrs.get("stratum_population_weights", {}),
        "sample_stratum_distribution": df_sample_500["preliminary_stratum"].value_counts().to_dict(),
        "human_stratum_distribution": df_human_50["preliminary_stratum"].value_counts().to_dict(),
        "services_distribution": df_sample_500["service"].value_counts().to_dict(),
        "output_files": {
            "experimental_cohort_parquet": str(file_sample_500_parquet.name),
            "experimental_metadata_csv": str(file_sample_500_csv.name),
            "human_cohort_parquet": str(file_human_50_parquet.name),
            "blind_sheet_medico_1": str(p1_path.name),
            "blind_sheet_medico_2": str(p2_path.name),
            "blind_sheet_guide": str(guide_path.name)
        }
    }

    with open(file_funnel_json, "w", encoding="utf-8") as f:
        json.dump(funnel_metadata, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0

    # 5. Exibir Resumo com Tabelas Rich
    console.print(f"\n[bold green][V] Coorte congelada com sucesso em {elapsed:.2f}s![/bold green]\n")

    # Tabela 1: Funil do Corpus
    t_funnel = Table(title="Auditoria do Funil Amostral (MIMIC-IV-Note)")
    t_funnel.add_column("Métrica", style="cyan")
    t_funnel.add_column("Valor", justify="right", style="green")
    t_funnel.add_row("Total de Registros Brutos no Banco", f"{funnel_stats.get('total_raw', 0):,}")
    t_funnel.add_row("Descartados por Tipo (note_type != 'DS')", f"{funnel_stats.get('removed_by_note_type', 0):,}")
    t_funnel.add_row(f"Descartados por Extensão (< {args.min_words} palavras)", f"{funnel_stats.get('removed_by_length', 0):,}")
    t_funnel.add_row("Total Elegível para Seleção", f"{funnel_stats.get('total_eligible', 0):,}")
    t_funnel.add_row("Extensão Mediana (IQR)", f"{funnel_stats.get('word_count_median', 0)} ({funnel_stats.get('word_count_iqr', 0)}) palavras")
    console.print(t_funnel)

    # Tabela 2: Distribuição dos Estratos Preliminares (E1 a E4)
    t_strata = Table(title="Distribuição nos Estratos Heurísticos Preliminares (E1..E4)")
    t_strata.add_column("Estrato Preliminar", style="magenta")
    t_strata.add_column("Peso Pop. (Pool)", justify="right")
    t_strata.add_column("Amostra LLM (N=500)", justify="right", style="green")
    t_strata.add_column("Amostra Médicos (n=50)", justify="right", style="yellow")

    pop_weights = funnel_metadata["stratum_population_weights"]
    s_dist = funnel_metadata["sample_stratum_distribution"]
    h_dist = funnel_metadata["human_stratum_distribution"]

    for st in sorted(s_dist.keys()):
        t_strata.add_row(
            st,
            f"{pop_weights.get(st, 0.0)*100:.1f}%",
            str(s_dist.get(st, 0)),
            str(h_dist.get(st, 0))
        )
    console.print(t_strata)

    # Tabela 3: Arquivos Gerados
    t_files = Table(title="Artefatos Oficiais Congelados")
    t_files.add_column("Artefato", style="white")
    t_files.add_column("Arquivo em pipeline_output/", style="cyan")
    t_files.add_column("Status Governança", style="green")
    t_files.add_row("Coorte Experimental (500 laudos)", "cohort_experimental_500.parquet", "Protegido por .gitignore")
    t_files.add_row("Metadados da Coorte (sem texto)", "cohort_experimental_500_metadata.csv", "Auditável")
    t_files.add_row("Padrão-Ouro Humano (50 laudos)", "cohort_human_50.parquet", "Protegido por .gitignore")
    t_files.add_row("Planilha Cega Médico 1", "anotacao_cega_medico_1.csv", "Pronto para Envio Seguro")
    t_files.add_row("Planilha Cega Médico 2", "anotacao_cega_medico_2.csv", "Pronto para Envio Seguro")
    t_files.add_row("Guia de Avaliação Clínica", "guia_anotacao_medica_sbc.md", "Pronto para Envio")
    t_files.add_row("Metadados do Funil e Pesos IPW", "cohort_funnel_metadata.json", "Auditável")
    console.print(t_files)

if __name__ == "__main__":
    main()
