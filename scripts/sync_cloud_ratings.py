"""
sync_cloud_ratings.py
Script CLI para sincronizar as avaliações dos 2 médicos preenchidas na nuvem (Cloud Run / GCS)
diretamente para a pasta pipeline_output/ e calcular as métricas de concordância inter-anotadores.
"""

import argparse
import sys
import urllib.request
import json
from pathlib import Path
import pandas as pd
from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import OUTPUT_DIR
from src.validation.human_validation import HumanValidationPipeline

console = Console()

def parse_args():
    parser = argparse.ArgumentParser(description="Sincronizador das Avaliações Médicas da Nuvem")
    parser.add_argument("--url", type=str, default="", help="URL base do serviço Cloud Run (ex: https://anotador-laudos-sbc-xxx.a.run.app)")
    parser.add_argument("--admin_token", type=str, default="admin_candido2026", help="Token de administrador")
    return parser.parse_args()

def main():
    args = parse_args()

    console.print("\n[bold cyan]====================================================================[/bold cyan]")
    console.print("[bold white][+] SINCRONIZADOR DE AVALIAÇÕES MÉDICAS (Cloud Run / GCS)[/bold white]")
    console.print("[bold cyan]====================================================================[/bold cyan]\n")

    base_url = args.url.rstrip("/")
    if not base_url:
        # Tenta descobrir via gcloud se não foi passada
        try:
            import subprocess
            cmd = "gcloud run services describe anotador-laudos-sbc --platform managed --region us-central1 --project siteprofissional --format 'value(status.url)'"
            res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True)
            base_url = res.stdout.strip().replace("'", "")
        except Exception:
            pass

    if not base_url or not base_url.startswith("http"):
        console.print("[bold red]Erro:[/bold red] URL do Cloud Run não informada. Passe via '--url https://...'")
        return

    console.print(f"-> Conectando ao Cloud Run em: [bold yellow]{base_url}[/bold yellow]...")

    p1_target = OUTPUT_DIR / "anotacao_cega_medico_1.csv"
    p2_target = OUTPUT_DIR / "anotacao_cega_medico_2.csv"

    # Baixa CSV do Médico 1
    req1 = urllib.request.Request(
        f"{base_url}/admin/export/1?token={args.admin_token}",
        headers={"User-Agent": "BethLLM-Sync/1.0"}
    )
    with urllib.request.urlopen(req1) as resp:
        content1 = resp.read().decode("utf-8")
        with open(p1_target, "w", encoding="utf-8") as f:
            f.write(content1)
        console.print(f"-> [bold green]Médico 1:[/bold green] Salvo em {p1_target.name}")

    # Baixa CSV do Médico 2
    req2 = urllib.request.Request(
        f"{base_url}/admin/export/2?token={args.admin_token}",
        headers={"User-Agent": "BethLLM-Sync/1.0"}
    )
    with urllib.request.urlopen(req2) as resp:
        content2 = resp.read().decode("utf-8")
        with open(p2_target, "w", encoding="utf-8") as f:
            f.write(content2)
        console.print(f"-> [bold green]Médico 2:[/bold green] Salvo em {p2_target.name}")

    # Verifica quantas linhas preenchidas
    df1 = pd.read_csv(p1_target, sep=";")
    df2 = pd.read_csv(p2_target, sep=";")

    d_cols = [c for c in df1.columns if c.startswith("D") and c.endswith("_1a5")]
    m1_filled = int((~df1[d_cols].isna().all(axis=1)).sum())
    m2_filled = int((~df2[d_cols].isna().all(axis=1)).sum())

    val_pipe = HumanValidationPipeline(output_dir=OUTPUT_DIR)
    merged = val_pipe.load_physician_sheets(p1_target, p2_target, require_both_raters=True)
    n_paired = len(merged)

    console.print(
        f"\n-> Status Atual: Médico 1 = [bold cyan]{m1_filled}/50[/bold cyan] | "
        f"Médico 2 = [bold cyan]{m2_filled}/50[/bold cyan] | "
        f"Interseção Pareada (M1 ∩ M2) = [bold green]{n_paired}/50[/bold green]"
    )

    if n_paired >= 5:
        console.print("-> Calculando concordância preliminar inter-médicos...")
        try:
            metrics = val_pipe.compute_inter_physician_agreement(merged)
            ov = metrics.get("overall", {})
            t = Table(title=f"Concordância Preliminar Inter-Avaliadores (n={n_paired})")
            t.add_column("Métrica", style="cyan")
            t.add_column("Valor", style="green")
            t.add_row("Kappa Ponderado Quadrático (Global)", f"{ov.get('quadratic_kappa', 0):.3f}")
            t.add_row("ICC(2,1) (Global)", f"{ov.get('icc_21', 0):.3f}")
            t.add_row("Krippendorff Alpha (Global)", f"{ov.get('krippendorff_alpha', 0):.3f}")
            t.add_row("Spearman Rho (Global)", f"{ov.get('spearman_rho', 0):.3f}")
            t.add_row("Concordância Adjacente (±1 ponto)", f"{ov.get('adjacent_agreement_pct', 0):.1f}%")
            console.print(t)
        except Exception as e:
            console.print(f"[yellow]Nota de validação:[/yellow] {e}")

    console.print("\n[bold green][V] Sincronização concluída com sucesso![/bold green]\n")

if __name__ == "__main__":
    main()
