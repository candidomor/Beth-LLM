"""
scripts/gerar_apresentacao_parte2.py
Gera a apresentação PowerPoint Parte 2 (continuação direta da versão v3 do autor),
focada nos Resultados dos Experimentos, Validação Clínica Duplo-Cega, Discussão e Conclusões.

- Mantém intactos os arquivos anteriores (não altera apresentacao_qualidade_sumarios_psiquiatria.pptx
  nem Apresentacao_Final_Modelos_de_Linguagem_e_Generativos_Candido_Moreira_v3.pptx).
- Reutiliza em modo somente leitura o cabeçalho institucional da Universidade Presbiteriana
  Mackenzie (FCI) e a marca d'água geométrica extraídos da v3 para continuidade visual perfeita.
- Salva os gráficos otimizados em apresentacao/graficos_parte2/ (300 DPI) e o deck em
  apresentacao/Apresentacao_Parte2_Resultados_e_Conclusao_Candido_Moreira.pptx.
- Conformidade DUA PhysioNet: exclusivamente métricas agregadas e vinhetas sintéticas.
"""

import io
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

from notas_estudo_parte2 import SLIDE_NOTES


# ==============================================================================
# CAMINHOS E IDENTIDADE VISUAL (MACKENZIE + PALETA ACADÊMICA HARMONIZADA)
# ==============================================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
V3_PPTX_PATH = (
    ROOT_DIR
    / "apresentacao"
    / "apoio apresentação dos slides"
    / "Apresentacao_Final_Modelos_de_Linguagem_e_Generativos_Candido_Moreira_v3.pptx"
)
CHARTS_DIR = ROOT_DIR / "apresentacao" / "graficos_parte2"
OUTPUT_PPTX_PATH = (
    ROOT_DIR
    / "apresentacao"
    / "Apresentacao_Parte2_Resultados_e_Conclusao_Candido_Moreira.pptx"
)

# Paleta hexadecimal (Matplotlib)
HEX_MACK = "#B91C1C"       # Vermelho Mackenzie institucional
HEX_NAVY = "#0F172A"
HEX_BLUE = "#1E3A8A"
HEX_TEAL = "#0284C7"
HEX_EMERALD = "#059669"
HEX_AMBER = "#D97706"
HEX_CRIMSON = "#DC2626"
HEX_SLATE = "#475569"
HEX_MUTED = "#64748B"
HEX_LIGHT = "#F8FAFC"
HEX_BORDER = "#CBD5E1"

# Paleta RGB (python-pptx)
C_MACK = RGBColor(166, 10, 23)        # Vermelho Mackenzie títulos de seção
C_CRIMSON = RGBColor(200, 30, 30)     # Destaque negativo / alertas
C_NAVY = RGBColor(15, 23, 42)         # Títulos principais
C_BLUE = RGBColor(30, 58, 138)        # Azul institucional/científico
C_TEAL = RGBColor(2, 132, 199)        # Azul médio
C_EMERALD = RGBColor(5, 150, 105)     # Líder / positivo / aprovação
C_AMBER = RGBColor(217, 119, 6)       # Cautela / parcial
C_SLATE = RGBColor(71, 85, 105)
C_DARK_TEXT = RGBColor(30, 41, 59)
C_MUTED = RGBColor(100, 116, 139)
C_WHITE = RGBColor(255, 255, 255)
C_BG_LIGHT = RGBColor(248, 250, 252)
C_BG_BLUE = RGBColor(239, 246, 255)
C_BG_EMERALD = RGBColor(236, 253, 245)
C_BG_AMBER = RGBColor(255, 251, 235)
C_BG_CRIMSON = RGBColor(254, 242, 242)
C_BG_TEAL = RGBColor(240, 249, 255)
C_BORDER = RGBColor(203, 213, 225)
C_ROW_ALT = RGBColor(248, 250, 252)

FONT_FAMILY = "Calibri"
TOTAL_SLIDES = 13


def _extract_mackenzie_assets() -> tuple[bytes, bytes]:
    """Lê (somente leitura) o cabeçalho e a marca d'água do arquivo v3 do autor."""
    prs_v3 = Presentation(str(V3_PPTX_PATH))
    header_bytes = None
    watermark_bytes = None
    for sh in prs_v3.slides[0].shapes:
        if sh.shape_type == 13:  # PICTURE
            sha = sh.image.sha1[:10]
            if sha == "0c915966b1" or (sh.left.inches < 0.5 and sh.width.inches > 12.0):
                header_bytes = sh.image.blob
            elif sha == "7556516bf3" or (sh.left.inches > 6.0 and sh.top.inches > 3.5 and sh.width.inches > 4.0):
                watermark_bytes = sh.image.blob
    if header_bytes is None or watermark_bytes is None:
        raise RuntimeError("Não foi possível extrair os ativos visuais Mackenzie do arquivo v3.")
    return header_bytes, watermark_bytes


def _setup_mpl_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Calibri", "DejaVu Sans", "Arial"],
        "axes.edgecolor": HEX_BORDER,
        "axes.linewidth": 0.9,
        "axes.labelcolor": HEX_NAVY,
        "xtick.color": HEX_SLATE,
        "ytick.color": HEX_NAVY,
        "text.color": HEX_NAVY,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    })


# ==============================================================================
# GERAÇÃO DOS GRÁFICOS OTIMIZADOS PARA O LAYOUT MACKENZIE (300 DPI)
# ==============================================================================

def generate_charts() -> dict[str, Path]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_mpl_style()
    paths: dict[str, Path] = {}

    # --------------------------------------------------------------------------
    # Gráfico P2-1 (Slide 2): Benchmark N=500 (JSON & Grounding | Níveis I–IV)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 3.15), gridspec_kw={"width_ratios": [1.10, 1.05]}
    )
    fig.subplots_adjust(wspace=0.28, bottom=0.23, top=0.88)

    models_5 = ["Qwen-2.5\n7B", "Mistral-7B\nv0.3", "LLaMA-3.1\n8B*", "OpenBioLLM\n8B", "BioMistral\n7B (2k)"]
    json_rates = [98.8, 98.2, 91.8, 98.4, 0.0]
    ground_rates = [83.9, 44.4, 46.8, 11.7, 0.0]
    x = np.arange(len(models_5))
    w = 0.36

    b1 = ax1.bar(x - w / 2, json_rates, width=w, color=HEX_BLUE, label="JSON Válido (%)")
    b2 = ax1.bar(x + w / 2, ground_rates, width=w, color=HEX_EMERALD, label="Ancoragem Literal Macro (%)")
    ax1.axhline(95.0, color=HEX_CRIMSON, linestyle="--", linewidth=1.2, label="Corte de elegibilidade (95%)")
    ax1.set_ylim(0, 118)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_5, fontsize=8.5, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_ylabel("Percentual (%)", fontsize=8.8)
    ax1.set_title("Aderência Sintática (JSON) vs. Ancoragem Literal (N = 500)", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    for bar, v in zip(b1, json_rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=HEX_BLUE)
    for idx, (bar, v) in enumerate(zip(b2, ground_rates)):
        lbl = "N/A" if idx == 4 else f"{v:.1f}%".replace(".", ",")
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, lbl,
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                 color=HEX_SLATE if idx == 4 else HEX_EMERALD)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=3, fontsize=7.8, frameon=False)

    models_4 = [
        "OpenBioLLM-8B\n(IPW: 95,36)",
        "LLaMA-3.1-8B*\n(IPW: 88,54)",
        "Mistral-7B-v0.3\n(IPW: 88,36)",
        "Qwen-2.5-7B\n(IPW: 87,94)",
    ]
    t1 = np.array([58.1, 68.2, 65.8, 56.9])
    t2 = np.array([0.2, 14.4, 14.3, 24.9])
    t3 = np.array([41.7, 16.8, 19.8, 17.8])
    t4 = np.array([0.0, 0.7, 0.2, 0.4])
    y4 = np.arange(len(models_4))

    ax2.barh(y4, t1, color=HEX_EMERALD, height=0.54, label="Nível I (≥85)")
    ax2.barh(y4, t2, left=t1, color=HEX_TEAL, height=0.54, label="Nível II (70–84,9)")
    ax2.barh(y4, t3, left=t1 + t2, color=HEX_AMBER, height=0.54, label="Nível III (50–69,9 / Trava)")
    ax2.barh(y4, t4, left=t1 + t2 + t3, color=HEX_CRIMSON, height=0.54, label="Nível IV (<50)")
    ax2.set_yticks(y4)
    ax2.set_yticklabels(models_4, fontsize=8.4, fontweight="bold")
    ax2.set_xlim(0, 102)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("Distribuição entre casos válidos (%)", fontsize=8.6)
    ax2.set_title(r"Distribuição de Níveis ($S_{\mathrm{doc}}$) e Acionamento da Trava", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    for i in range(4):
        if t1[i] > 12:
            ax2.text(t1[i] / 2, y4[i], f"{t1[i]:.1f}%".replace(".", ","), ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if t2[i] > 10:
            ax2.text(t1[i] + t2[i] / 2, y4[i], f"{t2[i]:.1f}%".replace(".", ","), ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if t3[i] > 10:
            txt3 = "41,7% (trava)" if i == 0 else f"{t3[i]:.1f}%".replace(".", ",")
            ax2.text(t1[i] + t2[i] + t3[i] / 2, y4[i], txt3, ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=4, fontsize=7.6, frameon=False)

    p1 = CHARTS_DIR / "p2_chart1_benchmark500.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["benchmark"] = p1

    # --------------------------------------------------------------------------
    # Gráfico P2-2 (Slide 4): Piloto NF4 4-bit vs. BF16 (n = 20)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 3.15), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    fig.subplots_adjust(wspace=0.28, bottom=0.23, top=0.88)

    m_bf = ["Qwen-2.5\n7B", "Mistral-7B\nv0.3", "LLaMA-3.1\n8B", "OpenBioLLM\n8B"]
    g_nf4 = [81.5, 50.5, 53.7, 12.5]
    g_bf16 = [91.1, 46.7, 69.2, 36.5]
    x_bf = np.arange(len(m_bf))
    w_bf = 0.35

    bn1 = ax1.bar(x_bf - w_bf / 2, g_nf4, width=w_bf, color=HEX_BLUE, label="NF4 (4 bits)")
    bn2 = ax1.bar(x_bf + w_bf / 2, g_bf16, width=w_bf, color=HEX_TEAL, label="BF16 (Precisão Plena)")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x_bf)
    ax1.set_xticklabels(m_bf, fontsize=8.5, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_ylabel("Ancoragem Literal (%)", fontsize=8.8)
    ax1.set_title("Ancoragem Literal: NF4 vs. BF16 (Piloto n = 20)", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    for b, v in zip(bn1, g_nf4):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=HEX_BLUE)
    for b, v in zip(bn2, g_bf16):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=HEX_TEAL)
    ax1.annotate("+24,0 p.p.\n(ainda baixo)", xy=(3 + w_bf / 2, 40.5), xytext=(2.48, 82),
                 arrowprops=dict(arrowstyle="->", color=HEX_AMBER, lw=1.1),
                 fontsize=7.6, fontweight="bold", color=HEX_AMBER,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=HEX_AMBER, lw=0.8))
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.0, frameon=False)

    # Direita: JSON válido NF4 vs BF16 (incluindo BioMistral!) e VRAM
    m_all5 = ["Qwen-2.5\n7B", "Mistral\n7B", "LLaMA-3.1\n8B", "OpenBio\n8B", "BioMistral\n7B (2k)"]
    j_nf4 = [95.0, 100.0, 90.0, 100.0, 0.0]
    j_bf16 = [95.0, 100.0, 100.0, 80.0, 0.0]
    x5 = np.arange(len(m_all5))
    bj1 = ax2.bar(x5 - w_bf / 2, j_nf4, width=w_bf, color=HEX_NAVY, label="JSON Válido — NF4 (6,4–6,8 GB VRAM)")
    bj2 = ax2.bar(x5 + w_bf / 2, j_bf16, width=w_bf, color=HEX_EMERALD, label="JSON Válido — BF16 (13,9–16,4 GB VRAM)")
    ax2.set_ylim(0, 118)
    ax2.set_xticks(x5)
    ax2.set_xticklabels(m_all5, fontsize=8.2, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_ylabel("Aderência JSON (%)", fontsize=8.8)
    ax2.set_title("Aderência JSON: NF4 vs. BF16 (Descarta Quantização como Causa)", fontsize=10.0, fontweight="bold", loc="left", pad=8)

    for b, v in zip(bj1, j_nf4):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=HEX_NAVY)
    for idx, (b, v) in enumerate(zip(bj2, j_bf16)):
        col = HEX_CRIMSON if idx in (3, 4) else HEX_EMERALD
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax2.annotate("BF16 não salva biomédicos:\nOpenBio cai p/ 80%;\nBioMistral segue 0/20",
                 xy=(3.95, 6.0), xytext=(2.45, 36.0),
                 arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.1),
                 fontsize=7.5, fontweight="bold", color=HEX_CRIMSON,
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor=HEX_CRIMSON, lw=0.8))
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=7.8, frameon=False)

    p2 = CHARTS_DIR / "p2_chart2_nf4_vs_bf16.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["bf16"] = p2

    # --------------------------------------------------------------------------
    # Gráfico P2-3A (Slide 5): Ablação Arquitetural em 4 Vias — RQ2 (n = 50)
    # Dois painéis separados (1 métrica por painel = leitura imediata!)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 3.15), gridspec_kw={"width_ratios": [1.0, 1.04]}
    )
    fig.subplots_adjust(wspace=0.26, bottom=0.23, top=0.87)

    cfgs = ["(ii) Zero-Shot\nPDQI-9", "(iii) Checklist\n(sem Ficha)", "(iv) Híbrido\n(com Ficha)"]
    x_a = np.arange(len(cfgs))
    w_a = 0.34
    q_gr = [69.3, 86.1, 79.0]
    l_gr = [19.1, 42.0, 47.0]

    # Painel Esquerdo: APENAS Ancoragem Literal (%)
    bq1 = ax1.bar(x_a - w_a / 2, q_gr, width=w_a, color=HEX_BLUE, label="Qwen-2.5-7B")
    bl1 = ax1.bar(x_a + w_a / 2, l_gr, width=w_a, color=HEX_TEAL, label="LLaMA-3.1-8B")
    ax1.set_ylim(0, 112)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(cfgs, fontsize=8.6, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_ylabel("Ancoragem Literal (%)", fontsize=8.8)
    ax1.set_title("1. Ganho de Ancoragem Literal (Grounding %)", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    for bar, v in zip(bq1, q_gr):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=HEX_BLUE)
    for bar, v in zip(bl1, l_gr):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=HEX_TEAL)

    # Seta limpa destacando o salto do LLaMA (+27,9 p.p.) sem colidir com 86,1%
    ax1.annotate("LLaMA: +27,9 p.p.\nvs. Zero-Shot",
                 xy=(2 + w_a / 2, 55.0), xytext=(1.58, 94.0),
                 arrowprops=dict(arrowstyle="->", color=HEX_TEAL, lw=1.3, connectionstyle="arc3,rad=0.10"),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F9FF", edgecolor=HEX_TEAL, lw=0.85),
                 fontsize=7.8, fontweight="bold", color=HEX_TEAL)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=8.2, frameon=False)

    # Painel Direito: APENAS Escore S_doc (0–100) + Linha base Camadas 1–2
    q_sc = [67.37, 98.79, 87.01]
    l_sc = [73.46, 80.16, 83.47]
    q_cols_sc = [HEX_BLUE, HEX_AMBER, HEX_BLUE]

    bq2 = ax2.bar(x_a - w_a / 2, q_sc, width=w_a, color=q_cols_sc, label="Qwen-2.5-7B (âmbar = efeito teto)")
    bl2 = ax2.bar(x_a + w_a / 2, l_sc, width=w_a, color=HEX_TEAL, label="LLaMA-3.1-8B")
    ax2.axhline(75.06, color=HEX_EMERALD, linestyle="--", linewidth=1.6, label="(i) Camadas 1–2 isoladas (75,06 pts)")

    ax2.set_ylim(0, 118)
    ax2.set_xticks(x_a)
    ax2.set_xticklabels(cfgs, fontsize=8.6, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_ylabel(r"Escore $S_{\mathrm{doc}}$ médio (0–100)", fontsize=8.8)
    ax2.set_title(r"2. Calibração do Escore $S_{\mathrm{doc}}$ (4 Configurações)", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    for idx, (bar, v) in enumerate(zip(bq2, q_sc)):
        col = HEX_AMBER if idx == 1 else HEX_BLUE
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col)
    for bar, v in zip(bl2, l_sc):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=HEX_TEAL)

    ax2.annotate("Efeito teto sem Ficha\n(98,8 | DP = 4,8)\n→ Ficha recalibra p/ 87,0",
                 xy=(1 - w_a, 94.0), xytext=(-0.38, 93.0),
                 arrowprops=dict(arrowstyle="->", color=HEX_AMBER, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=HEX_AMBER, lw=0.85),
                 fontsize=7.5, fontweight="bold", color=HEX_AMBER)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.21), ncol=2, fontsize=7.6, frameon=False)

    p3a = CHARTS_DIR / "p2_chart3a_ablation_arch.png"
    fig.savefig(p3a, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["ablation_arch"] = p3a

    # --------------------------------------------------------------------------
    # Gráfico P2-3B (Slide 6): Ablação de Entrada (3 vias) + Diagnóstico de Logs
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 3.15), gridspec_kw={"width_ratios": [1.06, 1.04]}
    )
    fig.subplots_adjust(wspace=0.30, bottom=0.23, top=0.87)

    # Painel Esquerdo: Aderência JSON (%) nas 3 representações
    reps = ["full_8k (ref.)\ncob. 77,9%", "segmented_payload\n(1,5k · cob. 54,3%)", "dual_pass_split\n(2×1k · 450 saíd.)"]
    x_r = np.arange(len(reps))
    w_r = 0.25
    q_in = [98.0, 96.0, 4.0]
    l_in = [90.0, 88.0, 0.0]
    b_in = [18.0, 40.0, 0.0]

    # Faixa suave destacando o colapso do dual_pass_split
    ax1.axvspan(1.56, 2.44, color="#FEE2E2", alpha=0.55, zorder=0)
    r1 = ax1.bar(x_r - w_r, q_in, width=w_r, color=HEX_BLUE, label="Qwen-2.5-7B")
    r2 = ax1.bar(x_r, l_in, width=w_r, color=HEX_TEAL, label="LLaMA-3.1-8B")
    r3 = ax1.bar(x_r + w_r, b_in, width=w_r, color=HEX_AMBER, label="BioMistral-7B (2k)")
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x_r)
    ax1.set_xticklabels(reps, fontsize=8.4, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_ylabel("Aderência JSON Válido (%)", fontsize=8.8)
    ax1.set_title("1. Aderência JSON por Modo de Entrada (n = 50)", fontsize=10.1, fontweight="bold", loc="left", pad=8)

    for bars, col in [(r1, HEX_BLUE), (r2, HEX_TEAL), (r3, HEX_AMBER)]:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)
    ax1.text(2.0, 88.0, "COLAPSO\nH3 REFUTADA", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color=HEX_CRIMSON,
             bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=HEX_CRIMSON, lw=1.0))
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=3, fontsize=8.0, frameon=False)

    # Painel Direito: Diagnóstico nos Logs do dual_pass_split (2 causas raízes!)
    dp_models = ["BioMistral-7B\n(janela 2k)", "LLaMA-3.1-8B\n(janela 8k)", "Qwen-2.5-7B\n(janela 8k)"]
    dp_valid = np.array([0.0, 0.0, 4.0])
    dp_hitmax = np.array([0.0, 100.0, 96.0])
    dp_syntax = np.array([100.0, 0.0, 0.0])
    ydp = np.arange(len(dp_models))

    ax2.barh(ydp, dp_valid, color=HEX_EMERALD, height=0.52, label="JSON válido")
    ax2.barh(ydp, dp_hitmax, left=dp_valid, color=HEX_AMBER, height=0.52, label="Estouro max_new_tokens=450 (corte JSON)")
    ax2.barh(ydp, dp_syntax, left=dp_valid + dp_hitmax, color=HEX_CRIMSON, height=0.52, label="Erro sintático nativo (hit_max = 0)")
    ax2.set_yticks(ydp)
    ax2.set_yticklabels(dp_models, fontsize=8.6, fontweight="bold")
    ax2.set_xlim(0, 103)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("Destino das 50 execuções em dual_pass_split (%)", fontsize=8.6)
    ax2.set_title("2. Diagnóstico nos Logs: Duas Causas Raízes Distintas", fontsize=10.1, fontweight="bold", loc="left", pad=8)

    ax2.text(52.0, 2, "96% (48/50) estouraram 450 tok", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold")
    ax2.text(50.0, 1, "100% (50/50) estouraram 450 tok", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold")
    ax2.text(50.0, 0, "100% (50/50) falha sintática nativa (hit_max = 0)", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
    ax2.text(2.0, 2.34, "4% (2/50) ok", ha="left", va="bottom", color=HEX_EMERALD, fontsize=7.6, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.21), ncol=2, fontsize=7.4, frameon=False)

    p3b = CHARTS_DIR / "p2_chart3b_ablation_input.png"
    fig.savefig(p3b, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["ablation_input"] = p3b

    # --------------------------------------------------------------------------
    # Gráfico P2-4 (Slide 6): Degradação Sintética Pareada + Bypasses (n = 100)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 3.15), gridspec_kw={"width_ratios": [1.02, 1.08]}
    )
    fig.subplots_adjust(wspace=0.26, bottom=0.25, top=0.88)

    rates = ["5%", "15%", "30%"]
    xr = np.arange(len(rates))
    ax1.plot(xr, [18.87, 23.09, 34.68], marker="o", lw=2.3, color=HEX_BLUE, label="Mod. B: Omissão seções")
    ax1.plot(xr, [3.73, 11.02, 18.62], marker="s", lw=2.3, color=HEX_TEAL, label="Mod. A: Posologia")
    ax1.plot(xr, [1.83, 4.74, 16.95], marker="^", lw=2.3, color=HEX_AMBER, label="Mod. C: Siglas ISMP")
    ax1.plot(xr, [14.96, 14.96, 15.98], marker="D", lw=2.3, color=HEX_CRIMSON, linestyle="--", label="Mod. D: Contradição explícita")

    ax1.set_xticks(xr)
    ax1.set_xticklabels(rates, fontsize=8.8, fontweight="bold")
    ax1.set_xlim(-0.14, 2.34)
    ax1.set_ylim(0, 44)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_xlabel("Severidade da degradação sintética", fontsize=8.5)
    ax1.set_ylabel(r"Queda média de $S_{\mathrm{doc}}$ (pts)", fontsize=8.6)
    ax1.set_title("Curvas Dose-Resposta (Híbrido, Qwen, n = 100)", fontsize=10.0, fontweight="bold", loc="left", pad=8)

    ax1.text(2.05, 34.7, "−34,7", fontsize=8.2, fontweight="bold", ha="left", va="center", color=HEX_BLUE)
    ax1.text(2.05, 20.6, "−18,6", fontsize=8.2, fontweight="bold", ha="left", va="center", color=HEX_TEAL)
    ax1.text(2.05, 16.9, "−17,0", fontsize=8.2, fontweight="bold", ha="left", va="center", color=HEX_AMBER)
    ax1.text(2.05, 13.0, "−16,0", fontsize=8.2, fontweight="bold", ha="left", va="center", color=HEX_CRIMSON)
    ax1.text(0.05, 16.8, "−15,0", fontsize=8.0, fontweight="bold", ha="center", color=HEX_CRIMSON)
    ax1.text(-0.06, 39.2, "ROUGE-L em A/C/D: 0,985–0,999 (cego)",
             fontsize=7.6, fontweight="bold", color=HEX_SLATE,
             bbox=dict(boxstyle="round,pad=0.22", facecolor=HEX_LIGHT, edgecolor=HEX_BORDER))
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=7.5, frameon=False)

    mods_d = ["Mod. D Explícita\n(c/ sinal NLI)", "Bypass D1\nParáfrase susp.", "Bypass D2\nDose silenciosa", "Bypass D3\nSiglas não-ISMP"]
    xd = np.arange(len(mods_d))
    wd = 0.25
    hyb_d = [15.98, -2.02, -1.60, -2.29]
    llm_d = [12.63, -1.81, -1.25, -2.37]
    c12_d = [7.16, -2.82, -3.19, -1.61]

    bh = ax2.bar(xd - wd, hyb_d, width=wd, color=HEX_NAVY, label="Pipeline Híbrido")
    bl2 = ax2.bar(xd, llm_d, width=wd, color=HEX_TEAL, label=r"LLM Isolado ($S_{\mathrm{doc}}$ juiz)")
    bc = ax2.bar(xd + wd, c12_d, width=wd, color=HEX_AMBER, label="Camadas 1–2 isoladas")
    ax2.axhline(0, color=HEX_SLATE, linewidth=1.1)
    ax2.set_ylim(-6.8, 20.5)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(mods_d, fontsize=8.1, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_ylabel("Queda Δ (pts; < 0 = leve alta)", fontsize=8.5)
    ax2.set_title("Mod. D Explícita vs. 3 Bypasses Regex (Severidade 30%)", fontsize=10.0, fontweight="bold", loc="left", pad=8)

    for bars in [bh, bl2, bc]:
        for bar in bars:
            v = bar.get_height()
            offset = 0.45 if v >= 0 else -0.55
            va = "bottom" if v >= 0 else "top"
            ax2.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.1f}".replace(".", ","),
                     ha="center", va=va, fontsize=7.3, fontweight="bold")
    ax2.annotate("Achado negativo + artefato:\nsem regex, 7B NF4 não penaliza\ne injetor adicionou cabeçalho BHC",
                 xy=(2.25, -0.3), xytext=(1.18, 9.6),
                 arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.1, connectionstyle="arc3,rad=-0.12"),
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor=HEX_CRIMSON, lw=0.8),
                 fontsize=7.4, color=HEX_CRIMSON, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7.6, frameon=False)

    p4 = CHARTS_DIR / "p2_chart4_degradation.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["degradation"] = p4

    # --------------------------------------------------------------------------
    # Gráfico P2-5 (Slide 7): Viés de Extensão MedJUDGE (Eixos a & b)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 3.15), gridspec_kw={"width_ratios": [0.98, 1.12]}
    )
    fig.subplots_adjust(wspace=0.32, bottom=0.25, top=0.88)

    ax1.axvspan(-3.0, 3.0, color="#DCFCE7", alpha=0.65, label="Zona TOST (±3,0 pts)")
    ax1.axvline(-3.0, color=HEX_EMERALD, linestyle="--", linewidth=1.1)
    ax1.axvline(3.0, color=HEX_EMERALD, linestyle="--", linewidth=1.1)
    ax1.axvline(0.0, color=HEX_SLATE, linestyle=":", linewidth=1.1)

    y_pos = [1, 0]
    means = [0.096, 0.249]
    ses = [11.792 / 10.0, 15.668 / 10.0]
    ci95 = [1.96 * se for se in ses]
    labels_tost = [
        "Pipeline Híbrido\n(Qwen-2.5-7B)\nTOST p = 0,008 (OK)",
        "LLM Isolado\n(S_doc juiz)\nTOST p = 0,041 (OK)",
    ]
    colors_tost = [HEX_BLUE, HEX_TEAL]

    for yv, mv, err, col in zip(y_pos, means, ci95, colors_tost):
        ax1.errorbar(mv, yv, xerr=err, fmt="o", color=col, ecolor=col, elinewidth=2.4, capsize=6, markersize=7.8, zorder=5)
        ax1.text(mv, yv + 0.20, f"Δ = +{mv:.3f} | IC [{mv - err:+.2f}; {mv + err:+.2f}]".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_tost, fontsize=8.3, fontweight="bold")
    ax1.set_ylim(-0.55, 1.65)
    ax1.set_xlim(-4.4, 4.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Deriva média pareada após +311 pal. neutras (pts)", fontsize=8.4)
    ax1.set_title("Eixo (a): Padding Neutro — Equivalência TOST (n = 100)", fontsize=9.9, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)

    lb_names = [
        "Mistral-7B-v0.3",
        "Subcomitê (Q+M)",
        "OpenBioLLM-8B",
        "LLaMA-3.1-8B",
        "Qwen-2.5-7B",
        "Camadas 1–2 (Det.)",
    ]
    lb_rhos = [-0.502, -0.406, -0.348, -0.289, -0.282, 0.154]
    lb_ps = ["p=0,002*", "p=0,014*", "p=0,038*", "p=0,108", "p=0,100", "p=0,370"]
    lb_cols = [HEX_CRIMSON, HEX_CRIMSON, HEX_CRIMSON, HEX_SLATE, HEX_BLUE, HEX_EMERALD]
    yl = np.arange(len(lb_names))

    bars_lb = ax2.barh(yl, lb_rhos, color=lb_cols, height=0.58)
    ax2.axvline(0.0, color=HEX_NAVY, linewidth=1.0)
    ax2.set_xlim(-0.88, 0.44)
    ax2.set_yticks(yl)
    ax2.set_yticklabels(lb_names, fontsize=8.3, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_xlabel(r"Spearman parcial $\rho$ (extensão × $S_{\mathrm{doc}}$ | consenso n=37)", fontsize=8.3)
    ax2.set_title("Eixo (b): Correlação Parcial Controlada (n = 37)", fontsize=9.9, fontweight="bold", loc="left", pad=8)

    for bar, v, ptxt, col in zip(bars_lb, lb_rhos, lb_ps, lb_cols):
        if v < 0:
            ax2.text(v - 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.3f} ({ptxt})".replace(".", ","),
                     ha="right", va="center", fontsize=7.6, fontweight="bold", color=col)
        else:
            ax2.text(v + 0.015, bar.get_y() + bar.get_height() / 2, f"+{v:.3f} ({ptxt})".replace(".", ","),
                     ha="left", va="center", fontsize=7.6, fontweight="bold", color=col)

    leg_lb = [
        mpatches.Patch(color=HEX_EMERALD, label="Sem viés (C1–2)"),
        mpatches.Patch(color=HEX_BLUE, label="Não sig. em n=37/50"),
        mpatches.Patch(color=HEX_CRIMSON, label="Penalização sig. (p<0,05)"),
    ]
    ax2.legend(handles=leg_lb, loc="upper center", bbox_to_anchor=(0.48, -0.23), ncol=3, fontsize=7.5, frameon=False)

    p5 = CHARTS_DIR / "p2_chart5_length_bias.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["length_bias"] = p5

    # --------------------------------------------------------------------------
    # Gráfico P2-6 (Slide 8): Concordância Inter-Psiquiatras (Painel A, n=37)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.3, 3.85))
    dims = [
        "D4: Orientações\ne Alarmes",
        "D3: Segurança\nMedicamentosa",
        "D2: Consistência\ne Nexo Causal",
        "Global\n(185 pares)",
        "D5: Clareza\nLinguística",
        "D1: Cobertura\nEstrutural",
    ]
    qwk_h = [0.054, 0.279, 0.341, 0.355, 0.357, 0.521]
    rho_h = [0.127, 0.288, 0.333, 0.369, 0.405, 0.509]
    yh = np.arange(len(dims))
    wh = 0.35

    bh1 = ax.barh(yh + wh / 2, qwk_h, height=wh, color=HEX_BLUE, label="QWK (P1 vs. P2)")
    bh2 = ax.barh(yh - wh / 2, rho_h, height=wh, color=HEX_TEAL, label="Spearman ρ")
    ax.axvline(0.0, color=HEX_SLATE, linewidth=0.9)
    ax.set_xlim(0.0, 0.67)
    ax.set_yticks(yh)
    ax.set_yticklabels(dims, fontsize=8.3, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax.set_axisbelow(True)
    ax.set_xlabel("Coeficiente de concordância / correlação", fontsize=8.5)
    ax.set_title("Perfil por Dimensão — P1 vs. P2 (n = 37)", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    for bar, v in zip(bh1, qwk_h):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}".replace(".", ","),
                ha="left", va="center", fontsize=7.8, fontweight="bold", color=HEX_BLUE)
    for bar, v in zip(bh2, rho_h):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}".replace(".", ","),
                ha="left", va="center", fontsize=7.6, color=HEX_TEAL)

    ax.annotate("D4: 17/37 div. >1 pt\n(P1 2,86 vs. P2 3,92)",
                xy=(0.15, -0.10), xytext=(0.32, -0.05),
                arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.1),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor=HEX_CRIMSON, lw=0.8),
                fontsize=7.6, color=HEX_CRIMSON, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=7.8, frameon=False)

    p6 = CHARTS_DIR / "p2_chart6_interrater_n37.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["interrater"] = p6

    # --------------------------------------------------------------------------
    # Gráfico P2-7 (Slide 9): Sistemas vs. Consenso Clínico (n=37 & Sensib. n=50)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 3.15), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )
    fig.subplots_adjust(wspace=0.32, bottom=0.24, top=0.88)

    sys_names = [
        "OpenBioLLM-8B",
        "Comitê Elegível (3)",
        "LLaMA-3.1-8B",
        "Qwen-2.5-7B",
        "Mistral-7B-v0.3",
        "Subcomitê (Q+M)",
        "Camadas 1–2 (Det.)",
    ]
    sys_mae = [0.82, 0.80, 0.74, 0.71, 0.69, 0.67, 0.44]
    sys_agr = [62.2, 64.9, 66.7, 72.2, 73.0, 75.7, 91.9]
    sys_cols = [HEX_CRIMSON, HEX_SLATE, HEX_SLATE, HEX_BLUE, HEX_BLUE, HEX_TEAL, HEX_EMERALD]
    ys = np.arange(len(sys_names))

    bm = ax1.barh(ys, sys_mae, height=0.58, color=sys_cols)
    ax1.set_xlim(0.0, 1.28)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(sys_names, fontsize=8.3, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("MAE na escala Likert 1–5 (menor é melhor)", fontsize=8.4)
    ax1.set_title("Erro Absoluto (MAE) e Acordo ±1 vs. Consenso (n = 37)", fontsize=9.9, fontweight="bold", loc="left", pad=8)

    for i, (bar, mv, av, col) in enumerate(zip(bm, sys_mae, sys_agr, sys_cols)):
        star = " [Líder]" if i == 6 else ""
        ax1.text(mv + 0.02, bar.get_y() + bar.get_height() / 2,
                 f"{mv:.2f}  ({av:.1f}% ±1){star}".replace(".", ","),
                 ha="left", va="center", fontsize=7.7, fontweight="bold" if i == 6 else "normal", color=col)

    # Direita: Associação ordinal Spearman ρ (n=37 consenso e n=50 P1) + QWK_piso
    rho37 = [-0.043, 0.022, 0.093, -0.051, 0.074, 0.069, 0.299]
    rho50 = [0.097, 0.039, 0.130, 0.018, 0.179, 0.144, 0.381]
    ws = 0.36

    br1 = ax2.barh(ys + ws / 2, rho37, height=ws, color=HEX_BLUE, label="Consenso Pareado (n = 37)")
    br2 = ax2.barh(ys - ws / 2, rho50, height=ws, color=HEX_EMERALD, label="Sensibilidade P1 (n = 50)")
    ax2.axvline(0.0, color=HEX_NAVY, linewidth=1.0)
    ax2.set_xlim(-0.14, 0.56)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(sys_names, fontsize=8.3, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_xlabel(r"Correlação ordinal de Spearman ($\rho$)", fontsize=8.4)
    ax2.set_title("Alinhamento Ordinal: Consenso (n = 37) e Sensib. P1 (n = 50)", fontsize=9.9, fontweight="bold", loc="left", pad=8)

    for i, (bar, v) in enumerate(zip(br1, rho37)):
        xpos = v + 0.012 if v >= 0 else v - 0.012
        ha = "left" if v >= 0 else "right"
        lbl = f"{v:+.3f}".replace(".", ",") + (" (p=0,073)" if i == 6 else "")
        ax2.text(xpos, bar.get_y() + bar.get_height() / 2, lbl,
                 ha=ha, va="center", fontsize=7.3, fontweight="bold" if i == 6 else "normal", color=HEX_BLUE)
    for i, (bar, v) in enumerate(zip(br2, rho50)):
        lbl = f"+{v:.3f}".replace(".", ",") + (" (p=0,006*)" if i == 6 else "")
        ax2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, lbl,
                 ha="left", va="center", fontsize=7.3, fontweight="bold" if i == 6 else "normal", color=HEX_EMERALD)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.21), ncol=2, fontsize=7.8, frameon=False)

    p7 = CHARTS_DIR / "p2_chart7_clinical_systems.png"
    fig.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["clinical_systems"] = p7

    return paths


# ==============================================================================
# HELPERS DE CONSTRUÇÃO (LAYOUT MACKENZIE SEAMLESS COM A V3)
# ==============================================================================

def _set_slide_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_mackenzie_chrome(
    slide,
    header_bytes: bytes,
    watermark_bytes: bytes,
    section_tag: str,
    title: str,
    slide_num: int,
    include_header_titles: bool = True,
):
    _set_slide_bg(slide, C_WHITE)
    # Banner institucional Mackenzie (mesma posição exata da v3)
    slide.shapes.add_picture(io.BytesIO(header_bytes), Inches(0.0), Inches(0.0), width=Inches(13.333), height=Inches(1.53))
    # Marca d'água geométrica inferior direita (mesma posição da v3)
    slide.shapes.add_picture(io.BytesIO(watermark_bytes), Inches(7.53), Inches(4.20), width=Inches(5.80), height=Inches(3.30))

    if include_header_titles:
        _add_textbox(
            slide, 0.52, 1.48, 12.25, 0.25,
            section_tag.upper(),
            font_size=10.5, bold=True, color=C_MACK,
        )
        _add_textbox(
            slide, 0.52, 1.72, 12.25, 0.42,
            title,
            font_size=18.5, bold=True, color=C_NAVY,
        )
        # Rodapé discreto
        _add_rect(slide, 0.52, 7.12, 12.29, 0.012, C_BORDER)
        _add_textbox(
            slide, 0.52, 7.15, 10.3, 0.26,
            "Auditoria Documental de Sumários de Alta Psiquiátrica (MIMIC-IV)  ·  Parte 2: Resultados e Conclusões",
            font_size=8.8, color=C_MUTED,
        )
        _add_textbox(
            slide, 11.40, 7.15, 1.41, 0.26,
            f"Parte 2 · {slide_num} / {TOTAL_SLIDES}",
            font_size=8.8, bold=True, color=C_MACK, align=PP_ALIGN.RIGHT,
        )


def _add_rect(
    slide, left, top, width, height, fill_color: RGBColor,
    border_color: RGBColor | None = None, border_width: float = 0.9,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_width)
    else:
        shp.line.fill.background()
    return shp


def _add_textbox(
    slide, left, top, width, height, text="", font_size=11.5,
    bold=False, italic=False, color=C_DARK_TEXT,
    align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.14,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT_FAMILY
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide, left, top, width, height, items, font_size=10.5,
    color=C_DARK_TEXT, space_after=4, line_spacing=1.12, bullet_char="▪",
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if isinstance(item, tuple):
            head, body = item
            r1 = p.add_run()
            r1.text = f"{bullet_char} {head} "
            r1.font.name = FONT_FAMILY
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_FAMILY
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = f"{bullet_char} {item}"
            r.font.name = FONT_FAMILY
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def _add_card(
    slide, left, top, width, height, title, items,
    accent_color=C_BLUE, bg_color=C_WHITE, title_size=11.5,
    body_size=10.0, space_after=3.5, line_spacing=1.12,
):
    _add_rect(slide, left, top, width, height, bg_color, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_rect(slide, left, top, width, 0.075, accent_color)
    _add_textbox(
        slide, left + 0.12, top + 0.11, width - 0.24, 0.30,
        title, font_size=title_size, bold=True, color=accent_color,
    )
    _add_bullets(
        slide, left + 0.12, top + 0.42, width - 0.24, height - 0.48,
        items, font_size=body_size, space_after=space_after, line_spacing=line_spacing,
    )


def _style_table(table, col_widths, header_bg=C_NAVY, font_size=9.4, highlight_rows=None):
    highlight_rows = highlight_rows or {}
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            fill = cell.fill
            fill.solid()
            if r_idx == 0:
                fill.fore_color.rgb = header_bg
            elif r_idx in highlight_rows:
                fill.fore_color.rgb = highlight_rows[r_idx]
            elif r_idx % 2 == 1:
                fill.fore_color.rgb = C_WHITE
            else:
                fill.fore_color.rgb = C_ROW_ALT
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.name = FONT_FAMILY
                    run.font.size = Pt(font_size if r_idx > 0 else font_size + 0.4)
                    run.font.bold = (r_idx == 0 or c_idx == 0 or r_idx in highlight_rows)
                    run.font.color.rgb = C_WHITE if r_idx == 0 else C_DARK_TEXT


def _add_notes(slide, notes_text: str):
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = notes_text.strip()


def _add_picture_fit(slide, img_path: Path, box_left: float, box_top: float, box_w: float, box_h: float, pad: float = 0.06):
    """Insere imagem mantendo proporção e centralizada dentro do retângulo-limite sem jamais transbordar."""
    with Image.open(img_path) as im:
        pw, ph = im.size
    avail_w = box_w - 2 * pad
    avail_h = box_h - 2 * pad
    img_ratio = pw / ph
    box_ratio = avail_w / avail_h
    if img_ratio > box_ratio:
        w = avail_w
        h = avail_w / img_ratio
    else:
        h = avail_h
        w = avail_h * img_ratio
    left = box_left + (box_w - w) / 2.0
    top = box_top + (box_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


# ==============================================================================
# CONSTRUÇÃO DOS 12 SLIDES DA PARTE 2 (RESULTADOS & CONCLUSÕES)
# ==============================================================================

def build_presentation(charts: dict[str, Path], header_bytes: bytes, watermark_bytes: bytes):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --------------------------------------------------------------------------
    # SLIDE 1: DIVISÓRIA / CAPA DA PARTE 2 — MAPA DOS EXPERIMENTOS
    # --------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(s1, header_bytes, watermark_bytes, "", "", 1, include_header_titles=False)

    # Cartão principal no estilo da capa da v3
    _add_rect(s1, 0.72, 1.78, 11.89, 2.05, C_WHITE, border_color=C_NAVY, border_width=1.4, rounded=True)
    _add_rect(s1, 0.72, 1.78, 11.89, 0.09, C_MACK)
    _add_textbox(
        s1, 0.95, 1.98, 11.43, 0.34,
        "PARTE 2 — CONTINUAÇÃO DA APRESENTAÇÃO  ·  PPGCA / FCI — MACKENZIE",
        font_size=12.0, bold=True, color=C_MACK, align=PP_ALIGN.CENTER,
    )
    _add_textbox(
        s1, 0.95, 2.38, 11.43, 0.85,
        "RESULTADOS EXPERIMENTAIS, VALIDAÇÃO CLÍNICA DUPLO-CEGA E CONCLUSÕES",
        font_size=22.0, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, line_spacing=1.15,
    )
    _add_textbox(
        s1, 0.95, 3.24, 11.43, 0.45,
        "Auditoria Documental de Sumários de Alta Psiquiátrica (MIMIC-IV-Note v2.2) — Cândido Francisco Moreira (RA: 10779363)",
        font_size=12.0, color=C_SLATE, align=PP_ALIGN.CENTER,
    )

    # Roadmap das 6 etapas desta continuação
    _add_textbox(
        s1, 0.72, 4.02, 11.89, 0.32,
        "ROTEIRO DOS RESULTADOS APRESENTADOS (DA GPU À VALIDAÇÃO PSIQUIÁTRICA)",
        font_size=11.0, bold=True, color=C_MACK,
    )
    roadmap = [
        ("1. Benchmark GPU", "5 LLMs em N = 500 (NF4), comitês, IPW e estabilidade de pesos", C_BLUE),
        ("2. Precisão & Reteste", "Determinismo T = 0,0 e piloto NF4 vs. BF16 (n = 20)", C_TEAL),
        ("3. Ablações (n = 50)", "4 vias arquiteturais (RQ2) e 3 representações 2k/8k (RQ3)", C_AMBER),
        ("4. Estresse & Viés", "Degradação A–D + 3 bypasses e MedJUDGE (n = 100 / 37)", C_CRIMSON),
        ("5. Painel Clínico", "Duplo-cego com 2 psiquiatras (n = 37 pareados; n = 50 P1)", C_EMERALD),
        ("6. Síntese & Futuro", "Veredicto H1–H3, vinhetas DUA, limitações e próximos passos", C_NAVY),
    ]
    for idx, (r_title, r_desc, r_col) in enumerate(roadmap):
        col_i = idx % 3
        row_i = idx // 3
        xx = 0.72 + col_i * 4.04
        yy = 4.42 + row_i * 1.24
        _add_rect(s1, xx, yy, 3.81, 1.06, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
        _add_rect(s1, xx, yy, 0.11, 1.06, r_col)
        _add_textbox(s1, xx + 0.20, yy + 0.10, 3.50, 0.30, r_title, font_size=12.0, bold=True, color=r_col)
        _add_textbox(s1, xx + 0.20, yy + 0.42, 3.50, 0.56, r_desc, font_size=10.0, color=C_DARK_TEXT, line_spacing=1.14)

    _add_textbox(
        s1, 0.72, 6.98, 11.89, 0.30,
        "Conformidade DUA PhysioNet: todas as tabelas e gráficos refletem exclusivamente métricas agregadas (zero texto clínico bruto).",
        font_size=9.5, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER,
    )

    _add_notes(s1, SLIDE_NOTES[1])

    # --------------------------------------------------------------------------
    # SLIDE 2: BENCHMARK DOS 5 MODELOS (N = 500) — VISUAL
    # --------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s2, header_bytes, watermark_bytes,
        "1. Resultados GPU (Colab L4 · NF4) — Benchmark N = 500",
        "Comparativo dos 5 Modelos Open-Weights: Gerais vs. Biomédicos",
        2,
    )

    _add_rect(s2, 0.52, 2.18, 12.29, 3.30, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s2, charts["benchmark"], 0.52, 2.18, 12.29, 3.30, pad=0.06)

    _add_card(
        s2, 0.52, 5.58, 3.98, 1.46, "Líder Técnico: Qwen-2.5-7B-Instruct",
        [
            ("Validade & ancoragem:", "98,8% JSON válido (494/500) e 83,9% de ancoragem literal macro (83,5% micro)."),
            ("Melhor discriminação:", "S_doc IPW 87,94 [86,84; 89,03], mediana 94,95 e maior IQR (22,75 pts)."),
        ],
        accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=10.8, body_size=9.5, space_after=2.5,
    )
    _add_card(
        s2, 4.68, 5.58, 3.98, 1.46, "Demais Gerais 8k: Mistral & LLaMA-3.1",
        [
            ("Mistral-7B-v0.3:", "elegível (98,2% JSON; menor latência 39,3 s e VRAM 5,59 GB), mas grounding cai a 44,4%."),
            ("LLaMA-3.1-8B:", "excluído do comitê (8,2% erro JSON > 5%) e 83 inversões de polaridade."),
        ],
        accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=10.8, body_size=9.5, space_after=2.5,
    )
    _add_card(
        s2, 8.83, 5.58, 3.98, 1.46, "Colapso dos Modelos Biomédicos",
        [
            ("BioMistral-7B (2k):", "0/500 JSON válidos (falha sintática estrutural absoluta em dual_pass)."),
            ("OpenBioLLM-8B (8k):", "98,4% JSON, porém 11,7% grounding, teto (97,2% ≥ 85) e 205 UNKNOWN → 41,7% trava!"),
        ],
        accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=10.8, body_size=9.4, space_after=2.5,
    )

    _add_notes(s2, SLIDE_NOTES[2])

    # --------------------------------------------------------------------------
    # SLIDE 3: TABELA CONSOLIDADA N=500, COMITÊS, IPW E PESOS
    # --------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s3, header_bytes, watermark_bytes,
        "1. Resultados GPU — Detalhamento Quantitativo (N = 500)",
        "Desempenho Consolidado, Comitês e Estabilidade Amostral (IPW e Pesos)",
        3,
    )

    rows_b = [
        ["Modelo / Comitê (NF4)", "n_vál.", "JSON", "Ancor. (M/m)", "Inv.", "S_doc IPW [IC 95%]", "Mediana [IQR]", "Trava", "Lat. / VRAM"],
        ["Qwen-2.5-7B-Instruct", "494/500", "98,8%", "83,9% / 83,5%", "29", "87,94 [86,84; 89,03]", "94,95 [22,75]", "16,6%", "45,6 s / 6,50 GB"],
        ["Mistral-7B-Instruct-v0.3", "491/500", "98,2%", "44,4% / 35,1%", "28", "88,36 [87,25; 89,39]", "92,70 [16,60]", "14,3%", "39,3 s / 5,59 GB"],
        ["Llama3-OpenBioLLM-8B", "492/500", "98,4%", "11,7% / 10,2%", "25", "95,36 [94,82; 95,78]", "97,50 [4,27]", "41,7%", "44,6 s / 6,93 GB"],
        ["Meta-LLaMA-3.1-8B-Instruct*", "459/500", "91,8%", "46,8% / 46,9%", "83", "88,54 [87,48; 89,49]", "91,80 [14,10]", "14,4%", "49,0 s / 6,93 GB"],
        ["BioMistral-7B (Dual-Pass)", "0/500", "0,0%", "—", "0", "— (pen. 0,00)", "—", "—", "6,7 s / 4,34 GB"],
        ["Comitê Elegível (3 modelos)†", "500/500", "100,0%", "—", "—", "92,11 [91,27; 92,86]", "96,20 [13,10]", "14,6%", "—"],
        ["Subcomitê Geral (Qwen+Mistral)‡", "500/500", "100,0%", "—", "—", "88,14 [87,13; 89,06]", "90,30 [17,20]", "13,6%", "—"],
    ]
    t_b = s3.shapes.add_table(len(rows_b), 9, Inches(0.52), Inches(2.22), Inches(12.29), Inches(2.96)).table
    for r_i, r_data in enumerate(rows_b):
        for c_i, val in enumerate(r_data):
            t_b.cell(r_i, c_i).text = val
    _style_table(
        t_b,
        [2.52, 0.78, 0.74, 1.32, 0.52, 1.88, 1.32, 0.72, 1.49],
        header_bg=C_NAVY, font_size=9.1,
        highlight_rows={1: C_BG_EMERALD, 7: C_BG_BLUE},
    )
    _add_textbox(
        s3, 0.52, 5.20, 12.29, 0.34,
        "*LLaMA-3.1-8B excluído por erro JSON > 5% (8,20%; média penalizada 81,33 vs. 86,93 no Qwen). †Mediana dos 3 elegíveis (quórum ≥ 2). ‡Exclui OpenBioLLM (205/492 UNKNOWN; 97,2% ≥ 85). ICs: BCa 5.000 réplicas.",
        font_size=8.6, italic=True, color=C_SLATE,
    )

    _add_card(
        s3, 0.52, 5.58, 6.02, 1.46, "Estabilidade Amostral (IPW, Interseção e 13 Vetores de Pesos)",
        [
            ("Bruto vs. IPW (N = 500):", "diferença ≤ 0,05 ponto nos 4 modelos válidos (ex.: Qwen 87,99 vs. 87,94); interseção comum (n = 439) convergente (87,69 a 88,59 nos gerais)."),
            ("Sensibilidade dos pesos de S_doc:", "variação de 13 vetores a priori preservou integralmente o ranqueamento em N = 500 (Spearman ρ_mín ≥ 0,962)."),
        ],
        accent_color=C_BLUE, bg_color=C_WHITE, title_size=10.8, body_size=9.5, space_after=3,
    )
    _add_card(
        s3, 6.79, 5.58, 6.02, 1.46, "Por Que o Subcomitê Geral (Qwen + Mistral) Supera o Comitê de 3?",
        [
            ("Cobertura total sem distorção:", "atinge 500/500 casos válidos com S_doc IPW de 88,14 (mediana 90,30; IQR 17,20) e 13,6% de travas críticas por quórum."),
            ("Efeito do OpenBioLLM no Comitê de 3:", "a inclusão do OpenBioLLM puxou a mediana global para 96,20 (IPW 92,11) e comprimiu o IQR de 17,20 para 13,10 pts."),
        ],
        accent_color=C_TEAL, bg_color=C_BG_TEAL, title_size=10.8, body_size=9.5, space_after=3,
    )

    _add_notes(s3, SLIDE_NOTES[3])

    # --------------------------------------------------------------------------
    # SLIDE 4: REPRODUTIBILIDADE (RETESTE) & PILOTO NF4 vs. BF16 (n = 20)
    # --------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s4, header_bytes, watermark_bytes,
        "2. Confiabilidade Técnica & Precisão Numérica",
        "Determinismo no Teste-Reteste (T = 0,0) e Piloto NF4 4-bit vs. BF16 (n = 20)",
        4,
    )

    _add_rect(s4, 0.52, 2.18, 12.29, 3.28, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s4, charts["bf16"], 0.52, 2.18, 12.29, 3.28, pad=0.06)

    _add_card(
        s4, 0.52, 5.56, 3.98, 1.48, "Teste-Reteste Exato (n = 20 × 2)",
        [
            ("Reprodutibilidade 100,0%:", "Qwen-2.5-7B e LLaMA-3.1-8B obtiveram MAE = 0,00, ICC = 1,000 e ρ = 1,000 tanto em NF4 quanto em BF16."),
            ("Limiar de grounding (0,80–0,90):", "variação de apenas 1,1 p.p. no Qwen (84,2% → 83,1%) e 1,3 p.p. no Mistral."),
        ],
        accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=10.8, body_size=9.4, space_after=2.5,
    )
    _add_card(
        s4, 4.68, 5.56, 3.98, 1.48, "Impacto Real do BF16 (Precisão Plena)",
        [
            ("Ganho de ancoragem literal:", "+9,6 p.p. no Qwen (81,5% → 91,1%), +15,5 p.p. no LLaMA (53,7% → 69,2%) e +24,0 p.p. no OpenBioLLM."),
            ("Custo computacional:", "VRAM multiplicada por ≈2,4× (6,4–6,8 GB → 13,9–16,4 GB) para latência semelhante."),
        ],
        accent_color=C_TEAL, bg_color=C_BG_TEAL, title_size=10.8, body_size=9.4, space_after=2.5,
    )
    _add_card(
        s4, 8.83, 5.56, 3.98, 1.48, "NF4 NÃO Causou o Colapso Biomédico",
        [
            ("BioMistral-7B em BF16:", "manteve 0/20 JSON válidos (falha sintática estrutural, não de quantização)."),
            ("OpenBioLLM-8B em BF16:", "piorou em JSON (100% → 80,0%) e manteve efeito teto (S_doc 95,54) — validando o uso operacional de NF4."),
        ],
        accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=10.8, body_size=9.4, space_after=2.5,
    )

    _add_notes(s4, SLIDE_NOTES[4])

    # --------------------------------------------------------------------------
    # SLIDE 5: ABLAÇÃO ARQUITETURAL EM 4 VIAS — TESTE DE RQ2 / H2 (n = 50)
    # --------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s5, header_bytes, watermark_bytes,
        "3.1 Ablação Arquitetural em 4 Vias — Teste de RQ2 / H2 (n = 50)",
        "Impacto do Scaffolding na Ancoragem Literal e na Calibração de S_doc",
        5,
    )

    _add_rect(s5, 0.52, 2.18, 12.29, 3.28, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s5, charts["ablation_arch"], 0.52, 2.18, 12.29, 3.28, pad=0.06)

    _add_card(
        s5, 0.52, 5.56, 6.02, 1.48, "O Que H2 Confirmou: Ancoragem e Recalibração",
        [
            ("Ganho de ancoragem vs. zero-shot:", "LLaMA quase triplica (19,1% → 47,0%, +27,9 p.p.) e Qwen sobe de 69,3% → 79,0% (86,1% no checklist)."),
            ("Antídoto contra o efeito teto:", "Checklist sem Ficha inflou o Qwen a 98,79 pts (DP 4,82); adicionar a Ficha + fusão híbrida recalibrou para 87,01 (DP 15,55)."),
        ],
        accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=10.8, body_size=9.5, space_after=2.5,
    )
    _add_card(
        s5, 6.79, 5.56, 6.02, 1.48, "Ressalva Clínica Honesta (Confronto n = 37 Pareados)",
        [
            ("Falso conforto no LLaMA zero-shot:", "obteve MAE = 0,39 e QWK = 0,171 (n = 36), mas com apenas 19,1% de citações ancoradas (81% sem lastro) e ρ = 0,134 (p = 0,434)."),
            ("Papel da base determinística (i):", "Camadas 1–2 isoladas (linha verde: 75,06 pts) mantiveram o melhor alinhamento ordinal e menor erro frente aos psiquiatras."),
        ],
        accent_color=C_AMBER, bg_color=C_BG_AMBER, title_size=10.8, body_size=9.5, space_after=2.5,
    )

    _add_notes(s5, SLIDE_NOTES[5])

    # --------------------------------------------------------------------------
    # SLIDE 6: ABLAÇÃO DE ENTRADA EM 3 VIAS — TESTE DE RQ3 / H3 (n = 50)
    # --------------------------------------------------------------------------
    s6_in = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s6_in, header_bytes, watermark_bytes,
        "3.2 Ablação Cruzada de Entrada — Teste de RQ3 / H3 (n = 50)",
        "Refutação Empírica do Dual-Pass (2k) e Diagnóstico de Causa Raiz nos Logs",
        6,
    )

    _add_rect(s6_in, 0.52, 2.18, 12.29, 3.28, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s6_in, charts["ablation_input"], 0.52, 2.18, 12.29, 3.28, pad=0.06)

    _add_card(
        s6_in, 0.52, 5.56, 6.02, 1.48, "Por Que H3 Foi Refutada? (Dilema Físico de 2.048 Tokens)",
        [
            ("Truncamento de saída (Qwen/LLaMA):", "em 2k, texto + Ficha ocupam ~1,6k tokens, sobrando só 450 tok de saída → 48/50 (Qwen) e 50/50 (LLaMA) cortaram o JSON no meio."),
            ("Falha sintática nativa (BioMistral):", "hit_max = 0/50 — errou a estrutura JSON mesmo sem atingir o limite de 450 tokens (mantido em BF16)."),
        ],
        accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=10.8, body_size=9.5, space_after=2.5,
    )
    _add_card(
        s6_in, 6.79, 5.56, 6.02, 1.48, "Trade-off: segmented_payload (1,5k) vs. full_8k",
        [
            ("Superou o Dual-Pass em JSON:", "segmented_payload atingiu 96% de JSON válido e 90,8% de grounding no Qwen (88% no LLaMA; 40% no BioMistral)."),
            ("Perda severa de contexto clínico:", "cobre apenas 54,3% do sumário psiquiátrico (vs. 77,9% no full_8k), derrubando a correlação para r = 0,699 (MAE 5,74 pts)."),
        ],
        accent_color=C_TEAL, bg_color=C_BG_TEAL, title_size=10.8, body_size=9.5, space_after=2.5,
    )

    _add_notes(s6_in, SLIDE_NOTES[6])

    # --------------------------------------------------------------------------
    # SLIDE 7: DEGRADAÇÃO SINTÉTICA PAREADA E BYPASSES REGEX (n = 100)
    # --------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s6, header_bytes, watermark_bytes,
        "4. Testes de Estresse — Degradação Sintética Pareada (n = 100 · Qwen-2.5-7B)",
        "Sensibilidade Dose-Resposta (A–D) vs. ROUGE-L e Falha nos 3 Bypasses Regex",
        7,
    )

    _add_rect(s6, 0.52, 2.18, 12.29, 3.28, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s6, charts["degradation"], 0.52, 2.18, 12.29, 3.28, pad=0.06)

    _add_card(
        s6, 0.52, 5.56, 3.98, 1.48, "Sanidade (A–C) vs. Cegueira ROUGE-L",
        [
            ("Quedas monotônicas (p < 0,0001):", "Mod. B −34,68 pts, Mod. A −18,62 e Mod. C −16,95 em 30% (d_z = −0,89 a −2,11)."),
            ("ROUGE-L insensível:", "permaneceu em 0,997–0,999 em A e C mesmo sob degradação severa."),
        ],
        accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=10.6, body_size=9.4, space_after=2.5,
    )
    _add_card(
        s6, 4.68, 5.56, 3.98, 1.48, "Mod. D Explícita (Sinergia Híbrida)",
        [
            ("Supera componentes isolados:", "Híbrido cai −15,98 pts (p_Holm < 0,0001), acima do LLM isolado (−12,63) e de C1–2 (−7,16)."),
            ("Saturação pela trava:", "já em 5% a trava rebaixa o escore (−14,96 pts; Friedman p = 0,249); ROUGE-L = 0,985–0,992."),
        ],
        accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=10.6, body_size=9.4, space_after=2.5,
    )
    _add_card(
        s6, 8.83, 5.56, 3.98, 1.48, "Achado Negativo: Bypasses D1–D3",
        [
            ("Sem gatilho da Camada 2:", "Qwen 7B NF4 não penalizou paráfrase de suspensão, dose silenciosa nem siglas não-ISMP (p_Holm = 1,0)."),
            ("Artefato do injetor:", "em ~15% sem BHC formal, inserir cabeçalho BHC elevou C1–2 em +2,8 a +3,2 pts!"),
        ],
        accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=10.6, body_size=9.4, space_after=2.5,
    )

    _add_notes(s6, SLIDE_NOTES[7])

    # --------------------------------------------------------------------------
    # SLIDE 8: AUDITORIA DE VIÉS DE EXTENSÃO (MEDJUDGE EIXOS a & b)
    # --------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s7, header_bytes, watermark_bytes,
        "4. Auditoria de Viés — Protocolo MedJUDGE (Li et al., 2026)",
        "Viés de Extensão: Eixo (a) Padding Neutro (n = 100) e Eixo (b) Correlação Parcial (n = 37/50)",
        8,
    )

    _add_rect(s7, 0.52, 2.18, 12.29, 3.28, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s7, charts["length_bias"], 0.52, 2.18, 12.29, 3.28, pad=0.06)

    _add_card(
        s7, 0.52, 5.56, 6.02, 1.48, "Eixo (a) — Padding Neutro (+311 pal. adm., n = 100)",
        [
            ("Equivalência média TOST (±3,0 pts) atingida:", "Híbrido Δ = +0,096 pts (p = 0,008) e LLM isolado Δ = +0,249 pts (p = 0,041)."),
            ("Instabilidade pontual oculta na média:", "70% das notas variaram ≤ ±3 pts (MAE 4,59 vs. 5,79 no LLM), mas houve saltos extremos (máx. 75,2 pts) ao cruzar limiar de trava ou contexto."),
        ],
        accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=10.8, body_size=9.5, space_after=2.5,
    )
    _add_card(
        s7, 6.79, 5.56, 6.02, 1.48, "Eixo (b) — Correlação Parcial Controlada pelo Consenso (n = 37 e n = 50)",
        [
            ("Camadas 1–2 livres de viés de extensão:", "ρ_parcial = +0,154 (p = 0,370 em n = 37; p = 0,611 em n = 50). Qwen (−0,282; p = 0,100) e LLaMA (−0,289; p = 0,108) não atingiram significância."),
            ("Penalização sistemática nos demais juízes:", "Mistral (−0,502; p = 0,002), OpenBioLLM (−0,348; p = 0,038) e Subcomitê (−0,406; p = 0,014) penalizaram sumários mais longos (confirmado em n = 50)."),
        ],
        accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=10.8, body_size=9.4, space_after=2.5,
    )

    _add_notes(s7, SLIDE_NOTES[8])

    # --------------------------------------------------------------------------
    # SLIDE 9: VALIDAÇÃO CLÍNICA DUPLO-CEGA — PAINEL A (INTER-PSIQUIATRAS)
    # --------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s8, header_bytes, watermark_bytes,
        "5. Validação Clínica Duplo-Cega (Cloud Run · 0,0% N/A)",
        "Painel A — Concordância Inter-Psiquiatras (P1 vs. P2, n = 37 Pareados)",
        9,
    )

    # Faixa superior de execução clínica
    _add_rect(s8, 0.52, 2.18, 12.29, 0.40, C_BG_EMERALD, border_color=C_EMERALD, border_width=1.0, rounded=True)
    _add_textbox(
        s8, 0.66, 2.21, 12.00, 0.34,
        "Coorte clínica concluída: P1 = 50/50 (med. 643 s; 3,90 ± 0,61)  |  P2 = 37/50 (med. 1.272 s; 4,10 ± 0,60)  |  Mann-Whitney 37 vs. 13: p ≥ 0,070 (sem viés de atrito).",
        font_size=10.1, bold=True, color=C_EMERALD, valign=MSO_ANCHOR.MIDDLE,
    )

    # Tabela Painel A à esquerda
    pa_rows = [
        ["Dimensão Documental", "QWK [IC 95%]", "ICC", "α", "ρ (p)", "MAE", "±1 pt", "Div. >1"],
        ["D1: Cobertura Estrut.", "0,521 [0,222; 0,743]", "0,528", "0,486", "0,509 (0,001)", "0,59", "91,9%", "3/37 (8,1%)"],
        ["D2: Consist. / Nexo", "0,341 [0,023; 0,591]", "0,347", "0,341", "0,333 (0,044)", "0,65", "89,2%", "4/37 (10,8%)"],
        ["D3: Seg. Medicam.", "0,279 [-0,060; 0,571]", "0,284", "0,295", "0,288 (0,084)", "0,49", "89,2%", "4/37 (10,8%)"],
        ["D4: Orient. / Alarmes", "0,054 [-0,104; 0,191]", "0,055", "-0,224", "0,127 (0,454)", "1,32", "54,1%", "17/37 (45,9%)"],
        ["D5: Clareza Linguíst.", "0,357 [0,121; 0,542]", "0,363", "0,309", "0,405 (0,013)", "0,54", "100,0%", "0/37 (0,0%)"],
        ["Global (185 pares)", "0,355 [0,224; 0,453]", "0,357", "0,367", "0,369 (<0,0001)", "0,72", "84,9%", "23/37 (62,2%)"],
    ]
    t_pa = s8.shapes.add_table(len(pa_rows), 8, Inches(0.52), Inches(2.68), Inches(7.10), Inches(3.05)).table
    for r_i, r_data in enumerate(pa_rows):
        for c_i, val in enumerate(r_data):
            t_pa.cell(r_i, c_i).text = val
    _style_table(
        t_pa,
        [1.52, 1.48, 0.52, 0.58, 1.06, 0.50, 0.58, 0.86],
        header_bg=C_NAVY, font_size=8.4,
        highlight_rows={4: C_BG_CRIMSON, 6: C_BG_BLUE},
    )

    _add_card(
        s8, 0.52, 5.82, 7.10, 1.22, "Leitura Clínica da Concordância Inter-Avaliadores",
        [
            ("Melhores acordos:", "D1 (QWK 0,521; ρ = 0,509) e D5 (QWK 0,357; 100% em ±1 pt); D3 apresentou forte efeito teto."),
            ("Gargalo em D4:", "concentrou 17/23 notas com divergência > 1 pt (deslocamento de 1,06 pt: P1 2,86 vs. P2 3,92) sobre seguimento mascarado ('___') — exigindo calibração piloto e 3º adjudicador."),
        ],
        accent_color=C_AMBER, bg_color=C_BG_AMBER, title_size=10.4, body_size=9.3, space_after=2,
    )

    # Gráfico Painel A à direita
    _add_rect(s8, 7.78, 2.68, 5.03, 4.36, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s8, charts["interrater"], 7.78, 2.68, 5.03, 4.36, pad=0.08)

    _add_notes(s8, SLIDE_NOTES[9])

    # --------------------------------------------------------------------------
    # SLIDE 10: VALIDAÇÃO CLÍNICA — PAINEL B (CAMADAS 1–2 vs. LLMs EM ICL)
    # --------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s9, header_bytes, watermark_bytes,
        "5. Validação Clínica — Confronto Automatizado (n = 37 e n = 50)",
        "Painel B — Camadas 1–2 Determinísticas Superam Juízes 7B–8B em ICL",
        10,
    )

    _add_rect(s9, 0.52, 2.18, 12.29, 3.28, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_picture_fit(s9, charts["clinical_systems"], 0.52, 2.18, 12.29, 3.28, pad=0.06)

    _add_card(
        s9, 0.52, 5.56, 3.98, 1.48, "Cautela Obrigatória no QWK Primário",
        [
            ("IC 95% inclui zero em TODOS:", "C1–2 QWK = 0,000 [−0,303; 0,292]; LLMs entre −0,050 e 0,158 (Mistral)."),
            ("Causa estatística:", "efeito teto (média clínica ≈4,0; 64,9% em E3–E4) e sensibilidade a semi-inteiros no arredondamento."),
        ],
        accent_color=C_AMBER, bg_color=C_BG_AMBER, title_size=10.6, body_size=9.3, space_after=2.5,
    )
    _add_card(
        s9, 4.68, 5.56, 3.98, 1.48, "Liderança das Camadas 1–2 (Det.)",
        [
            ("Consenso pareado (n = 37):", "menor erro (MAE 0,44 vs. 0,67–0,82), maior QWK_piso (0,268), 91,9% em ±1 e D4 significativo (ρ = 0,380; p = 0,020)."),
            ("Sensibilidade P1 (n = 50):", "QWK = 0,291 | ρ = 0,381 (p = 0,006) | MAE = 0,46 — líder também vs. P1 e P2 isolados."),
        ],
        accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=10.6, body_size=9.3, space_after=2.5,
    )
    _add_card(
        s9, 8.83, 5.56, 3.98, 1.48, "Convergência com o Estado da Arte",
        [
            ("Alinhamento literário:", "converge com Croxford (2025; ICC 0,332 → 0,560 c/ QLoRA+DPO), Dasula (2026; κ = 0,226) e CliniBench."),
            ("Papel prático dos 7B–8B:", "sem fine-tuning supervisionado, regras determinísticas lideram; LLMs atuam em apoio auditável."),
        ],
        accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=10.6, body_size=9.2, space_after=2.0,
    )

    _add_notes(s9, SLIDE_NOTES[10])

    # --------------------------------------------------------------------------
    # SLIDE 11: DISCUSSÃO — VINHETAS QUALITATIVAS (DUA) & TAXONOMIA EPISTÊMICA
    # --------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s10, header_bytes, watermark_bytes,
        "6. Discussão — Mecanismos Observados e Escopo Epistêmico",
        "Vinhetas Qualitativas Sintéticas (DUA) e Taxonomia em 4 Níveis",
        11,
    )

    _add_card(
        s10, 0.52, 2.20, 6.25, 4.82, "4 Vinhetas Qualitativas Sintéticas (Conformidade DUA PhysioNet)",
        [
            ("Q1 · Negação em Red Flags:", "em \"denies active suicidal ideation at discharge\", o regex das Camadas 1–2 dispara falso positivo (8/157 notas), mas o Qwen desambigua corretamente a negação mediante citação literal."),
            ("Q2 · Contradição Inter-Seções:", "sumário formalmente completo com lítio suspenso no BHC e mantido na alta aciona a triagem determinística e a trava não-compensatória, limitando o escore ao Nível III (−15,98 pts em Mod. D)."),
            ("Q3 · Sumários Extensos (> 3.500 pal.):", "a injeção da Ficha de Fatos elevou expressivamente a ancoragem literal em ambas as famílias (LLaMA: 19,1% → 47,0%; Qwen: 69,3% → 79,0% em n=50 e 83,9% em N=500)."),
            ("Q4 · Mascaramento HIPAA ('___'):", "com MSE implícito na narrativa do HPI e seguimento mascarado por '___', os psiquiatras divergiram > 1 ponto em 45,9% das notas em D4 — expondo o limite da rubrica sem calibração prévia."),
        ],
        accent_color=C_TEAL, bg_color=C_WHITE, title_size=11.8, body_size=10.4, space_after=8.0, line_spacing=1.16,
    )

    _add_card(
        s10, 6.98, 2.20, 5.83, 2.90, "Taxonomia de Discrepâncias em 4 Níveis Epistêmicos",
        [
            ("1. Textual (Camadas 1–2):", "formato e sintaxe — siglas ISMP, trailing zeros, falta de via/frequência ou cabeçalho ausente."),
            ("2. Documental (Camada 3 + Trava):", "contradições lógicas internas no sumário (fármaco suspenso mantido na alta, plano desconectado)."),
            ("3. Clínica (Especialista):", "adequação substantiva da conduta diagnóstica e terapêutica às diretrizes psiquiátricas."),
            ("4. Assimetria Contextual:", "evidência reside em evoluções diárias ausentes do sumário isolado (Hegselmann et al., 2024)."),
        ],
        accent_color=C_BLUE, bg_color=C_WHITE, title_size=11.8, body_size=10.0, space_after=5.0,
    )

    _add_card(
        s10, 6.98, 5.24, 5.83, 1.78, "Por Que MedFactEval Obteve κ = 0,75–0,81 vs. Nosso Cenário?",
        [
            ("Diferença de complexidade:", "MedFactEval (Grolleau, 2026) usou 10 modelos de fronteira em 3 fatos binários pré-extraídos; aqui, modelos abertos 7B–8B pontuaram escalas ordinais (1–5) sobre notas psiquiátricas integrais 32,9% mais longas e mascaradas."),
        ],
        accent_color=C_NAVY, bg_color=C_BG_LIGHT, title_size=11.0, body_size=10.0, space_after=2, line_spacing=1.16,
    )

    _add_notes(s10, SLIDE_NOTES[11])

    # --------------------------------------------------------------------------
    # SLIDE 12: VEREDICTO DAS HIPÓTESES (H1–H3) E LIMITAÇÕES CRÍTICAS
    # --------------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s11, header_bytes, watermark_bytes,
        "6. Síntese Científica e Autocrítica",
        "Veredicto Final das Hipóteses (H1–H3) e Cinco Limitações Críticas",
        12,
    )

    # Tabela-veredicto das hipóteses na metade superior
    h_rows = [
        ["Hipótese", "Veredicto Final", "Evidência Empírica Consolidada"],
        [
            "H1 · Camadas Determinísticas",
            "PARCIALMENTE\nCONFIRMADA",
            "Alta detecção em Mod. A–C (p < 0,0001; d_z = −0,89 a −2,11), isentas de viés de extensão (p = 0,370), líderes em MAE (0,44), QWK_piso (0,268) e P1 n = 50 (QWK 0,291; ρ = 0,381); porém QWK primário contínuo nulo (efeito escala) e perdas em MSE/PPH, negação e bypasses D1–D3.",
        ],
        [
            "H2 · Scaffolding (Ficha + Citação)",
            "PARCIALMENTE\nCONFIRMADA",
            "Elevou ancoragem literal (até +27,9 p.p. no LLaMA) e potencializou Mod. D explícita (−15,98 vs. −7,16); contudo, não gerou QWK clínico significativo em ICL, nem impediu viés negativo de extensão em Mistral, OpenBioLLM e Subcomitê.",
        ],
        [
            "H3 · Dual-Pass Split (2.048 tok)",
            "REFUTADA",
            "Colapsou sob janela 2k e max_new_tokens=450 (4,0% JSON no Qwen; 0,0% no LLaMA e BioMistral) por truncamento na saída e falha sintática nativa (mantida em BF16), sendo superado pelo segmented_payload (96% JSON no Qwen).",
        ],
    ]
    t_h = s11.shapes.add_table(len(h_rows), 3, Inches(0.52), Inches(2.20), Inches(12.29), Inches(2.58)).table
    for r_i, r_data in enumerate(h_rows):
        for c_i, val in enumerate(r_data):
            t_h.cell(r_i, c_i).text = val
    _style_table(
        t_h,
        [2.25, 1.80, 8.24],
        header_bg=C_NAVY, font_size=9.3,
        highlight_rows={1: C_BG_AMBER, 2: C_BG_AMBER, 3: C_BG_CRIMSON},
    )
    # Alinhar coluna de evidência à esquerda e colorir veredictos
    for r_idx, v_col in [(1, C_AMBER), (2, C_AMBER), (3, C_CRIMSON)]:
        for p in t_h.cell(r_idx, 1).text_frame.paragraphs:
            for run in p.runs:
                run.font.color.rgb = v_col
                run.font.bold = True
        for p in t_h.cell(r_idx, 2).text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT
            for run in p.runs:
                run.font.bold = False

    # 5 Limitações críticas na metade inferior (em 2 blocos limpos)
    _add_textbox(
        s11, 0.52, 4.90, 12.29, 0.28,
        "CINCO LIMITAÇÕES CRÍTICAS QUE CONDICIONAM A INTERPRETAÇÃO DOS ACHADOS",
        font_size=10.5, bold=True, color=C_MACK,
    )
    _add_card(
        s11, 0.52, 5.20, 6.02, 1.84, "Dados, Validação Clínica e Construto",
        [
            ("1. Corpus local:", "falha DEFLATE truncou 5,90% (19.579 registros finais); generalização restrita ao inglês/EUA."),
            ("2. Avaliação clínica (n = 37):", "2 psiquiatras coautores sem 3º adjudicador externo; 62,2% com div. > 1 pt (17/37 em D4) e teto ≈ 4,0."),
            ("3. Construto & Parser:", "sumário isolado; rubrica D1–D5 e S_doc ad hoc sem validação psicométrica; Parser v2 exige adaptação ao SUS."),
        ],
        accent_color=C_CRIMSON, bg_color=C_WHITE, title_size=10.5, body_size=9.2, space_after=2.5,
    )
    _add_card(
        s11, 6.79, 5.20, 6.02, 1.84, "Perturbações Sintéticas e Escopo Experimental",
        [
            ("4. Cenários A–D e artefato BHC:", "perturbações são sintéticas; inserção de cabeçalho BHC pelo injetor gerou ganho espúrio nos bypasses D1–D3."),
            ("5. Escopo da inferência:", "5 modelos sob prompt único (T = 0,0), piloto BF16 restrito a n = 20, dual-pass limitado a 450 tokens de saída e ausência de decodificação restrita por gramática (CFG)."),
        ],
        accent_color=C_SLATE, bg_color=C_WHITE, title_size=10.5, body_size=9.2, space_after=3,
    )

    _add_notes(s11, SLIDE_NOTES[12])

    # --------------------------------------------------------------------------
    # SLIDE 13: CONCLUSÕES, POSICIONAMENTO OPERACIONAL E TRABALHOS FUTUROS
    # --------------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    _add_mackenzie_chrome(
        s12, header_bytes, watermark_bytes,
        "7. Conclusão e Próximos Passos",
        "Síntese Conclusiva, Posicionamento Operacional e Agenda de Trabalhos Futuros",
        13,
    )

    # Caixa de destaque da tese conclusiva (esquerda superior)
    _add_rect(s12, 0.52, 2.20, 6.18, 2.52, C_BG_BLUE, border_color=C_BLUE, border_width=1.2, rounded=True)
    _add_rect(s12, 0.52, 2.20, 6.18, 0.08, C_BLUE)
    _add_textbox(s12, 0.68, 2.34, 5.86, 0.30, "CONCLUSÃO CENTRAL DO ESTUDO", font_size=11.5, bold=True, color=C_BLUE)
    _add_bullets(
        s12, 0.68, 2.68, 5.86, 1.98,
        [
            ("Base mais estável:", "na ausência de ajuste fino supervisionado sobre consenso clínico adjudicado, regras determinísticas auditáveis (Camadas 1–2) oferecem maior estabilidade, menor erro (MAE 0,44) e ausência de viés de extensão."),
            ("Papel dos LLMs 7B–8B:", "Qwen-2.5-7B-Instruct destaca-se em JSON (98,8%) e grounding (83,9%), atuando em papel complementar (negações e citações literais), enquanto modelos biomédicos testados falharam em sintaxe ou calibração."),
            ("Rigor na afirmação:", "como o QWK primário contínuo incluiu zero para todos os sistemas, não se estabelece concordância clínica robusta para autonomia."),
        ],
        font_size=9.7, space_after=3.5,
    )

    # Posicionamento operacional & Reprodutibilidade (esquerda inferior)
    _add_card(
        s12, 0.52, 4.86, 6.18, 1.62, "Posicionamento Operacional & Governança Reprodutível",
        [
            ("Uso recomendado hoje:", "recurso de apoio à triagem documental condicionado à revisão humana — NÃO avaliador clínico autônomo."),
            ("Pacote reprodutível (DUA):", "código Python, prompt v3.0, hashes SHA-256 (N=500 / n=50), checkpoints fixados e JSONs agregados 100% livres de texto clínico do MIMIC-IV."),
        ],
        accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=11.0, body_size=9.7, space_after=3.5,
    )

    # Trabalhos futuros prioritários (direita)
    _add_card(
        s12, 6.92, 2.20, 5.89, 4.28, "5 Trabalhos Futuros Prioritários",
        [
            ("1. Consenso Clínico Adjudicado Externo:", "calibrar previamente a rubrica D4 em piloto conjunto e incorporar 3º psiquiatra adjudicador independente para divergências > 1 ponto."),
            ("2. NLI Neural + NegEx na Camada 2:", "substituir a triagem determinística por encoder NLI clínico leve (ex.: DeBERTa) + NegEx/ConText para detectar os bypasses semânticos (D1–D3)."),
            ("3. Decodificação CFG & Correção do Injetor:", "aplicar Grammar-Constrained Decoding (CFG) para 100% de JSON estruturado e remover o artefato de cabeçalho BHC nos testes sintéticos."),
            ("4. Alinhamento Supervisionado (QLoRA + DPO):", "ajustar modelos 7B–8B abertos sobre consensos clínicos adjudicados (convergindo com Croxford et al., 2025)."),
            ("5. Validação Multicêntrica em PT-BR (SUS):", "adaptar o Parser v2, a lista ISMP Brasil e validar o pipeline em sumários psiquiátricos brasileiros."),
        ],
        accent_color=C_MACK, bg_color=C_WHITE, title_size=11.8, body_size=10.2, space_after=7.0, line_spacing=1.15,
    )

    # Faixa final de encerramento / Q&A
    _add_rect(s12, 0.52, 6.60, 12.29, 0.44, C_NAVY, rounded=True)
    _add_textbox(
        s12, 0.72, 6.64, 7.60, 0.36,
        "Obrigado pela atenção!  ·  Disponível para perguntas e discussão",
        font_size=11.5, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        s12, 8.30, 6.64, 4.30, 0.36,
        "github.com/candidomor/Beth-LLM",
        font_size=10.5, bold=True, color=RGBColor(147, 197, 253), align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE,
    )

    _add_notes(s12, SLIDE_NOTES[13])

    prs.save(str(OUTPUT_PPTX_PATH))
    print(f"Apresentação Parte 2 salva com sucesso em: {OUTPUT_PPTX_PATH}")


if __name__ == "__main__":
    header_png, watermark_png = _extract_mackenzie_assets()
    chart_paths = generate_charts()
    print("Gráficos Parte 2 gerados:")
    for k, p in chart_paths.items():
        print(f"  {k}: {p}")
    build_presentation(chart_paths, header_png, watermark_png)
