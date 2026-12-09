"""
scripts/gerar_apresentacao.py
Gera os 7 gráficos de alta resolução (300 DPI) e a apresentação PowerPoint (17 slides, 16:9)
para a defesa do projeto "Auditoria Documental de Sumários de Alta Psiquiátrica
com Modelos de Linguagem de Pesos Abertos".

Conformidade DUA PhysioNet: usa exclusivamente métricas agregadas já computadas e diagramas
conceituais, sem qualquer excerto ou identificador clínico individual do MIMIC-IV.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ==============================================================================
# CAMINHOS E PALETA DE CORES
# ==============================================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
CHARTS_DIR = ROOT_DIR / "apresentacao" / "graficos"
PPTX_PATH = ROOT_DIR / "apresentacao" / "apresentacao_qualidade_sumarios_psiquiatria.pptx"

# Paleta hexadecimal para Matplotlib
HEX_NAVY = "#0F172A"
HEX_BLUE = "#1E3A8A"
HEX_TEAL = "#0284C7"
HEX_EMERALD = "#059669"
HEX_AMBER = "#D97706"
HEX_CRIMSON = "#DC2626"
HEX_SLATE = "#475569"
HEX_LIGHT = "#F8FAFC"
HEX_BORDER = "#CBD5E1"
HEX_PURPLE = "#6D28D9"

# Paleta RGB para python-pptx
C_NAVY = RGBColor(15, 23, 42)
C_BLUE = RGBColor(30, 58, 138)
C_TEAL = RGBColor(2, 132, 199)
C_EMERALD = RGBColor(5, 150, 105)
C_AMBER = RGBColor(217, 119, 6)
C_CRIMSON = RGBColor(220, 38, 38)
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
C_LIGHT_BLUE = RGBColor(147, 197, 253)

FONT_FAMILY = "Calibri"


def _setup_mpl_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Calibri"],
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
# ETAPA 1: GERAÇÃO DOS 6 GRÁFICOS (300 DPI)
# ==============================================================================

def generate_charts() -> dict:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_mpl_style()
    paths = {}

    # --------------------------------------------------------------------------
    # Gráfico 1: Extensão do Corpus Psiquiátrico vs. Janelas de Contexto
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.3, 4.5), gridspec_kw={"height_ratios": [1.0, 1.1]}
    )
    fig.subplots_adjust(hspace=0.58)

    # Painel superior: Mediana de palavras
    labels_top = ["Corpus Geral\nMIMIC-IV (n=6.000)", "Psiquiatria\n(N_pool = 7.131)"]
    vals_top = [1495.0, 1987.0]
    colors_top = [HEX_SLATE, HEX_BLUE]
    bars1 = ax1.barh(labels_top, vals_top, color=colors_top, height=0.52, edgecolor="none")
    ax1.set_xlim(0, 2650)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_title("Mediana de Extensão Textual (palavras)", fontsize=10.5, fontweight="bold", pad=8, loc="left")
    ax1.tick_params(axis="y", labelsize=9)
    ax1.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(bars1, vals_top):
        extra = "  (+32,9% | IQR 1.566–2.508)" if v > 1600 else "  (≈ 3.076 tok BPE)"
        ax1.text(v + 35, bar.get_y() + bar.get_height() / 2, f"{int(v):,}".replace(",", ".") + extra,
                 va="center", ha="left", fontsize=8.5, fontweight="bold" if v > 1600 else "normal",
                 color=HEX_BLUE if v > 1600 else HEX_SLATE)

    # Painel inferior: % acima de 2.048 vs 8.192 tokens na coorte N=500
    labels_bot = ["Excede janela 2.048 tok\n(ex.: BioMistral-7B)", "Excede janela 8.192 tok\n(texto bruto sem recorte)"]
    # Intervalo reportado pelos tokenizadores reais: 95.2%–98.0% (>2k) e 0.4%–2.2% (2/500 a 11/500 >8k)
    vals_bot = [96.6, 1.3]  # ponto médio ilustrativo com anotação da faixa exata
    bars2 = ax2.barh(labels_bot, vals_bot, color=[HEX_CRIMSON, HEX_EMERALD], height=0.50)
    ax2.set_xlim(0, 122)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_title("Notas Psiquiátricas Acima do Limite de Contexto (N = 500)", fontsize=10.5, fontweight="bold", pad=8, loc="left")
    ax2.set_xlabel("Proporção das notas (%)", fontsize=8.8)
    ax2.tick_params(axis="y", labelsize=8.8)
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.text(98.5, bars2[0].get_y() + bars2[0].get_height() / 2, "95,2%–98,0%",
             va="center", ha="left", fontsize=9, fontweight="bold", color=HEX_CRIMSON)
    ax2.text(4.0, bars2[1].get_y() + bars2[1].get_height() / 2, "0,4%–2,2% (2–11/500; 0/500 após Camada 3)",
             va="center", ha="left", fontsize=8.3, fontweight="bold", color=HEX_EMERALD)

    p1 = CHARTS_DIR / "chart1_corpus_length.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["chart1"] = p1

    # --------------------------------------------------------------------------
    # Gráfico 2: Cobertura e Métricas Reais das Camadas 1–2 (N = 500)
    # --------------------------------------------------------------------------
    items_c2 = [
        ("Sinais de Alarme Lexicais (Camada 2)*", 31.4, HEX_AMBER),
        ("Mental Status Exam (cabeçalho próprio)", 60.2, HEX_AMBER),
        ("Past Psychiatric History (cabeçalho próprio)", 61.4, HEX_AMBER),
        ("Orientações Funcionais (Camada 2)", 81.0, HEX_TEAL),
        ("Posologia Macro (N = 500)", 85.0, HEX_TEAL),
        ("Brief Hospital Course (BHC)", 85.4, HEX_BLUE),
        ("Posologia Completa Micro (2.854/3.294)", 86.6, HEX_TEAL),
        ("Medications on Admission", 89.4, HEX_BLUE),
        ("Cobertura Obrigatória M (8 seções)", 95.74, HEX_NAVY),
        ("Discharge Medications", 96.2, HEX_BLUE),
        ("Discharge Condition", 99.2, HEX_BLUE),
    ]
    labels_c2 = [x[0] for x in items_c2]
    vals_c2 = [x[1] for x in items_c2]
    cols_c2 = [x[2] for x in items_c2]

    fig, ax = plt.subplots(figsize=(6.5, 4.7))
    bars = ax.barh(labels_c2, vals_c2, color=cols_c2, height=0.62)
    ax.set_xlim(0, 114)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax.set_axisbelow(True)
    ax.set_title("Caracterização Empírica Real — Camadas 1 e 2 (N = 500)", fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Taxa / Escore Observado (%)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8.6)
    ax.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(bars, vals_c2):
        txt = f"{v:.2f}%".replace(".", ",") if v == 95.74 else f"{v:.1f}%".replace(".", ",")
        ax.text(v + 1.3, bar.get_y() + bar.get_height() / 2, txt,
                va="center", ha="left", fontsize=8.4, fontweight="bold")

    leg_patches = [
        mpatches.Patch(color=HEX_NAVY, label="Índice estrutural global"),
        mpatches.Patch(color=HEX_BLUE, label="Seções clínicas críticas"),
        mpatches.Patch(color=HEX_TEAL, label="Posologia / Funcional"),
        mpatches.Patch(color=HEX_AMBER, label="Cabeçalhos psiq. / Alarme lexical*"),
    ]
    ax.legend(handles=leg_patches, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=7.8, frameon=True, framealpha=0.95)
    fig.text(0.01, -0.16, "*Detecção lexical bruta em instruções de alta sem filtro NegEx (8/157 tinham negação explícita).",
             fontsize=7.6, color=HEX_SLATE)

    p2 = CHARTS_DIR / "chart2_layer12_coverage.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["chart2"] = p2

    # --------------------------------------------------------------------------
    # Gráfico 3: Benchmark N=500 dos 5 Modelos (JSON + Grounding | Níveis I–IV)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.3, 4.1), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    models_5 = ["Qwen-2.5\n7B", "Mistral-7B\nv0.3", "LLaMA-3.1\n8B", "OpenBioLLM\n8B", "BioMistral\n7B (2k)"]
    json_rates = [98.8, 98.2, 91.8, 98.4, 0.0]
    ground_rates = [83.9, 44.4, 46.8, 11.7, 0.0]
    x = np.arange(len(models_5))
    w = 0.36

    b1 = ax1.bar(x - w/2, json_rates, width=w, color=HEX_BLUE, label="Aderência JSON Válido (%)")
    b2 = ax1.bar(x + w/2, ground_rates, width=w, color=HEX_EMERALD, label="Ancoragem Literal / Grounding (%)")
    ax1.axhline(95.0, color=HEX_CRIMSON, linestyle="--", linewidth=1.2, label="Corte elegibilidade comitê (95%)")
    ax1.set_ylim(0, 120)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_5, fontsize=8.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_ylabel("Percentual (%)", fontsize=9)
    ax1.set_title("Aderência JSON e Ancoragem Literal (N = 500)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    for bar, v in zip(b1, json_rates):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 1.8, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=HEX_BLUE)
    for idx, (bar, v) in enumerate(zip(b2, ground_rates)):
        lbl = "N/A" if idx == 4 else f"{v:.1f}%".replace(".", ",")
        ax1.text(bar.get_x() + bar.get_width()/2, v + 1.8, lbl,
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                 color=HEX_SLATE if idx == 4 else HEX_EMERALD)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6, frameon=False)

    # Direita: Distribuição Níveis I–IV nos 4 modelos válidos
    models_4 = [
        "OpenBioLLM-8B\n(" + r"$S_{\mathrm{doc}}$" + " IPW: 95,36)",
        "LLaMA-3.1-8B*\n(" + r"$S_{\mathrm{doc}}$" + " IPW: 88,54)",
        "Mistral-7B-v0.3\n(" + r"$S_{\mathrm{doc}}$" + " IPW: 88,36)",
        "Qwen-2.5-7B\n(" + r"$S_{\mathrm{doc}}$" + " IPW: 87,94)",
    ]
    # Ordem de baixo para cima corresponde a OpenBioLLM -> Qwen
    t1 = np.array([58.1, 68.2, 65.8, 56.9])
    t2 = np.array([0.2, 14.4, 14.3, 24.9])
    t3 = np.array([41.7, 16.8, 19.8, 17.8])
    t4 = np.array([0.0, 0.7, 0.2, 0.4])
    y4 = np.arange(len(models_4))

    ax2.barh(y4, t1, color=HEX_EMERALD, height=0.52, label="Nível I (≥85)")
    ax2.barh(y4, t2, left=t1, color=HEX_TEAL, height=0.52, label="Nível II (70–84,9)")
    ax2.barh(y4, t3, left=t1+t2, color=HEX_AMBER, height=0.52, label="Nível III (50–69,9 / Trava)")
    ax2.barh(y4, t4, left=t1+t2+t3, color=HEX_CRIMSON, height=0.52, label="Nível IV (<50)")
    ax2.set_yticks(y4)
    ax2.set_yticklabels(models_4, fontsize=8.4)
    ax2.set_xlim(0, 103)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("Distribuição entre casos válidos (%)", fontsize=9)
    ax2.set_title(r"Distribuição de Níveis ($S_{\mathrm{doc}}$) e Trava de Segurança", fontsize=10.5, fontweight="bold", loc="left", pad=8)

    for i in range(4):
        if t1[i] > 10:
            ax2.text(t1[i]/2, y4[i], f"{t1[i]:.1f}%".replace(".", ","), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if t2[i] > 8:
            ax2.text(t1[i] + t2[i]/2, y4[i], f"{t2[i]:.1f}%".replace(".", ","), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if t3[i] > 8:
            txt3 = f"{t3[i]:.1f}%".replace(".", ",")
            if i == 0:
                txt3 = "41,7% (trava)"
            ax2.text(t1[i] + t2[i] + t3[i]/2, y4[i], txt3, ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")

    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=7.6, frameon=False)
    fig.text(0.53, -0.10, "*LLaMA-3.1-8B excluído do comitê (8,2% erro JSON > 5%). BioMistral-7B: 0% válido.",
             fontsize=7.6, color=HEX_SLATE)

    p3 = CHARTS_DIR / "chart3_benchmark_5models.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["chart3"] = p3

    # --------------------------------------------------------------------------
    # Gráfico 4: Ablação Arquitetural e Ablação de Entrada (n = 50)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.3, 4.05), gridspec_kw={"width_ratios": [1.02, 1.08]})
    fig.subplots_adjust(wspace=0.28)

    cfgs = ["(ii) Zero-Shot\nPDQI-9", "(iii) Checklist\nsem Ficha", "(iv) Híbrido\nCompleto"]
    x_a = np.arange(len(cfgs))
    w_a = 0.34
    q_gr = [69.3, 86.1, 79.0]
    l_gr = [19.1, 42.0, 47.0]
    q_sc = [67.37, 98.79, 87.01]
    l_sc = [73.46, 80.16, 83.47]

    bq = ax1.bar(x_a - w_a/2, q_gr, width=w_a, color=HEX_BLUE, label="Qwen-2.5-7B (Grounding %)")
    bl = ax1.bar(x_a + w_a/2, l_gr, width=w_a, color=HEX_TEAL, label="LLaMA-3.1-8B (Grounding %)")
    ax1.plot(x_a - w_a/2, q_sc, marker="o", color=HEX_AMBER, linewidth=2.0, label=r"Qwen $S_{\mathrm{doc}}$ médio (pts)")
    ax1.plot(x_a + w_a/2, l_sc, marker="s", color=HEX_CRIMSON, linewidth=1.8, linestyle="--", label=r"LLaMA $S_{\mathrm{doc}}$ médio (pts)")
    ax1.axhline(75.06, color=HEX_SLATE, linestyle=":", linewidth=1.2, label="(i) Camadas 1–2 isoladas (75,06)")

    ax1.set_ylim(0, 115)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(cfgs, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_ylabel(r"Percentual (%) / Escore $S_{\mathrm{doc}}$", fontsize=8.8)
    ax1.set_title("Ablação Arquitetural em 4 Configurações (n = 50)", fontsize=10.3, fontweight="bold", loc="left", pad=8)

    for bar, v in zip(bq, q_gr):
        ax1.text(bar.get_x() + bar.get_width()/2, v/2, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    for bar, v in zip(bl, l_gr):
        ax1.text(bar.get_x() + bar.get_width()/2, v/2 if v > 15 else v + 2, f"{v:.1f}%".replace(".", ","),
                 ha="center", va="center" if v > 15 else "bottom", color="white" if v > 15 else HEX_TEAL,
                 fontsize=8, fontweight="bold")
    # Anotar efeito teto no ponto (iii) de Qwen
    ax1.annotate("Efeito teto\n(98,8 pts)", xy=(1 - w_a/2, 98.79), xytext=(0.45, 105),
                 arrowprops=dict(arrowstyle="->", color=HEX_AMBER, lw=1.0),
                 fontsize=7.6, fontweight="bold", color=HEX_AMBER)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.3, frameon=False)

    # Direita: Ablação de Entrada (Aderência JSON %)
    reps = ["segmented_payload\n(1.500 tok | cob. 54,3%)", "dual_pass_split\n(2×1k / 450 saíd.)", "full_8k\n(8.192 tok | cob. 77,9%)"]
    x_r = np.arange(len(reps))
    w_r = 0.25
    q_in = [96.0, 4.0, 98.0]
    l_in = [88.0, 0.0, 90.0]
    b_in = [40.0, 0.0, 18.0]

    r1 = ax2.bar(x_r - w_r, q_in, width=w_r, color=HEX_BLUE, label="Qwen-2.5-7B")
    r2 = ax2.bar(x_r, l_in, width=w_r, color=HEX_TEAL, label="LLaMA-3.1-8B")
    r3 = ax2.bar(x_r + w_r, b_in, width=w_r, color=HEX_AMBER, label="BioMistral-7B (2k)")
    ax2.set_ylim(0, 114)
    ax2.set_xticks(x_r)
    ax2.set_xticklabels(reps, fontsize=8.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_ylabel("Aderência JSON Válido (%)", fontsize=8.8)
    ax2.set_title("Ablação Cruzada de Entrada em 3 Vias (n = 50)", fontsize=10.3, fontweight="bold", loc="left", pad=8)

    for bars, col in [(r1, HEX_BLUE), (r2, HEX_TEAL), (r3, HEX_AMBER)]:
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, v + 1.8, f"{v:.0f}%",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax2.annotate("Refutação de H3:\n96–100% estouro de 450 tok\n(Qwen/LLaMA) + erro JSON\nnativo (BioMistral)",
                 xy=(1.0, 6.0), xytext=(0.62, 54.0),
                 arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=HEX_CRIMSON, lw=0.9),
                 fontsize=7.6, color=HEX_CRIMSON, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.7, frameon=False)

    p4 = CHARTS_DIR / "chart4_ablation_arch_input.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["chart4"] = p4

    # --------------------------------------------------------------------------
    # Gráfico 5: Degradação Sintética Pareada (n=100, Qwen-2.5-7B)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.3, 4.05), gridspec_kw={"width_ratios": [1.02, 1.08]})
    fig.subplots_adjust(wspace=0.28)

    rates = ["5%", "15%", "30%"]
    xr = np.arange(len(rates))
    ax1.plot(xr, [18.87, 23.09, 34.68], marker="o", lw=2.3, color=HEX_BLUE, label="Mod. B: Omissão seções (sanidade)")
    ax1.plot(xr, [3.73, 11.02, 18.62], marker="s", lw=2.3, color=HEX_TEAL, label="Mod. A: Posologia (sanidade)")
    ax1.plot(xr, [1.83, 4.74, 16.95], marker="^", lw=2.3, color=HEX_AMBER, label="Mod. C: Siglas ISMP (sanidade)")
    ax1.plot(xr, [14.96, 14.96, 15.98], marker="D", lw=2.3, color=HEX_CRIMSON, linestyle="--", label="Mod. D: Contradição explícita")

    ax1.set_xticks(xr)
    ax1.set_xticklabels(rates, fontsize=9)
    ax1.set_ylim(0, 44)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_xlabel("Taxa de severidade sintética", fontsize=8.8)
    ax1.set_ylabel(r"Queda média de escore $S_{\mathrm{doc}}$ (pts)", fontsize=8.8)
    ax1.set_title("Curvas Dose-Resposta (Híbrido, Qwen, n = 100)", fontsize=10.3, fontweight="bold", loc="left", pad=8)

    # Rótulos limpos sem colisão
    ax1.text(2.0, 36.2, "-34,7", fontsize=8.0, fontweight="bold", ha="center", color=HEX_BLUE)
    ax1.text(2.0, 20.1, "-18,6", fontsize=8.0, fontweight="bold", ha="center", color=HEX_TEAL)
    ax1.text(1.88, 17.5, "-17,0", fontsize=7.8, fontweight="bold", ha="right", color=HEX_AMBER)
    ax1.text(2.0, 12.6, "-16,0", fontsize=8.0, fontweight="bold", ha="center", color=HEX_CRIMSON)
    ax1.text(0.03, 16.5, "-15,0", fontsize=8.0, fontweight="bold", ha="center", color=HEX_CRIMSON)
    ax1.text(0.02, 40.3, "Baseline ROUGE-L em Mod. A/C/D: 0,985–0,999 (cego a falhas)",
             fontsize=7.7, fontweight="bold", color=HEX_SLATE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor=HEX_LIGHT, edgecolor=HEX_BORDER))
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.4, frameon=False)

    # Direita: Mod. D explícita vs 3 Bypasses Regex (taxa 30%)
    mods_d = ["Mod. D Explícita\n(c/ sinal NLI)", "Bypass #1\nParáfrase susp.", "Bypass #2\nContrad. dose", "Bypass #3\nSiglas não-ISMP"]
    xd = np.arange(len(mods_d))
    wd = 0.25
    hyb_d = [15.98, -2.02, -1.60, -2.29]
    llm_d = [12.63, -1.81, -1.25, -2.37]
    c12_d = [7.16, -2.82, -3.19, -1.61]

    bh = ax2.bar(xd - wd, hyb_d, width=wd, color=HEX_NAVY, label="Pipeline Híbrido")
    bl2 = ax2.bar(xd, llm_d, width=wd, color=HEX_TEAL, label=r"LLM Isolado ($S_{\mathrm{doc}}$ juiz)")
    bc = ax2.bar(xd + wd, c12_d, width=wd, color=HEX_AMBER, label="Camadas 1–2 isoladas")
    ax2.axhline(0, color=HEX_SLATE, linewidth=1.1)
    ax2.set_ylim(-6.5, 20.5)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(mods_d, fontsize=8.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_ylabel("Queda de escore Δ (pts; < 0 = leve alta)", fontsize=8.6)
    ax2.set_title("Mod. D Explícita vs. 3 Bypasses Regex (Severidade 30%)", fontsize=10.3, fontweight="bold", loc="left", pad=8)

    for bars in [bh, bl2, bc]:
        for bar in bars:
            v = bar.get_height()
            offset = 0.5 if v >= 0 else -0.6
            va = "bottom" if v >= 0 else "top"
            ax2.text(bar.get_x() + bar.get_width()/2, v + offset, f"{v:+.1f}".replace(".", ","),
                     ha="center", va=va, fontsize=7.3, fontweight="bold")
    ax2.annotate("Achado negativo + artefato:\nsem regex, 7B NF4 não penalizou\ne injetor adicionou cabeçalho BHC",
                 xy=(2.0, -3.5), xytext=(1.12, 8.8),
                 arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor=HEX_CRIMSON, lw=0.8),
                 fontsize=7.5, color=HEX_CRIMSON, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.5, frameon=False)

    p5 = CHARTS_DIR / "chart5_degradation_dose_response.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["chart5"] = p5

    # --------------------------------------------------------------------------
    # Gráfico 6: Viés de Extensão MedJUDGE — Eixo (a) TOST (n=100) + Eixo (b) Parcial (n=37)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.3, 4.05), gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.34)

    # Painel esquerdo: TOST Padding Neutro
    ax1.axvspan(-3.0, 3.0, color="#DCFCE7", alpha=0.65, label="Zona TOST (±3,0 pts)")
    ax1.axvline(-3.0, color=HEX_EMERALD, linestyle="--", linewidth=1.1)
    ax1.axvline(3.0, color=HEX_EMERALD, linestyle="--", linewidth=1.1)
    ax1.axvline(0.0, color=HEX_SLATE, linestyle=":", linewidth=1.1)

    y_pos = [1, 0]
    means = [0.096, 0.249]
    ses = [11.792 / 10.0, 15.668 / 10.0]
    ci95 = [1.96 * se for se in ses]
    labels_tost = [
        "Pipeline Híbrido\n(Qwen-2.5-7B)\nTOST p = 0,008 ✓",
        "LLM Isolado\n(" + r"$S_{\mathrm{doc}}$" + " juiz)\nTOST p = 0,041 ✓",
    ]
    colors_tost = [HEX_BLUE, HEX_TEAL]

    for yv, mv, err, col in zip(y_pos, means, ci95, colors_tost):
        ax1.errorbar(mv, yv, xerr=err, fmt="o", color=col, ecolor=col, elinewidth=2.5, capsize=6, markersize=8.0, zorder=5)
        ax1.text(mv, yv + 0.19, f"Δ = +{mv:.3f} | IC [{mv-err:+.2f}; {mv+err:+.2f}]".replace(".", ","),
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_tost, fontsize=8.4, fontweight="bold")
    ax1.set_ylim(-0.55, 1.65)
    ax1.set_xlim(-4.4, 4.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Deriva média pareada após +311 pal. neutras (pts)", fontsize=8.5)
    ax1.set_title("Eixo (a): Padding Neutro — TOST (n = 100)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Painel direito: Correlação Parcial controlada pelo consenso (n = 37)
    lb_names = [
        "Mistral-7B-v0.3",
        "Subcomitê\n(Qwen+Mistral)",
        "OpenBioLLM-8B",
        "LLaMA-3.1-8B",
        "Qwen-2.5-7B",
        "Camadas 1–2\n(Determinísticas)",
    ]
    lb_rhos = [-0.502, -0.406, -0.348, -0.289, -0.282, 0.154]
    lb_ps = ["p=0,002*", "p=0,014*", "p=0,038*", "p=0,108", "p=0,100", "p=0,370"]
    lb_cols = [HEX_CRIMSON, HEX_CRIMSON, HEX_CRIMSON, HEX_SLATE, HEX_BLUE, HEX_EMERALD]
    yl = np.arange(len(lb_names))

    bars_lb = ax2.barh(yl, lb_rhos, color=lb_cols, height=0.58)
    ax2.axvline(0.0, color=HEX_NAVY, linewidth=1.0)
    ax2.set_xlim(-0.90, 0.44)
    ax2.set_yticks(yl)
    ax2.set_yticklabels(lb_names, fontsize=8.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_xlabel(r"Spearman parcial $\rho$ (extensão × $S_{\mathrm{doc}}$ | consenso n=37)", fontsize=8.4)
    ax2.set_title("Eixo (b): Correlação Parcial Controlada (n = 37)", fontsize=10.2, fontweight="bold", loc="left", pad=8)

    for bar, v, ptxt, col in zip(bars_lb, lb_rhos, lb_ps, lb_cols):
        if v < 0:
            ax2.text(v - 0.015, bar.get_y() + bar.get_height()/2, f"{v:.3f} ({ptxt})".replace(".", ","),
                     ha="right", va="center", fontsize=7.6, fontweight="bold", color=col)
        else:
            ax2.text(v + 0.015, bar.get_y() + bar.get_height()/2, f"+{v:.3f} ({ptxt})".replace(".", ","),
                     ha="left", va="center", fontsize=7.6, fontweight="bold", color=col)

    leg_lb = [
        mpatches.Patch(color=HEX_EMERALD, label="Sem viés (Camadas 1–2)"),
        mpatches.Patch(color=HEX_BLUE, label="Não sig. em n=37/50 (Qwen/LLaMA)"),
        mpatches.Patch(color=HEX_CRIMSON, label="Penalização sig. (p < 0,05)"),
    ]
    ax2.legend(handles=leg_lb, loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3, fontsize=7.2, frameon=False)

    p6 = CHARTS_DIR / "chart6_neutral_length_tost.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["chart6"] = p6

    # --------------------------------------------------------------------------
    # Gráfico 7: Validação Clínica Duplo-Cega (n = 37 Pareados + n = 50 P1)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.3, 4.05), gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.subplots_adjust(wspace=0.34)

    # Painel esquerdo: Concordância Inter-Psiquiatras (P1 vs P2, n=37)
    dims = ["D4: Orientações\ne Alarmes", "D3: Segurança\nMedicamentosa", "D2: Consistência\ne Nexo Causal",
            "D5: Clareza\nLinguística", "Escore Global\n(185 pares)", "D1: Cobertura\nEstrutural"]
    qwk_h = [0.054, 0.279, 0.341, 0.357, 0.355, 0.521]
    rho_h = [0.127, 0.288, 0.333, 0.405, 0.369, 0.509]
    yh = np.arange(len(dims))
    wh = 0.35

    bh1 = ax1.barh(yh + wh/2, qwk_h, height=wh, color=HEX_BLUE, label="QWK (P1 vs. P2)")
    bh2 = ax1.barh(yh - wh/2, rho_h, height=wh, color=HEX_TEAL, label="Spearman ρ")
    ax1.axvline(0.0, color=HEX_SLATE, linewidth=0.9)
    ax1.set_xlim(0.0, 0.68)
    ax1.set_yticks(yh)
    ax1.set_yticklabels(dims, fontsize=8.1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Coeficiente de concordância / correlação", fontsize=8.5)
    ax1.set_title("Concordância Inter-Psiquiatras (P1 vs. P2, n = 37)", fontsize=10.1, fontweight="bold", loc="left", pad=8)

    for bar, v in zip(bh1, qwk_h):
        ax1.text(v + 0.012, bar.get_y() + bar.get_height()/2, f"{v:.3f}".replace(".", ","),
                 ha="left", va="center", fontsize=7.6, fontweight="bold", color=HEX_BLUE)
    for bar, v in zip(bh2, rho_h):
        ax1.text(v + 0.012, bar.get_y() + bar.get_height()/2, f"{v:.3f}".replace(".", ","),
                 ha="left", va="center", fontsize=7.4, color=HEX_TEAL)
    ax1.annotate("D4: 17/37 div. >1 pt\n(desloc. 1,06 pt P1 vs P2)",
                 xy=(0.14, 0.0), xytext=(0.28, 0.15),
                 arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor=HEX_CRIMSON, lw=0.8),
                 fontsize=7.3, color=HEX_CRIMSON, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.6, frameon=False)

    # Painel direito: Sistemas vs. Consenso Médico (n=37) — MAE (menor é melhor) e QWK_piso / rho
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
    sys_rho = [-0.043, 0.022, 0.093, -0.051, 0.074, 0.069, 0.299]
    sys_flq = [0.021, 0.058, 0.037, 0.130, 0.184, 0.196, 0.268]
    ys = np.arange(len(sys_names))
    sys_cols = [HEX_CRIMSON, HEX_SLATE, HEX_SLATE, HEX_BLUE, HEX_BLUE, HEX_TEAL, HEX_EMERALD]

    bars_m = ax2.barh(ys, sys_mae, height=0.58, color=sys_cols)
    ax2.set_xlim(0.0, 1.38)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(sys_names, fontsize=8.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=HEX_BORDER)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Erro Absoluto Médio — MAE (escala 1–5; menor é melhor)", fontsize=8.4)
    ax2.set_title("Sistemas vs. Consenso Clínico (n = 37; MAE, QWK_piso e ρ)", fontsize=10.1, fontweight="bold", loc="left", pad=8)

    for i, (bar, m_v, f_v, r_v, col) in enumerate(zip(bars_m, sys_mae, sys_flq, sys_rho, sys_cols)):
        extra = f"MAE {m_v:.2f} | piso {f_v:.3f} | ρ {r_v:+.3f}".replace(".", ",")
        if i == 6:
            extra += " ★"
        ax2.text(m_v + 0.02, bar.get_y() + bar.get_height()/2, extra,
                 ha="left", va="center", fontsize=7.4, fontweight="bold" if i == 6 else "normal", color=col)

    fig.text(0.51, -0.09, "Nota: QWK primário contínuo teve IC 95% incluindo zero em todos os sistemas (0,000 a 0,158). Em n=50 (P1), Camadas 1–2: QWK=0,291 | ρ=0,381 (p=0,006) | MAE=0,46.",
             fontsize=7.3, color=HEX_SLATE)

    p7 = CHARTS_DIR / "chart7_clinical_validation_n37.png"
    fig.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths["chart7"] = p7

    return paths


# ==============================================================================
# HELPERS DE CONSTRUÇÃO DOS SLIDES
# ==============================================================================

def _set_slide_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, left, top, width, height, fill_color: RGBColor,
              border_color: RGBColor = None, border_width: float = 1.0,
              rounded: bool = False):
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


def _add_textbox(slide, left, top, width, height, text="", font_size=12,
                 bold=False, italic=False, color=C_DARK_TEXT,
                 align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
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


def _add_bullets(slide, left, top, width, height, items, font_size=11.5,
                 color=C_DARK_TEXT, space_after=5, line_spacing=1.12):
    """items: lista de (titulo_negrito, corpo) ou strings simples."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if isinstance(item, tuple):
            head, body = item
            r1 = p.add_run()
            r1.text = f"▪ {head} "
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
            r.text = f"▪ {item}"
            r.font.name = FONT_FAMILY
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def _add_card(slide, left, top, width, height, title, items,
              accent_color=C_BLUE, bg_color=C_WHITE, title_size=13,
              body_size=11, space_after=4):
    _add_rect(slide, left, top, width, height, bg_color, border_color=C_BORDER, border_width=0.9, rounded=True)
    # Faixa lateral ou superior de destaque
    _add_rect(slide, left, top, width, 0.08, accent_color)
    _add_textbox(slide, left + 0.14, top + 0.12, width - 0.28, 0.34,
                 title, font_size=title_size, bold=True, color=accent_color)
    _add_bullets(slide, left + 0.14, top + 0.46, width - 0.28, height - 0.54,
                 items, font_size=body_size, space_after=space_after)


def _add_header_footer(slide, section_tag: str, title: str, slide_num: int, total_slides: int = 17):
    _set_slide_bg(slide, C_BG_LIGHT)
    # Barra superior
    _add_rect(slide, 0, 0, 13.333, 0.92, C_NAVY)
    _add_rect(slide, 0, 0.92, 13.333, 0.05, C_TEAL)
    _add_textbox(slide, 0.48, 0.08, 12.3, 0.26, section_tag.upper(),
                 font_size=9.5, bold=True, color=C_LIGHT_BLUE)
    _add_textbox(slide, 0.48, 0.31, 12.3, 0.52, title,
                 font_size=20.5, bold=True, color=C_WHITE)
    # Rodapé
    _add_rect(slide, 0.48, 7.12, 12.37, 0.015, C_BORDER)
    _add_textbox(slide, 0.48, 7.16, 10.5, 0.28,
                 "Qualidade Documental em Sumários de Alta Psiquiátrica (MIMIC-IV) | Modelos Open-Weights NF4",
                 font_size=9, color=C_MUTED)
    _add_textbox(slide, 11.5, 7.16, 1.35, 0.28, f"{slide_num} / {total_slides}",
                 font_size=9.5, bold=True, color=C_BLUE, align=PP_ALIGN.RIGHT)


def _add_notes(slide, notes_text: str):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = notes_text.strip()


def _style_table(table, col_widths, header_bg=C_NAVY, font_size=10):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            fill = cell.fill
            fill.solid()
            if r_idx == 0:
                fill.fore_color.rgb = header_bg
            elif r_idx % 2 == 1:
                fill.fore_color.rgb = C_WHITE
            else:
                fill.fore_color.rgb = C_BG_LIGHT
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.name = FONT_FAMILY
                    run.font.size = Pt(font_size if r_idx > 0 else font_size + 0.5)
                    run.font.bold = (r_idx == 0 or c_idx == 0)
                    run.font.color.rgb = C_WHITE if r_idx == 0 else C_DARK_TEXT


# ==============================================================================
# ETAPA 2: CONSTRUÇÃO DOS 16 SLIDES (WIDESCREEN 16:9)
# ==============================================================================

def build_presentation(charts: dict):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --------------------------------------------------------------------------
    # SLIDE 1: CAPA
    # --------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, C_NAVY)
    _add_rect(s1, 0, 0, 0.28, 7.5, C_TEAL)
    _add_rect(s1, 9.6, 0, 3.733, 7.5, C_BLUE)
    _add_rect(s1, 9.6, 0, 0.05, 7.5, C_TEAL)

    _add_textbox(s1, 0.75, 0.85, 8.5, 0.4,
                 "SEMINÁRIO DE PROJETO • MESTRADO EM COMPUTAÇÃO APLICADA",
                 font_size=11.5, bold=True, color=C_LIGHT_BLUE)
    _add_textbox(s1, 0.75, 1.45, 8.5, 2.2,
                 "Auditoria Documental de Sumários de Alta Psiquiátrica com Modelos de Linguagem de Pesos Abertos",
                 font_size=27, bold=True, color=C_WHITE, line_spacing=1.12)
    _add_textbox(s1, 0.75, 3.85, 8.5, 1.0,
                 "Pipeline Híbrido Neuro-Simbólico, Benchmark em GPU (NF4 & BF16) e Avaliação Clínica Duplo-Cega",
                 font_size=14.5, color=RGBColor(203, 213, 225), line_spacing=1.2)

    # Badges
    badges = [
        (0.75, "100% Open-Weights (NF4 & BF16)"),
        (3.65, "MIMIC-IV-Note Psiquiatria (N=500)"),
        (6.75, "Conformidade DUA PhysioNet"),
    ]
    for bx, btxt in badges:
        _add_rect(s1, bx, 5.15, 2.75, 0.42, C_BLUE, border_color=C_TEAL, border_width=1.0, rounded=True)
        _add_textbox(s1, bx + 0.05, 5.18, 2.65, 0.36, btxt, font_size=10, bold=True,
                     color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_textbox(s1, 0.75, 6.05, 8.5, 0.85,
                 "Autores: Cândido Francisco Moreira & Ziyad Abdel Hadi\nDisciplina: Modelos Generativos e de Linguagem | Submissão Alvo: Artigo SBC",
                 font_size=12, color=RGBColor(226, 232, 240), line_spacing=1.35)

    # Painel lateral resumo na capa
    _add_textbox(s1, 9.95, 1.0, 3.1, 0.4, "PANORAMA DA ENTREGA", font_size=12, bold=True, color=C_LIGHT_BLUE)
    cover_stats = [
        ("7.131", "Sumários de Psiquiatria elegíveis no MIMIC-IV-Note v2.2"),
        ("5 LLMs", "Avaliados em GPU L4 (NF4 N=500 + piloto BF16 n=20)"),
        ("5 Frentes", "Reteste, Ablações (n=50), Degradação & Viés (n=100), Pesos"),
        ("n = 37/50", "Avaliação clínica duplo-cega (37 pareados; 50 Psiquiatra 1)"),
    ]
    for idx, (big, desc) in enumerate(cover_stats):
        yy = 1.65 + idx * 1.32
        _add_rect(s1, 9.95, yy, 3.05, 1.12, C_NAVY, border_color=C_TEAL, border_width=0.9, rounded=True)
        _add_textbox(s1, 10.1, yy + 0.08, 2.75, 0.42, big, font_size=20, bold=True, color=C_LIGHT_BLUE)
        _add_textbox(s1, 10.1, yy + 0.50, 2.75, 0.55, desc, font_size=9.8, color=C_WHITE, line_spacing=1.15)

    _add_notes(s1, """[TEMPO: 0:45 | ACUMULADO: 0:45]
Bom dia a todos. Hoje apresentamos nosso projeto de auditoria documental automatizada em sumários de alta hospitalar de Psiquiatria utilizando exclusivamente modelos de linguagem de pesos abertos.
Nesta apresentação de 20 minutos, detalharemos o pipeline híbrido em cinco estágios, os resultados empíricos em GPU (incluindo quantização NF4 4-bit e piloto BF16 em precisão plena) sobre uma coorte congelada do MIMIC-IV, e os resultados consolidados da avaliação clínica duplo-cega por dois psiquiatras (37 casos pareados e sensibilidade em 50 casos do Psiquiatra 1).""")

    # --------------------------------------------------------------------------
    # SLIDE 2: MOTIVAÇÃO CLÍNICA, PROBLEMA E LACUNA
    # --------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _add_header_footer(s2, "1. Introdução e Motivação", "Por Que Auditar Sumários de Alta Psiquiátrica com Modelos Abertos?", 2)

    _add_card(s2, 0.48, 1.18, 6.05, 2.95,
              "Relevância Clínica e Delimitação Epistêmica",
              [
                  ("Transição crítica pós-alta:", "período de maior vulnerabilidade para recaída, abandono terapêutico, risco de suicídio e toxicidade (lítio, clozapina, lamotrigina)."),
                  ("Plano 1 — Qualidade Documental (ALVO):", "completude estrutural, clareza posológica e coerência lógica interna do texto."),
                  ("Plano 2 — Segurança na Transição (ALVO):", "reconciliação medicamentosa inequívoca e presença de sinais de alarme."),
                  ("Plano 3 — Qualidade do Cuidado (FORA DO ESCOPO):", "o sumário isolado não permite auditar condutas assistenciais (assimetria frente ao prontuário completo)."),
              ], accent_color=C_BLUE, body_size=10.8)

    _add_card(s2, 0.48, 4.30, 6.05, 2.62,
              "Pressão Assistencial e Restrições de Privacidade",
              [
                  ("Forster et al. (2003):", "19% dos pacientes tiveram eventos adversos pós-alta (66% medicamentosos; ~30% dos eventos evitáveis)."),
                  ("Sobrecarga e falhas no MIMIC-IV:", "44% dos hospitalistas relatam falta de tempo (Williams 2025); Lu et al. (2025) detectaram 69,7% de candidatos a inconsistências internas (43,2% em medicações)."),
                  ("Barreira regulatória (HIPAA/LGPD/DUA):", "o Data Use Agreement do PhysioNet proíbe enviar dados do MIMIC-IV a APIs comerciais fechadas — exigindo modelos open-weights locais."),
              ], accent_color=C_TEAL, body_size=10.5)

    _add_card(s2, 6.75, 1.18, 6.10, 5.74,
              "Lacuna Científica em LLM-as-a-Judge para Psiquiatria",
              [
                  ("Revisão LLM-as-a-Judge em saúde (Li et al., 2026, MedJUDGE):", "em 49 estudos, 73,5% (36/49) omitiram testes de viés e 26,5% (13/49) careceram de validação humana."),
                  ("Revisão em saúde mental (Jin et al., 2025, JMIR):", "aponta escassez de corpora clínicos anotados, restrições de privacidade e riscos de acurácia em LLMs isolados na psiquiatria."),
                  ("Alucinação em notas psiquiátricas (Kim et al., 2025, JMIR):", "observaram 13,4% a 30,2% de alucinações em modelos 7B sem salvaguardas determinísticas."),
                  ("Exclusão da psiquiatria e zero-shot fraco (Croxford et al., 2025):", "excluíram notas psiquiátricas no PDSQI-9 por privacidade e reportaram ICC = 0,332 para Llama-3.1-8B zero-shot (0,560 após QLoRA+DPO)."),
                  ("Auditoria no MIMIC-IV (Dasula et al., 2026; Grolleau et al., 2026):", "CareTransition-Audit obteve κ = 0,226 com Qwen-2.5-7B (1 avaliador, clínica geral); MedFactEval atingiu κ = 0,75–0,81 só com 10 modelos de fronteira em 3 fatos binários pré-extraídos."),
                  ("Nossa lacuna-alvo:", "inexiste validação sistemática em psiquiatria combinando: (1) parser/regras determinísticas, (2) Ficha de Fatos (scaffolding), (3) citações literais auditáveis, (4) trava não-compensatória e (5) painel duplo-cego psiquiátrico."),
              ], accent_color=C_CRIMSON, bg_color=C_WHITE, body_size=9.9, space_after=5)

    _add_notes(s2, """[TEMPO: 1:15 | ACUMULADO: 2:00]
Na literatura clínica, a transição pós-alta concentra eventos adversos graves — Forster observou 19% de eventos pós-alta, sendo dois terços medicamentosos. No MIMIC-IV, Lu et al. encontraram candidatos a inconsistências internas em quase 70% das admissões.
Aqui fazemos uma distinção metodológica fundamental para evitar afirmações exageradas: nosso pipeline avalia qualidade documental e disponibilidade de informações de segurança na transição, e NÃO julga a qualidade clínica da internação em si, pois o sumário isolado não contém as evoluções diárias.
Por que modelos abertos e arquitetura híbrida? O DUA do PhysioNet proíbe enviar notas do MIMIC-IV a APIs comerciais. Além disso, a literatura evidencia uma lacuna clara em LLM-as-a-Judge para psiquiatria: a revisão MedJUDGE (Li et al., 2026) mostrou que 73,5% dos estudos em saúde omitem testes de viés e 26,5% carecem de validação humana; Jin et al. (2025) apontam escassez de corpora anotados e riscos em saúde mental; Kim et al. (2025) mediram até 30,2% de alucinações em modelos 7B em notas psiquiátricas; Croxford et al. (2025) excluíram psiquiatria por privacidade e tiveram ICC de 0,332 em zero-shot; e no MIMIC-IV, Dasula et al. (2026) obtiveram kappa de 0,226 com Qwen-2.5-7B, enquanto Grolleau et al. (2026, MedFactEval) só alcançaram kappa 0,75–0,81 usando 10 modelos de fronteira em fatos binários pré-extraídos.""")

    # --------------------------------------------------------------------------
    # SLIDE 3: PERGUNTAS DE PESQUISA E STATUS DO PROJETO
    # --------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _add_header_footer(s3, "2. Escopo Científico e Status", "Perguntas de Pesquisa (RQs), Hipóteses e Maturidade Atual", 3)

    rqs = [
        ("RQ1 & H1 — Camadas Determinísticas", C_BLUE,
         [
             ("Pergunta (RQ1):", "em que medida âncoras estruturais e regras determinísticas capturam completude, posologia e alertas em Psiquiatria, e onde falham?"),
             ("Hipótese (H1):", "alta especificidade para estrutura, 5 campos posológicos e siglas ISMP (Mod. A–C, p < 0,05), mas perda de cobertura em MSE/PPH embutidos na narrativa e em negações/temporalidade de red flags."),
         ]),
        ("RQ2 & H2 — Ganho do Scaffolding", C_EMERALD,
         [
             ("Pergunta (RQ2):", "injetar uma Ficha de Fatos Determinística e exigir citações literais eleva a ancoragem factual e a concordância médica em juízes 7B–8B?"),
             ("Hipótese (H2):", "aumenta Literal Grounding Rate, calibra escores contra efeito teto e eleva QWK/ICC frente ao zero-shot, sem induzir viés espúrio de extensão (TOST ±3 pts e correlação parcial)."),
         ]),
        ("RQ3 & H3 — Dual-Pass Split (2k)", C_AMBER,
         [
             ("Pergunta (RQ3):", "em modelos de janela curta (2.048 tokens), fatiar a avaliação em 2 passos atinge desempenho não inferior ao modo full_8k?"),
             ("Hipótese (H3):", "ajustado pelo tokenizador real para evitar truncamento, o Dual-Pass preservaria o escore S_doc e a detecção da Mod. D frente ao full_8k, superando a compressão em passo único (testada e refutada empiricamente!)."),
         ]),
    ]
    for idx, (t_card, col_c, its) in enumerate(rqs):
        _add_card(s3, 0.48 + idx * 4.22, 1.18, 4.02, 4.10, t_card, its, accent_color=col_c, body_size=11.0, space_after=7)

    # Faixa inferior de status
    _add_rect(s3, 0.48, 5.48, 12.37, 1.48, C_WHITE, border_color=C_BORDER, border_width=1.0, rounded=True)
    _add_rect(s3, 0.48, 5.48, 0.12, 1.48, C_EMERALD)
    _add_textbox(s3, 0.72, 5.56, 11.9, 0.32, "ESCALA EXECUTADA E TRANSPARÊNCIA (ESTADO FINAL CONSOLIDADO — 07/12/2026)",
                 font_size=11.5, bold=True, color=C_NAVY)
    _add_bullets(s3, 0.72, 5.90, 6.2, 1.0,
                 [
                     ("Concluído em CPU local:", "Etapa 0 (coorte N=500 / n=50 SHA-256), Camadas 1–2 recalibradas e SAP integral."),
                     ("Concluído em GPU Colab (NVIDIA L4):", "Piloto NF4 & BF16 (n=20), Reteste (n=20×2), Benchmark 5 LLMs (N=500), Ablações (n=50), Degradação & Viés (n=100)."),
                 ], font_size=10.1, space_after=3)
    _add_bullets(s3, 7.05, 5.90, 5.65, 1.0,
                 [
                     ("Avaliação Clínica Concluída (Cloud Run):", "2 psiquiatras sob duplo cegamento — n = 37 pareados (185 pares; 0% N/A) + sensibilidade n = 50 (P1) e Mann-Whitney (37 vs. 13)."),
                     ("Análises Complementares:", "MedJUDGE Eixo (b) (correlação parcial) e sensibilidade a 13 vetores de pesos de S_doc."),
                 ], font_size=10.1, space_after=3)

    _add_notes(s3, """[TEMPO: 1:15 | ACUMULADO: 3:15]
Estruturamos a pesquisa em três perguntas e hipóteses testáveis.
RQ1 investiga até onde vão as regras determinísticas e onde a narrativa psiquiátrica foge do template estruturado.
RQ2 testa se o scaffolding — injetar uma Ficha de Fatos Determinística e exigir citações literais — melhora a confiabilidade de modelos 7B-8B sem criar viés de tamanho.
RQ3 testa se o Dual-Pass Split permite rodar modelos de janela curta de 2.048 tokens com desempenho não inferior ao full_8k — e já adianto que tivemos uma refutação empírica clara.
Todas as frentes foram concluídas e consolidadas: CPU local, bateria completa em GPU (incluindo piloto NF4 vs. BF16 em n=20) e avaliação clínica duplo-cega por dois psiquiatras (37 casos pareados + sensibilidade nos 50 casos do Psiquiatra 1).""")

    # --------------------------------------------------------------------------
    # SLIDE 4: ARQUITETURA DO PIPELINE HÍBRIDO (DIAGRAMA VETORIAL)
    # --------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _add_header_footer(s4, "3. Metodologia — Arquitetura", "Pipeline Híbrido Neuro-Simbólico em Cinco Estágios", 4)

    # Zonas de execução (Fronteiras DUA)
    _add_rect(s4, 0.48, 1.15, 7.45, 5.75, C_BG_TEAL, border_color=C_TEAL, border_width=1.4, rounded=True)
    _add_textbox(s4, 0.65, 1.22, 7.1, 0.30,
                 "AMBIENTE LOCAL CPU — 100% CONFORMIDADE DUA PHYSIONET (SEM APIs EXTERNAS)",
                 font_size=10, bold=True, color=C_TEAL)

    _add_rect(s4, 8.15, 1.15, 4.70, 3.65, C_BG_BLUE, border_color=C_BLUE, border_width=1.4, rounded=True)
    _add_textbox(s4, 8.30, 1.22, 4.4, 0.30,
                 "GPU CONTROLADA (COLAB L4) — OPEN-WEIGHTS NF4",
                 font_size=10, bold=True, color=C_BLUE)

    _add_rect(s4, 8.15, 4.95, 4.70, 1.95, C_BG_AMBER, border_color=C_AMBER, border_width=1.4, rounded=True)
    _add_textbox(s4, 8.30, 5.02, 4.4, 0.30,
                 "CONSOLIDAÇÃO & VALIDAÇÃO CLÍNICA",
                 font_size=10, bold=True, color=C_AMBER)

    # Blocos dentro de CPU Local
    _add_card(s4, 0.68, 1.62, 3.40, 2.35, "ETAPA 0: Coorte & Perturbação",
              [
                  "Filtro Service: PSYCHIATRY (N_pool=7.131).",
                  "Estratificação E1–E4 (seed=42) + pesos IPW.",
                  "Coorte congelada N=500 (SHA-256) e n=50.",
                  "Motor de degradação pareada A–D e padding neutro (+300 pal.).",
              ], accent_color=C_NAVY, title_size=11.5, body_size=9.8, space_after=3)

    _add_card(s4, 4.33, 1.62, 3.40, 2.35, "CAMADA 1: Parser v2 (Âncoras)",
              [
                  "20 âncoras de topo + 13 terminadores (evita corte por '# Legal:').",
                  "Recupera '___rief Hospital Course:'.",
                  "4 estados: DOC, ABSENT, ANON, N/A.",
                  "Consolida prescrições multi-linha (Sig/Disp).",
              ], accent_color=C_BLUE, title_size=11.5, body_size=9.8, space_after=3)

    _add_card(s4, 0.68, 4.22, 7.05, 2.50, "CAMADA 2: Métricas Determinísticas + Ponte Simbólica (Ficha de Fatos)",
              [
                  ("Auditoria estrutural & posológica:", "Completude M (8 seções), 5 campos posológicos (3.294 itens) e conflito com alergias (-40)."),
                  ("Segurança lexical:", "Siglas proibidas ISMP / Joint Commission (U, QD, MSO4, trailing zero, naked decimal) + red flags (11 regexes) + orientações funcionais."),
                  ("Triagem NLI por regras (sem checkpoint neural):", "BHC/Alergias × Medicações de Alta (14 classes + padrões de suspensão) -> sinal auxiliar."),
                  ("Saída simbólica:", "Constrói a Ficha de Fatos Determinística (240–307 tok em 8k; 113 tok em 2k) injetada na Camada 3."),
              ], accent_color=C_TEAL, title_size=11.5, body_size=9.8, space_after=3)

    # Setas visuais simples
    _add_textbox(s4, 4.08, 2.55, 0.25, 0.4, "➔", font_size=16, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
    _add_textbox(s4, 5.85, 3.96, 0.4, 0.3, "⬇", font_size=15, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
    _add_textbox(s4, 7.76, 2.75, 0.4, 0.4, "➔", font_size=18, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

    # Bloco GPU
    _add_card(s4, 8.33, 1.62, 4.34, 3.00, "CAMADA 3: Juiz LLM-as-a-Judge (5 Modelos)",
              [
                  ("3 Gerais 8k:", "Qwen-2.5-7B, Mistral-7B-v0.3, LLaMA-3.1-8B."),
                  ("2 Biomédicos:", "BioMistral-7B (2k Dual-Pass) e OpenBioLLM-8B (8k)."),
                  ("Execução rigorosa:", "NF4 4-bit, T=0,0, JSON estrito (9 itens checklist + 6 notas Likert + achados), sem fallback para mock."),
                  ("Ancoragem literal:", "SequenceMatcher ≥ 0,85 + verificação determinística de polaridade/negação."),
              ], accent_color=C_BLUE, title_size=11.5, body_size=9.8, space_after=3)

    _add_textbox(s4, 10.30, 4.68, 0.4, 0.3, "⬇", font_size=15, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

    # Bloco Camada 4 + Validação
    _add_card(s4, 8.33, 5.36, 4.34, 1.42, "CAMADA 4 (S_doc) & Painel Médico (n=50)",
              [
                  ("Escore S_doc (0–100) + Trava:", "Fusão 50/50 (D1, D3) + Δ_inc ancorado -> rebaixa ≤ Nível III se risco crítico."),
                  ("Validação cega:", "2 médicos (Cloud Run) + SAP (QWK, ICC, Bootstrap BCa)."),
              ], accent_color=C_CRIMSON, title_size=11.0, body_size=9.5, space_after=2)

    _add_notes(s4, """[TEMPO: 1:30 | ACUMULADO: 4:45]
Este slide resume a espinha dorsal do nosso sistema. Notem a separação arquitetural por fronteira de governança de dados:
À esquerda, tudo o que processa os textos brutos e extrai sinais estruturais — Etapa 0, Camada 1 e Camada 2 — roda 100% localmente em CPU, sem enviar nada para fora.
A Camada 1 faz a segmentação robusta por âncoras. A Camada 2 calcula métricas determinísticas de completude, posologia, siglas ISMP e faz uma triagem NLI por regras de contradições entre evolução e alta, condensando tudo em uma Ficha de Fatos Determinística.
Essa Ficha atua como uma ponte simbólica para a Camada 3, que roda nossos 5 modelos de pesos abertos em 4 bits (NF4) numa GPU controlada, com temperatura zero e um auditor pós-hoc que exige citação literal do texto com verificação de polaridade.
Por fim, a Camada 4 consolida tudo no escore composto experimental de qualidade documental (S_doc) com trava não-compensatória de segurança, e confrontamos os achados com o painel duplo-cego de dois médicos.""")

    # --------------------------------------------------------------------------
    # SLIDE 5: ETAPA 0 - COORTE E EXTENSÃO DO CORPUS
    # --------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _add_header_footer(s5, "3.1 Etapa 0 — Seleção e Governança", "Funil STROBE da Coorte Psiquiátrica e Justificativa de Janela", 5)

    # Funil à esquerda
    _add_rect(s5, 0.48, 1.18, 5.75, 5.75, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_textbox(s5, 0.65, 1.28, 5.4, 0.34, "FUNIL DE SELEÇÃO E CONGELAMENTO (MIMIC-IV-Note v2.2)",
                 font_size=11.5, bold=True, color=C_NAVY)

    funnel_steps = [
        ("331.794 registros oficiais", "Espelho local sofreu truncamento DEFLATE aos 94,12% -> 312.215 DS válidos lidos (5,90% truncados; 21 linhas corrompidas).", C_SLATE),
        ("7.131 sumários PSYCHIATRY", "5.279 pacientes únicos (2,284% do corpus; 8º maior serviço); 0 descartes por ≥150 palavras (mín. 227).", C_TEAL),
        ("Estratificação E1–E4 + IPW", "Quartis por S_pre (seed=42): E1 25,61% | E2 24,48% | E3 25,47% | E4 24,44% -> ponderação IPW.", C_BLUE),
        ("N = 500 congelada (SHA-256)", "125 por estrato (486 pacientes únicos); preservada intacta após recalibração v2 (ab9054c5...).", C_NAVY),
        ("n = 50 referência clínica", "50 pacientes únicos (12, 12, 13, 13) exportados com cegamento de estrato e sem saídas de IA.", C_EMERALD),
    ]
    for idx, (st_title, st_desc, st_col) in enumerate(funnel_steps):
        yy = 1.72 + idx * 0.96
        _add_rect(s5, 0.70, yy, 5.30, 0.80, C_BG_LIGHT, border_color=st_col, border_width=1.1, rounded=True)
        _add_rect(s5, 0.70, yy, 0.10, 0.80, st_col)
        _add_textbox(s5, 0.88, yy + 0.04, 5.0, 0.26, st_title, font_size=11, bold=True, color=st_col)
        _add_textbox(s5, 0.88, yy + 0.30, 5.0, 0.46, st_desc, font_size=9.5, color=C_DARK_TEXT, line_spacing=1.1)

    _add_rect(s5, 0.65, 6.48, 5.40, 0.36, C_BG_AMBER, border_color=C_AMBER, border_width=0.8, rounded=True)
    _add_textbox(s5, 0.73, 6.51, 5.25, 0.30,
                 "DUA PhysioNet: zero texto no Git; cálculo local; avaliadores exigem CITI/DUA.",
                 font_size=9.3, bold=True, color=C_AMBER, valign=MSO_ANCHOR.MIDDLE)

    # Gráfico 1 à direita
    _add_rect(s5, 6.42, 1.18, 6.43, 5.75, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    s5.shapes.add_picture(str(charts["chart1"]), Inches(6.52), Inches(1.42), width=Inches(6.22))
    _add_textbox(s5, 6.58, 6.18, 6.10, 0.68,
                 "Implicação arquitetural: notas psiquiátricas são 32,9% mais longas que a clínica geral. Quase 100% excedem 2.048 tokens — inviabilizando janela curta sem fatiamento ou compressão.",
                 font_size=10, color=C_DARK_TEXT, line_spacing=1.15)

    _add_notes(s5, """[TEMPO: 1:15 | ACUMULADO: 6:00]
Na Etapa 0 auditamos integralmente o espelho local do MIMIC-IV-Note. Um detalhe de integridade científica que declaramos explicitamente: o arquivo compactado local apresentou erro DEFLATE aos 94,12%, permitindo extrair 312.215 sumários válidos (com 5,90% truncados no final). Desse universo, filtramos 7.131 sumários de Psiquiatria de 5.279 pacientes únicos.
Como se vê no gráfico à direita, sumários psiquiátricos têm mediana de 1.987 palavras — 32,9% maiores que o corpus geral (1.495 palavras). Nos tokenizadores reais dos modelos, 95,2% a 98,0% dessas notas ultrapassam 2.048 tokens! Isso comprova empiricamente por que modelos de janela 2k como BioMistral precisam de engenharia de contexto especial, e por que 8k é o patamar operacional mínimo.
Estratificamos em 4 quartis, congelamos N=500 notas por SHA-256 para evitar qualquer contaminação, e usamos ponderação IPW para projetar estimativas de volta aos 7.131 sumários.""")

    # --------------------------------------------------------------------------
    # SLIDE 6: CAMADAS 1 E 2 — PARSER E CARACTERIZAÇÃO REAL
    # --------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _add_header_footer(s6, "3.2 Camadas 1 e 2 — Módulo Determinístico", "Parser por Âncoras, Regras Clínicas e Caracterização Real (N = 500)", 6)

    _add_card(s6, 0.48, 1.18, 5.75, 2.75, "Camada 1 — Parser Estrutural v2 (100% Psiquiatria)",
              [
                  ("20 âncoras + 13 terminadores:", "evita truncamento prematuro do Brief Hospital Course (BHC) por subtítulos internos como '# Legal:' ou '# Safety:'."),
                  ("Artefato de desidentificação:", "recupera cabeçalhos mutilados como '___rief Hospital Course:'."),
                  ("4 estados explícitos:", "DOCUMENTED, ABSENT, ANONYMIZED_PLACEHOLDER ('___', ex.: 492/500 em Followup excluídos do denominador) e NOT_APPLICABLE."),
                  ("Prescrições multi-linha:", "consolida blocos '1. Drug / Sig: / Disp:' e isenta medicações domiciliares/condicionais."),
              ], accent_color=C_BLUE, body_size=10.2, space_after=3)

    _add_card(s6, 0.48, 4.08, 5.75, 2.85, "Camada 2 — Auditoria Determinística & Limites Observados",
              [
                  ("Fórmulas exatas:", "Comp_i sobre 8 seções M (BHC=25%; HPI/DDx=15%; CC/PMH/DischMed/Inst=10%; Cond=5%). Posologia penaliza conflito com alergias (-40; 3 ocorrências)."),
                  ("Segurança lexical & NLI por regras:", "Lista ISMP 'Do Not Use' (-15/-10) + triagem NLI por regras (14 classes alergênicas + 2 padrões de suspensão) -> sinal auxiliar, nunca prova clínica."),
                  ("Achado crítico sobre limitações de regex:", "Red flags lexicais atingiram 31,4% (157/500), porém sem NegEx/ConText: 8/157 tinham negação (ex.: 'denies SI'), 5 eram históricos e 51%–74% careciam de condicionalidade — justificando a Camada 3."),
              ], accent_color=C_AMBER, body_size=10.1, space_after=3)

    _add_rect(s6, 6.42, 1.18, 6.43, 5.75, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    s6.shapes.add_picture(str(charts["chart2"]), Inches(6.55), Inches(1.28), width=Inches(6.16))
    _add_textbox(s6, 6.58, 6.26, 6.12, 0.62,
                 "Destaque: BHC ausente como cabeçalho formal em 14,6% responde por 3,65 dos 4,26 p.p. perdidos em M; MSE (60,2%) e PPH (61,4%) frequentemente vêm embutidos na narrativa do HPI/BHC.",
                 font_size=9.7, color=C_DARK_TEXT, line_spacing=1.14)

    _add_notes(s6, """[TEMPO: 1:30 | ACUMULADO: 7:30]
A Camada 1 resolve um problema clássico de NLP em prontuários: expressões regulares ingênuas cortavam o Brief Hospital Course no meio quando apareciam subtítulos psiquiátricos como '# Legal' ou '# Safety', ou falhavam quando o desidentificador HIPAA apagava letras iniciais como '___rief Hospital Course'. Nosso parser v2 recuperou isso e consolidou prescrições multi-linha.
Na caracterização real das 500 notas, a cobertura das 8 seções obrigatórias chegou a 95,74%, e 86,6% das 3.294 prescrições aplicáveis tinham os 5 campos posológicos completos.
Mas notem o diagnóstico honesto das limitações determinísticas: cabeçalhos formais de Mental Status Exam e Past Psychiatric History só aparecem explicitamente em ~60% das notas (muitas vezes estão embutidos em texto livre no HPI ou BHC). E nos red flags detectados por regex em 31,4% das notas, descobrimos que 8 de 157 continham negações explícitas por falta de filtro NegEx/ConText. É exatamente por isso que não paramos nas regras e acoplamos o Juiz LLM.""")

    # --------------------------------------------------------------------------
    # SLIDE 7: CAMADA 3 — MATRIZ DOS 5 MODELOS E ENGENHARIA DE CONTEXTO
    # --------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _add_header_footer(s7, "3.3 Camada 3 — Juízes LLM-as-a-Judge", "Matriz dos 5 Modelos Open-Weights, Orçamento Real e Governança JSON", 7)

    rows_m = [
        ["Modelo (3 Famílias Base)", "Tipo / Janela (Op.)", "Modo Entrada", "Saída Máx.", "VRAM Pico (L4)", "Latência Méd. / p95", "Estouro Ctx."],
        ["Qwen-2.5-7B-Instruct", "Geral | 128k (8.192)", "full_8k", "900 tok", "6,50 GB (6.660 MB)", "45,6s / 65,4s", "0 / 500"],
        ["Mistral-7B-Instruct-v0.3", "Geral | 32k (8.192)", "full_8k", "900 tok", "5,59 GB (5.723 MB)", "39,3s / 59,0s", "0 / 500"],
        ["Meta-LLaMA-3.1-8B-Instruct", "Geral | 128k (8.192)", "full_8k", "900 tok", "6,93 GB (7.100 MB)", "49,0s / 56,0s", "0 / 500"],
        ["Llama3-OpenBioLLM-8B", "Biomédico | 8.192", "full_8k", "900 tok", "6,93 GB (7.098 MB)", "44,6s / 55,4s", "0 / 500"],
        ["BioMistral-7B", "Biomédico | 2.048", "dual_pass_split", "450 tok/passo", "4,34 GB (4.448 MB)", "6,7s / 10,9s*", "0 / 500"],
    ]
    tbl_shape = s7.shapes.add_table(len(rows_m), 7, Inches(0.48), Inches(1.18), Inches(12.37), Inches(2.85))
    tbl = tbl_shape.table
    for r_i, row_data in enumerate(rows_m):
        for c_i, val in enumerate(row_data):
            tbl.cell(r_i, c_i).text = val
    _style_table(tbl, [2.65, 1.85, 1.55, 1.25, 1.85, 1.95, 1.27], header_bg=C_NAVY, font_size=10.2)
    _add_textbox(s7, 0.48, 4.06, 12.37, 0.26,
                 "*BioMistral-7B apresentou latência artificialmente baixa (6,7s) devido à falha imediata de formato JSON (0/500 válidos). Ambiente: Colab NVIDIA L4, NF4 duplo, float16, T=0,0.",
                 font_size=9.2, italic=True, color=C_SLATE)

    _add_card(s7, 0.48, 4.44, 4.00, 2.48, "1. Engenharia de Contexto (BPE Real)",
              [
                  ("Compressão seletiva:", "remove seções administrativas e preserva 42% do orçamento para BHC/HPI em ordem cronológica."),
                  ("Calibração por tokenizador:", "Mistral ajustado a 5.600 tok (2,15 tok/pal.), zerando estouros em entrada (0/500)."),
                  ("Dual-Pass (2k):", "Passo 1 (D1/D2/D5) + Passo 2 (Medicações/D3/D4) + Ficha compacta (113 tok)."),
              ], accent_color=C_TEAL, title_size=11.5, body_size=10.0)

    _add_card(s7, 4.66, 4.44, 4.00, 2.48, "2. Governança JSON (Zero Mock)",
              [
                  ("Política em 3 níveis:", "native_valid -> repaired -> unrecoverable (INFERENCE_ERROR)."),
                  ("Sem fallback silencioso:", "allow_mock_fallback=False garante que falhas reais apareçam nas métricas."),
                  ("Elegibilidade ao comitê:", "exige aderência ≥ 95% (taxa de erro ≤ 5%) para evitar viés por perda de dados."),
              ], accent_color=C_BLUE, title_size=11.5, body_size=10.0)

    _add_card(s7, 8.84, 4.44, 4.01, 2.48, "3. Auditoria de Ancoragem Literal",
              [
                  ("Verificação pós-hoc:", "cada achado reportado exige citação literal do sumário."),
                  ("Critério duplo:", "SequenceMatcher ≥ 0,85 (sensibilidade testada em 0,80 e 0,90) + checagem determinística de polaridade/negação."),
                  ("Objetivo:", "filtrar alucinações antes de penalizar Δ_inc ou acionar a trava na Camada 4."),
              ], accent_color=C_EMERALD, title_size=11.5, body_size=10.0)

    _add_notes(s7, """[TEMPO: 1:15 | ACUMULADO: 8:45]
Na Camada 3 avaliamos 5 modelos open-weights distribuídos em três famílias arquiteturais — Qwen, Mistral e LLaMA — quantizados em NF4 4 bits com consumo entre 4,3 e 7,1 GB de VRAM, cabendo com folga numa GPU T4 ou L4.
Um cuidado crítico pré-GPU foi medir os prompts com o tokenizer.json e o chat_template reais de cada modelo nas 500 notas, garantindo zero estouros de janela na entrada.
Adotamos três salvaguardas de engenharia: primeiro, política estrita de parsing JSON sem mascaramento por mock; segundo, critério de corte de 5% de erro para elegibilidade ao comitê; terceiro, toda crítica gerada pelo LLM precisa citar um trecho literal do texto com similaridade >= 0,85 e coerência de polaridade para ter efeito na pontuação.""")

    # --------------------------------------------------------------------------
    # SLIDE 8: CAMADA 4 — ESCORE EXPERIMENTAL S_doc E TRAVA NÃO-COMPENSATÓRIA
    # --------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _add_header_footer(s8, "3.4 Camada 4 — Escore Experimental S_doc", "Fusão Determinístico-Generativa e Trava Não-Compensatória de Segurança", 8)

    rows_d = [
        ["Dim.", "Domínio Clínico-Documental", "Determinístico (M_k)", "Likert Juiz (J_k)", "Peso (w_k)"],
        ["D1", "Completude Estrutural", "Comp_i (8 seções M)", "completeness", "0,20"],
        ["D2", "Consistência e Nexo Causal", "Δ_inc (NLI + ancorados)", "(int_cons + clin_coher)/2", "0,25"],
        ["D3", "Segurança Farmacológica e ISMP", "max(0, Pos_i − Δ_ismp)", "medication_and_safety", "0,25"],
        ["D4", "Transição, Funcionalidade e Alarmes", "a_rf·I_rf , a_func·I_func", "functional_&_followup", "0,15"],
        ["D5", "Organização Textual e Clareza", "— (FKGL exploratório)", "organization_and_clarity", "0,15"],
    ]
    t8_s = s8.shapes.add_table(len(rows_d), 5, Inches(0.48), Inches(1.18), Inches(7.75), Inches(2.90))
    t8 = t8_s.table
    for r_i, r_data in enumerate(rows_d):
        for c_i, val in enumerate(r_data):
            t8.cell(r_i, c_i).text = val
    _style_table(t8, [0.65, 2.35, 2.00, 1.95, 0.80], header_bg=C_NAVY, font_size=10.0)

    _add_card(s8, 0.48, 4.25, 7.75, 2.68, "Equações Calibradas & Proteção Contra Vazamento",
              [
                  ("Fusão equilibrada (D1, D3):", "S_k = 0,5·(M_k/100) + 0,5·J̃_k, evitando que a nota bonita do LLM mascare prescrição incompleta ou sigla ISMP."),
                  ("Normalização de D4:", "divide por 0,70 + 0,15·(a_rf + a_func), eliminando teto artificial quando red flags não são clinicamente aplicáveis."),
                  ("Anti-dupla contagem & Anti-leakage:", "Δ_inc deduplica alertas NLI contra achados ancorados; pesos fixos a priori (50% em D2+D3) sem ajuste em n=50; ablação paralela S_doc (juiz) isola contribuição pura do LLM."),
              ], accent_color=C_BLUE, title_size=11.5, body_size=10.1, space_after=4)

    # Caixa da Trava à direita
    _add_rect(s8, 8.45, 1.18, 4.40, 5.75, C_BG_CRIMSON, border_color=C_CRIMSON, border_width=1.4, rounded=True)
    _add_rect(s8, 8.45, 1.18, 4.40, 0.44, C_CRIMSON)
    _add_textbox(s8, 8.60, 1.24, 4.10, 0.34, "TRAVA NÃO-COMPENSATÓRIA DE SEGURANÇA",
                 font_size=12, bold=True, color=C_WHITE)

    _add_bullets(s8, 8.62, 1.75, 4.08, 3.0,
                 [
                     ("Por que não-compensatória?", "Em um índice ponderado puro, BHC e ortografia perfeitos poderiam gerar nota 88 (Nível I) mesmo mantendo um fármaco suspenso por toxicidade."),
                     ("Gatilho Determinístico (det_crit):", "NLI_CONTRADIÇÃO OU alergia medicamentosa OU M_3 < 40."),
                     ("Gatilho Individual / Comitê:", "S_3 < 0,40 OU det_crit OU ≥1 crítico ancorado (no comitê exige quórum ≥2 modelos para barrar alucinação isolada)."),
                     ("Ação Compulsória:", "Marca CRITICAL_SAFETY_FLAG e rebaixa classificação final para no máximo Nível III (< 70)."),
                 ], font_size=10.3, space_after=5)

    # Mini tabela de Níveis
    tiers_rows = [
        ["Nível", "Faixa S_doc", "Interpretação Operacional"],
        ["I", "≥ 85,0 (sem trava)", "Qualidade documental elevada"],
        ["II", "70,0–84,9 (sem trava)", "Satisfatório c/ pendências menores"],
        ["III", "50,0–69,9 ou TRAVA", "Requer revisão / risco na transição"],
        ["IV", "< 50,0", "Deficiência documental severa"],
    ]
    t_tier_s = s8.shapes.add_table(len(tiers_rows), 3, Inches(8.62), Inches(4.85), Inches(4.06), Inches(1.90))
    t_tier = t_tier_s.table
    for r_i, r_data in enumerate(tiers_rows):
        for c_i, val in enumerate(r_data):
            t_tier.cell(r_i, c_i).text = val
    _style_table(t_tier, [0.58, 1.48, 2.00], header_bg=C_CRIMSON, font_size=9.2)

    _add_notes(s8, """[TEMPO: 1:15 | ACUMULADO: 10:00]
Na Camada 4 consolidamos as Camadas 2 e 3 no escore composto experimental de qualidade documental (S_doc) de 0 a 100. Concentramos 50% do peso em consistência/nexo causal (D2) e segurança medicamentosa (D3), que são os principais vetores de dano pós-alta.
Um ponto arquitetural chave é a trava não-compensatória de segurança: se um sumário tiver excelente escrita e 8 seções completas, mas mantiver na lista de alta um medicamento suspenso no BHC por agranulocitose ou síndrome de Stevens-Johnson, a trava rebaixa obrigatoriamente o laudo para no máximo Nível III.
E no modo comitê, exigimos quórum de pelo menos dois modelos independentes — justamente para evitar que a alucinação de um modelo 7B dispare alarmes falsos.""")

    # --------------------------------------------------------------------------
    # SLIDE 9: RESULTADOS GPU N=500 — BENCHMARK DOS 5 MODELOS
    # --------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _add_header_footer(s9, "4.1 Resultados GPU (Colab L4) — Benchmark N = 500", "Comparativo dos 5 Modelos Open-Weights: Modelos Gerais vs. Biomédicos", 9)

    _add_rect(s9, 0.48, 1.12, 12.37, 4.10, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    s9.shapes.add_picture(str(charts["chart3"]), Inches(0.60), Inches(1.18), width=Inches(12.12))

    _add_card(s9, 0.48, 5.34, 4.00, 1.62, "Líder Técnico: Qwen-2.5-7B-Instruct",
              [
                  ("Melhor equilíbrio:", "98,8% JSON válido (494/500), 83,9% de ancoragem literal (1.211/1.450 achados ancorados)."),
                  ("Escore calibrado:", "S_doc IPW 87,94 [IC 95%: 86,84–89,03], mediana 94,95, IQR 22,75 (melhor dispersão)."),
              ], accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=11.0, body_size=9.7, space_after=3)

    _add_card(s9, 4.66, 5.34, 4.00, 1.62, "Demais Gerais 8k: Mistral & LLaMA-3.1",
              [
                  ("Mistral-7B-v0.3:", "elegível (98,2% JSON; mais rápido: 39,3s), porém grounding cai para 44,4%."),
                  ("LLaMA-3.1-8B:", "excluído do comitê por 8,2% erro JSON (>5%); 83 inversões de polaridade (S_doc penalizado 81,33)."),
              ], accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=11.0, body_size=9.7, space_after=3)

    _add_card(s9, 8.84, 5.34, 4.01, 1.62, "Colapso dos Modelos Biomédicos",
              [
                  ("BioMistral-7B (2k):", "0/500 JSON válidos (falha sintática estrutural absoluta em dual_pass)."),
                  ("OpenBioLLM-8B (8k):", "98,4% JSON, mas 11,7% grounding, efeito teto 97,2% ≥85 e 205 veredictos UNKNOWN -> 41,7% trava!"),
              ], accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=11.0, body_size=9.7, space_after=3)

    _add_notes(s9, """[TEMPO: 1:45 | ACUMULADO: 11:45]
Agora entramos nos resultados empíricos reais rodados em GPU NVIDIA L4 no Google Colab sobre todas as 500 notas.
Este slide traz um dos achados mais fortes e contraintuitivos do projeto: os modelos biomédicos especializados falharam severamente na tarefa de juiz estruturado, enquanto os modelos gerais de instrução dominaram.
O Qwen-2.5-7B-Instruct foi o líder claro: 98,8% de JSON válido, 83,9% de ancoragem literal verificada, média IPW de 87,94 e a melhor capacidade discriminativa (IQR de 22,75 pontos).
O Mistral-7B-v0.3 cumpriu o critério de elegibilidade em JSON (98,2%), mas teve ancoragem de apenas 44,4%. Já o LLaMA-3.1-8B teve 8,2% de falhas JSON inrecuperáveis — acima do limite de 5%, sendo automaticamente excluído do comitê — além de 83 inversões de polaridade em citações.
Nos biomédicos: o BioMistral-7B falhou em 100% das 500 notas em gerar JSON válido. E o OpenBioLLM-8B, apesar de 98,4% de JSON válido, colapsou em dois aspectos: apenas 11,7% de suas 2.729 críticas eram literais, deu nota ~5 para quase tudo (97,2% acima de 85, média 95,36) e emitiu 205 veredictos 'UNKNOWN', disparando a trava em 41,7% das notas.""")

    # --------------------------------------------------------------------------
    # SLIDE 10: RESULTADOS GPU — DETERMINISMO, IPW E SENSIBILIDADE NF4 vs. BF16
    # --------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _add_header_footer(s10, "4.2 Resultados GPU — Confiabilidade e Precisão", "Determinismo (Reteste), IPW / Limiar de Grounding e Piloto NF4 vs. BF16", 10)

    _add_card(s10, 0.48, 1.18, 3.98, 5.75, "Teste-Reteste (n = 20 × 2, T = 0,0)",
              [
                  ("Modelos & Precisão:", "Qwen-2.5-7B e Meta-LLaMA-3.1-8B em 2 rodadas independentes — tanto em NF4 4-bit quanto em BF16."),
                  ("Consistência exata:", "100,0% de correspondência em S_doc, notas Likert, veredictos e assinaturas (MAE = 0,00; ICC = 1,000; ρ = 1,000)."),
                  ("Estabilidade de limiar (0,80–0,90):", "variação da ancoragem micro de apenas 1,1 p.p. no Qwen (84,2% -> 83,1%) e 1,3 p.p. no Mistral."),
                  ("Sensibilidade de pesos (13 vetores):", "ranqueamento estável em N = 500 (ρ_mín ≥ 0,962)."),
              ], accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=12.0, body_size=10.3, space_after=5)

    _add_card(s10, 4.68, 1.18, 4.02, 5.75, "IPW vs. Bruto & Comitês (N = 500)",
              [
                  ("Robustez amostral (Bruto vs. IPW):", "diferença ≤ 0,05 ponto nos 4 modelos válidos sobre N=500:"),
                  ("• Qwen-2.5-7B:", "87,99 (bruto) vs. 87,94 (IPW) [IC 86,84–89,03]."),
                  ("• Mistral-7B-v0.3:", "88,40 vs. 88,36 [IC 87,25–89,39]."),
                  ("• OpenBioLLM-8B:", "95,37 vs. 95,36 [IC 94,82–95,78]."),
                  ("• LLaMA-3.1-8B:", "88,59 vs. 88,54 (penalizado 81,33 pelas 41 falhas JSON)."),
                  ("Subcomitê Geral (Qwen + Mistral):", "S_doc IPW 88,14 [87,13; 89,06], mediana 90,30 [IQR 17,20], 13,6% travas (n = 500/500)."),
              ], accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=12.0, body_size=10.2, space_after=4)

    _add_card(s10, 8.92, 1.18, 3.93, 5.75, "Piloto NF4 4-bit vs. BF16 (n = 20)",
              [
                  ("Custo de VRAM:", "BF16 elevou VRAM em ≈2,4× (6,4–6,8 GB -> 13,9–16,4 GB)."),
                  ("Ganho de ancoragem literal:", "BF16 elevou grounding em Qwen (81,5% -> 91,1%), LLaMA (53,7% -> 69,2%) e OpenBioLLM (12,5% -> 36,5%)."),
                  ("Descarta NF4 como causa do colapso:", "em BF16 pleno, BioMistral-7B manteve 0/20 JSON válidos e OpenBioLLM caiu de 100% para 80,0% de JSON!"),
                  ("Conclusão operacional:", "NF4 4-bit preserva aderência sintática e viabiliza operação em GPUs acessíveis, com pequeno ganho de ancoragem em BF16."),
              ], accent_color=C_TEAL, bg_color=C_BG_TEAL, title_size=12.0, body_size=10.1, space_after=5)

    _add_notes(s10, """[TEMPO: 1:00 | ACUMULADO: 12:45]
Antes das ablações, validamos três pilares de confiabilidade técnica:
Primeiro, reprodutibilidade perfeita no teste-reteste (ICC = 1,000, MAE = 0,00) tanto em NF4 quanto em BF16, além de estabilidade de limiar de grounding e dos 13 vetores de pesos em N = 500 (rho mínimo >= 0,962).
Segundo, a diferença entre médias brutas e IPW ficou abaixo de 0,05 ponto, e o Subcomitê Geral (Qwen + Mistral) estabilizou o escore S_doc IPW em 88,14 com 13,6% de travas.
Terceiro, executamos o piloto controlado NF4 4-bit versus BF16 em precisão plena (n=20): BF16 multiplicou a VRAM por 2,4x e elevou a ancoragem entre +9,6 e +24,0 p.p., mas o BioMistral seguiu em 0/20 e o OpenBioLLM caiu para 80% de JSON — descartando a quantização 4-bit como causa raiz do colapso dos modelos biomédicos.""")

    # --------------------------------------------------------------------------
    # SLIDE 11: RESULTADOS GPU — ABLAÇÃO ARQUITETURAL E DE ENTRADA (n = 50)
    # --------------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _add_header_footer(s11, "4.3 Resultados GPU — Ablações (n = 50)", "Ablação Arquitetural (4 Vias) e Ablação Cruzada de Entrada (3 Vias)", 11)

    _add_rect(s11, 0.48, 1.12, 12.37, 4.08, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    s11.shapes.add_picture(str(charts["chart4"]), Inches(0.60), Inches(1.18), width=Inches(12.12))

    _add_card(s11, 0.48, 5.32, 6.08, 1.66, "Ablação Arquitetural — Evidência Parcial para H2",
              [
                  ("Ganho no Grounding (vs. zero-shot):", "LLaMA salta de 19,1% para 47,0% (+27,9 p.p.); Qwen sobe de 69,3% para 79,0% (e 86,1% c/ checklist)."),
                  ("Teto vs. consenso clínico (n=37):", "Checklist sem Ficha inflou Qwen a 98,79; LLaMA zero-shot teve MAE 0,39 / QWK 0,171 (n=36), porém com só 19,1% grounding e ρ=0,134 (p=0,434)."),
              ], accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=11.2, body_size=9.5, space_after=3)

    _add_card(s11, 6.77, 5.32, 6.08, 1.66, "Ablação de Entrada — Refutação Honesta de H3",
              [
                  ("Colapso do Dual-Pass Split:", "aderência JSON de 4% (Qwen), 0% (LLaMA) e 0% (BioMistral). Nos logs: 96–100% de estouro de max_new_tokens=450/passo em Qwen/LLaMA; erro sintático nativo no BioMistral (hit_max=0)."),
                  ("Segmented (1,5k) vs. full_8k:", "Qwen manteve 96% JSON e 90,8% grounding, mas cobriu apenas 54,3% do texto (r = 0,699 vs full_8k)."),
              ], accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=11.2, body_size=9.8, space_after=3)

    _add_notes(s11, """[TEMPO: 1:45 | ACUMULADO: 14:30]
Aqui estão os resultados das duas ablações sobre as 50 notas de referência clínica.
À esquerda, na ablação arquitetural (testando H2): o scaffolding e o checklist elevaram drasticamente a ancoragem literal frente ao zero-shot — no LLaMA foi de 19,1% para 47,0%, e no Qwen de 69,3% para 79,0%. Mais interessante ainda: o checklist sem a Ficha de Fatos fez o Qwen disparar um efeito teto extremo (média 98,79, encontrando falhas em apenas 6 das 50 notas). Quando injetamos a Ficha de Fatos e a fusão híbrida, o escore recalibra para 87,01 com desvios claros em 23 das 50 notas.
À direita, temos uma refutação honesta e importante da Hipótese H3: o Dual-Pass Split falhou nos três modelos (4% no Qwen, 0% no LLaMA e BioMistral). Ao auditar os logs de telemetria dos checkpoints, identificamos duas causas raízes distintas: no Qwen e no LLaMA, 96% a 100% das falhas estouraram o orçamento de saída de 450 tokens por passo (hit_max=48/50 e 50/50); já no BioMistral, hit_max foi zero — ele simplesmente falhou na sintaxe JSON mesmo sem estourar tokens. Assim, H3 é rejeitada na configuração atual.""")

    # --------------------------------------------------------------------------
    # SLIDE 12: RESULTADOS GPU — DEGRADAÇÃO SINTÉTICA PAREADA (n = 100)
    # --------------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    _add_header_footer(s12, "4.4 Resultados GPU — Degradação Controlada (n = 100)", "Sensibilidade Dose-Resposta (A–D) vs. ROUGE-L e Limite nos Bypasses Regex", 12)

    _add_rect(s12, 0.48, 1.12, 12.37, 4.08, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    s12.shapes.add_picture(str(charts["chart5"]), Inches(0.60), Inches(1.18), width=Inches(12.12))

    _add_card(s12, 0.48, 5.32, 3.96, 1.66, "Sanidade (A–C) vs. ROUGE-L",
              [
                  ("Dose-resposta monotônica:", "quedas progressivas de 5% -> 30% (Mod. B até −34,68 pts; Mod. A −18,62; Mod. C −16,95; p_Friedman < 0,001)."),
                  ("Cegueira do ROUGE-L:", "manteve 0,997–0,999 em A e C mesmo sob supressão severa."),
              ], accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=11.0, body_size=9.7, space_after=3)

    _add_card(s12, 4.62, 5.32, 4.02, 1.66, "Mod. D Explícita (Inter-Seções)",
              [
                  ("Detecção forte:", "queda de −14,96 a −15,98 pts no Híbrido (d=0,80; p_Holm < 0,001), superando Camadas 1–2 isoladas (−7,16 a −7,81) e LLM isolado (−11,08 a −12,63)."),
                  ("ROUGE-L falhou:", "0,985–0,992 diante da contradição crítica."),
              ], accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=11.0, body_size=9.7, space_after=3)

    _add_card(s12, 8.82, 5.32, 4.03, 1.66, "Achado Negativo: 3 Bypasses Regex",
              [
                  ("Sem gatilho da Camada 2:", "Qwen-2.5-7B NF4 não penalizou paráfrase (−2,02), contradição de dose (−1,60) nem siglas não-ISMP (−2,29) -> p_Holm = 1,0."),
                  ("Artefato do injetor:", "em ~15% sem BHC formal, o injetor adicionou cabeçalho BHC, elevando C1–2 em +2,8 a +3,2 pts!"),
              ], accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=11.0, body_size=9.7, space_after=3)

    _add_notes(s12, """[TEMPO: 1:45 | ACUMULADO: 16:15]
Na fase de degradação pareada em 100 notas com Qwen-2.5-7B, à esquerda vemos que as modalidades A, B e C apresentam curvas dose-resposta monotônicas e altamente significativas, enquanto o baseline ROUGE-L fica travado em 0,997–0,999 — provando por que métricas superficiais de n-gramas são inúteis para auditoria clínica. Na Modalidade D explícita, o pipeline híbrido derruba a nota em ~15 a 16 pontos (p_Holm < 0,001), superando tanto as regras isoladas quanto o LLM isolado.
Porém — e este é o achado negativo mais crítico à direita — desenhamos três perturbações sutis que contornam propositalmente os regexes da Camada 2: paráfrase clínica de suspensão sem gatilho lexical, contradição numérica de dose mantendo os 5 campos intactos, e siglas ambíguas fora da lista ISMP (como CPZ e TIW). Sem o alerta da Camada 2, o Qwen 7B em 4 bits NÃO detectou nenhuma das três! Além disso, identificamos um artefato experimental: quando o sumário original não tinha cabeçalho BHC formal, o injetor inseria 'Brief Hospital Course:', aumentando a completude da Camada 1 em +2,8 a +3,2 pontos e fazendo a nota degradada subir levemente. Esse achado mostra exatamente onde um NLI neural na Camada 2 é indispensável.""")

    # --------------------------------------------------------------------------
    # SLIDE 13: RESULTADOS — VIÉS DE EXTENSÃO (MEDJUDGE EIXOS a e b)
    # --------------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    _add_header_footer(s13, "4.5 Auditoria de Viés de Extensão (MedJUDGE)", "Eixo (a): Padding Neutro (n = 100) e Eixo (b): Correlação Parcial (n = 37 e n = 50)", 13)

    _add_rect(s13, 0.48, 1.12, 12.37, 4.08, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    s13.shapes.add_picture(str(charts["chart6"]), Inches(0.60), Inches(1.18), width=Inches(12.12))

    _add_card(s13, 0.48, 5.32, 6.08, 1.66, "Eixo (a) — Padding Neutro (+311 pal., n = 100)",
              [
                  ("Equivalência média TOST (±3,0 pts):", "confirmada no Híbrido (Δ = +0,096 pts; p = 0,008) e no LLM isolado (+0,249; p = 0,041)."),
                  ("Instabilidade local:", "70% variaram ≤ ±3 pts (MAE 4,59 vs. 5,79), mas com saltos pontuais (máx. 75,2) ao cruzar limiar da trava/janela."),
              ], accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=11.0, body_size=9.6, space_after=3)

    _add_card(s13, 6.77, 5.32, 6.08, 1.66, "Eixo (b) — Correlação Parcial Controlada (n = 37 e n = 50)",
              [
                  ("Camadas 1–2 isentas de viés:", "ρ_parcial = +0,154 (p = 0,370 em n=37; p = 0,611 em n=50). Qwen (-0,282, p=0,100) e LLaMA (p=0,108) não significativos."),
                  ("Penalização de extensão ativa:", "Mistral (-0,502, p=0,002), OpenBioLLM (-0,348, p=0,038) e Subcomitê (-0,406, p=0,014) penalizam sumários mais longos (confirmado em n=50)."),
              ], accent_color=C_CRIMSON, bg_color=C_BG_CRIMSON, title_size=11.0, body_size=9.5, space_after=3)

    _add_notes(s13, """[TEMPO: 1:00 | ACUMULADO: 17:15]
Para auditar viés de extensão segundo o protocolo MedJUDGE, combinamos dois eixos complementares:
À esquerda, no Eixo (a) de padding neutro (+311 palavras administrativas em n=100), o Pipeline Híbrido passou no teste de equivalência TOST na média (+0,096 pts, p=0,008), mas exibiu instabilidade local em casos extremos (máximo 75,2 pts).
À direita, no Eixo (b), ao controlar a correlação de extensão pela qualidade real medida pelo consenso médico em n=37 (e confirmada em n=50), somente as Camadas 1–2 mostraram-se livres de viés (+0,154, p=0,370). Já Mistral, OpenBioLLM e o Subcomitê apresentaram viés negativo estatisticamente significativo — penalizando sumários mais longos (p <= 0,038) —, enquanto Qwen (p=0,100) e LLaMA (p=0,108) ficaram acima de 0,05.""")

    # --------------------------------------------------------------------------
    # SLIDE 14: VALIDAÇÃO CLÍNICA DUPLO-CEGA — PROTOCOLO E PAINEL A (n = 37)
    # --------------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    _add_header_footer(s14, "5.1 Validação Clínica Duplo-Cega (n = 37 Pareados)", "Protocolo Psiquiátrico e Concordância Inter-Avaliadores (Painel A)", 14)

    _add_rect(s14, 0.48, 1.12, 12.37, 0.44, C_BG_EMERALD, border_color=C_EMERALD, border_width=1.1, rounded=True)
    _add_textbox(s14, 0.62, 1.15, 12.1, 0.36,
                 "CONCLUÍDO (Cloud Run, 0,0% N/A): P1 = 50/50 (mediana 643,0s; média 3,90±0,61) | P2 = 37/50 (1.272,0s; 4,10±0,60) | Mann-Whitney 37 vs. 13: p ≥ 0,070.",
                 font_size=10.5, bold=True, color=C_EMERALD, valign=MSO_ANCHOR.MIDDLE)

    _add_card(s14, 0.48, 1.70, 4.45, 5.22, "Desenho & Rubrica Ad Hoc (D1–D5)",
              [
                  ("2 Psiquiatras (CFM >10 anos):", "coautores declarados (FUTURE-AI), sob duplo cegamento aos estratos E1–E4 e às saídas das Camadas 1–3."),
                  ("Coorte pareada (n = 37):", "7 E1, 6 E2, 11 E3, 13 E4 (185 pares dimensionais); sensibilidade completa n = 50 com P1."),
                  ("Rubrica ad hoc (1–5):", "sintetizada de PDQI-9, PDSQI-9, CareTransition-Audit e Williams (2025) — sem validação psicométrica prévia."),
                  ("Mesma diretriz dos LLMs:", "não penalizar marcadores HIPAA ('___') nem ausência de código CID numérico."),
                  ("Principal foco de divergência:", "D4 concentrou 17/23 notas com |P1−P2| > 1 pt (deslocamento de 1,06 pt: P1 2,86 vs. P2 3,92)."),
              ], accent_color=C_BLUE, title_size=11.5, body_size=9.8, space_after=4)

    # Tabela Painel A (Inter-avaliadores n = 37)
    _add_rect(s14, 5.12, 1.70, 7.73, 5.22, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    _add_textbox(s14, 5.28, 1.78, 7.40, 0.32,
                 "PAINEL A — CONCORDÂNCIA INTER-PSIQUIATRAS (P1 vs. P2, n = 37 PAREADOS)",
                 font_size=11.2, bold=True, color=C_NAVY)

    pa_rows = [
        ["Dimensão", "QWK [IC 95%]", "ICC", "α", "ρ (p)", "MAE", "±1 pt", "Div. >1"],
        ["D1: Cobertura Estrut.", "0,521 [0,222; 0,743]", "0,528", "0,486", "0,509 (0,001)", "0,59", "91,9%", "3/37 (8,1%)"],
        ["D2: Consist. / Nexo", "0,341 [0,023; 0,591]", "0,347", "0,341", "0,333 (0,044)", "0,65", "89,2%", "4/37 (10,8%)"],
        ["D3: Seg. Medicam.", "0,279 [-0,060; 0,571]", "0,284", "0,295", "0,288 (0,084)", "0,49", "89,2%", "4/37 (10,8%)"],
        ["D4: Orient. / Alarmes", "0,054 [-0,104; 0,191]", "0,055", "-0,224", "0,127 (0,454)", "1,32", "54,1%", "17/37 (45,9%)"],
        ["D5: Clareza Linguíst.", "0,357 [0,121; 0,542]", "0,363", "0,309", "0,405 (0,013)", "0,54", "100,0%", "0/37 (0,0%)"],
        ["Global (185 pares)", "0,355 [0,224; 0,453]", "0,357", "0,367", "0,369 (<0,0001)", "0,72", "84,9%", "23/37 (62,2%)"],
    ]
    tpa_s = s14.shapes.add_table(len(pa_rows), 8, Inches(5.24), Inches(2.16), Inches(7.48), Inches(3.85))
    tpa = tpa_s.table
    for r_i, r_data in enumerate(pa_rows):
        for c_i, val in enumerate(r_data):
            tpa.cell(r_i, c_i).text = val
    _style_table(tpa, [1.62, 1.56, 0.56, 0.62, 1.12, 0.54, 0.60, 0.86], header_bg=C_NAVY, font_size=8.6)

    _add_textbox(s14, 5.28, 6.12, 7.40, 0.72,
                 "Leitura clínica: D1 (0,521) e D5 (0,357) atingiram os melhores acordos; D3 apresentou efeito teto; D4 refletiu diferença de rigor interpretativo sobre seguimento mascarado ('___'), reforçando a necessidade de calibração piloto e 3º adjudicador.",
                 font_size=9.3, color=C_SLATE, line_spacing=1.15)

    _add_notes(s14, """[TEMPO: 1:00 | ACUMULADO: 18:15]
Entramos agora na avaliação clínica duplo-cega executada na plataforma Cloud Run por dois psiquiatras experientes, com taxa de N/A igual a zero. O Psiquiatra 1 concluiu todas as 50 notas e o Psiquiatra 2 concluiu 37, gerando 37 casos pareados (185 pares dimensionais), sem diferença estatística frente às 13 notas exclusivas de P1 (Mann-Whitney p >= 0,070).
No acordo inter-psiquiatras (Painel A), obtivemos QWK global de 0,355 [0,224; 0,453], Spearman 0,369 (p < 0,0001) e 84,9% de concordância em ±1 ponto. Cobertura Estrutural (D1 = 0,521) e Clareza (D5 = 0,357) lideraram, enquanto D4 (Orientações e Alarmes) concentrou 17 das 23 notas com divergência >1 ponto devido a um deslocamento médio de 1,06 ponto entre P1 e P2 sobre seções de seguimento mascaradas por '___'.""")

    # --------------------------------------------------------------------------
    # SLIDE 15: RESULTADOS CLÍNICOS — CAMADAS 1–2 vs. LLMs EM ICL (n = 37 / 50)
    # --------------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    _add_header_footer(s15, "5.2 Validação Clínica — Confronto Automatizado (n = 37 e n = 50)", "Camadas 1–2 Determinísticas Superam Juízes 7B–8B Não Calibrados em ICL", 15)

    _add_rect(s15, 0.48, 1.12, 12.37, 4.08, C_WHITE, border_color=C_BORDER, border_width=0.9, rounded=True)
    s15.shapes.add_picture(str(charts["chart7"]), Inches(0.60), Inches(1.18), width=Inches(12.12))

    _add_card(s15, 0.48, 5.32, 4.00, 1.66, "Cautela na Métrica Primária (QWK)",
              [
                  ("IC 95% inclui zero em todos:", "Camadas 1–2 QWK = 0,000 [-0,303; 0,292]; LLMs entre -0,050 e 0,158 (Mistral)."),
                  ("Causa estatística:", "compressão de teto (≈4,0) e sensibilidade ao arredondamento de semi-inteiros no consenso."),
              ], accent_color=C_AMBER, bg_color=C_BG_AMBER, title_size=10.8, body_size=9.4, space_after=3)

    _add_card(s15, 4.66, 5.32, 4.00, 1.66, "Liderança das Camadas 1–2 (C1–2)",
              [
                  ("Consenso n = 37:", "menor erro (MAE 0,44 vs. 0,67–0,82), maior QWK_piso (0,268), 91,9% em ±1 e ρ = 0,299 (p=0,073; D4: ρ=0,380, p=0,020)."),
                  ("Sensibilidade n = 50 (P1):", "QWK = 0,291 | ρ = 0,381 (p=0,006) | MAE = 0,46 — superando todos os LLMs e comitês."),
              ], accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=10.8, body_size=9.4, space_after=3)

    _add_card(s15, 8.84, 5.32, 4.01, 1.66, "Papel Complementar dos LLMs 7B–8B",
              [
                  ("Frente a P1 e P2 isolados (n=37):", "C1–2 mantém vantagem (MAE 0,43/0,54 vs. ≥0,69 nos LLMs; ρ ≤ 0,129 nos LLMs)."),
                  ("Convergência literária:", "alinha-se a Croxford (2025), Dasula (2026) e CliniBench — sem QLoRA+DPO, apoio à triagem com revisão humana."),
              ], accent_color=C_BLUE, bg_color=C_BG_BLUE, title_size=10.8, body_size=9.4, space_after=3)

    _add_notes(s15, """[TEMPO: 1:00 | ACUMULADO: 19:15]
Este slide sintetiza o achado central da avaliação clínica: comparando todos os sistemas contra o consenso pareado em n=37 e na sensibilidade n=50.
Com rigor absoluto: na métrica primária contínua arredondada (QWK), os intervalos de confiança de 95% de todos os avaliadores incluíram zero (0,000 nas Camadas 1–2; -0,050 a 0,158 nos LLMs), refletindo forte compressão de teto perto da nota 4 e sensibilidade a semi-inteiros.
Porém, nas métricas contínuas e no piso discreto, as Camadas 1–2 determinísticas superaram consistentemente os juízes 7B-8B em ICL: menor erro absoluto (MAE 0,44 vs. 0,67–0,82), maior QWK de piso (0,268), 91,9% em ±1, destaque significativo em D4 (rho=0,380, p=0,020) e liderança clara em n=50 (QWK=0,291, rho=0,381, p=0,006). Isso converge com Croxford (2025), Dasula (2026) e CliniBench: sem fine-tuning supervisionado sobre consenso adjudicado, regras determinísticas são a base mais estável e LLMs compactos atuam como complemento auditável.""")

    # --------------------------------------------------------------------------
    # SLIDE 16: DISCUSSÃO, TAXONOMIA EPISTÊMICA E LIMITAÇÕES
    # --------------------------------------------------------------------------
    s16 = prs.slides.add_slide(blank)
    _add_header_footer(s16, "6. Discussão Crítica", "Taxonomia de Discrepâncias e Limitações Empíricas do Estudo", 16)

    _add_card(s16, 0.48, 1.18, 5.55, 5.75, "Taxonomia em 4 Níveis Epistêmicos",
              [
                  ("1. Inconsistência Textual (Camadas 1–2):", "desvios de formato/sintaxe — siglas ISMP, trailing zeros, omissão de via/frequência ou cabeçalho formal ausente."),
                  ("2. Inconsistência Documental (Camada 3 + Trava):", "contradições lógicas internas no sumário — fármaco suspenso no BHC mantido na alta, dose divergente, plano desconectado do diagnóstico."),
                  ("3. Inconsistência Clínica (Avaliação Médica):", "adequação substantiva do raciocínio diagnóstico/terapêutico às diretrizes médicas — exige especialista."),
                  ("4. Assimetria Contextual (Limite Estrutural):", "quando a evidência comprobatória reside em evoluções diárias ou exames ausentes do sumário isolado (Hegselmann 2024)."),
              ], accent_color=C_BLUE, title_size=12.5, body_size=10.6, space_after=7)

    _add_card(s16, 6.22, 1.18, 6.63, 5.75, "Limitações Críticas Identificadas (Autocrítica)",
              [
                  ("Avaliação clínica (n = 37 pareados):", "2 psiquiatras coautores sem 3º adjudicador externo; divergência >1 pt em 62,2% das notas (17/37 em D4) e 64,9% em E3–E4 (efeito teto ≈4,0)."),
                  ("Construto e analisador:", "auditoria restrita a sumários isolados; rubrica ad hoc D1–D5 e escore S_doc sem validação psicométrica; Parser v2 em inglês exige adaptação ao SUS."),
                  ("Colapso dos biomédicos e bypasses (7B):", "BioMistral (0% JSON em NF4 e BF16) e OpenBioLLM (11,7% grounding); Qwen falhou nos 3 bypasses semânticos D1–D3 (agravado por artefato BHC do injetor)."),
                  ("Escopo experimental:", "único prompt (T=0,0), piloto BF16 restrito a n=20, Dual-Pass limitado a max_new_tokens=450 e ausência de decodificação CFG."),
                  ("Corpus local:", "falha DEFLATE truncou 5,90% (19.579 registros finais) do espelho local; generalização restrita a inglês/EUA."),
              ], accent_color=C_CRIMSON, bg_color=C_WHITE, title_size=12.5, body_size=10.1, space_after=5)

    _add_notes(s16, """[TEMPO: 0:30 | ACUMULADO: 19:45]
Na discussão, separamos nossas descobertas em quatro níveis epistêmicos e assumimos cinco limitações centrais com total transparência: a avaliação clínica em n=37 sem terceiro adjudicador e com divergência concentrada em D4; o caráter ad hoc da rubrica D1–D5 e do escore S_doc; a falha nos bypasses semânticos sem NLI neural; o escopo experimental (único prompt, piloto BF16 n=20, sem CFG); e o truncamento DEFLATE de 5,90% em corpus norte-americano.""")

    # --------------------------------------------------------------------------
    # SLIDE 17: CONCLUSÕES, HIPÓTESES E TRABALHOS FUTUROS
    # --------------------------------------------------------------------------
    s17 = prs.slides.add_slide(blank)
    _add_header_footer(s17, "7. Conclusões e Próximos Passos", "Síntese das Hipóteses, Posicionamento Operacional e Trabalhos Futuros", 17)

    # Tabela-síntese das hipóteses à esquerda
    h_rows = [
        ["Hipótese", "Veredicto Final", "Evidência Empírica Consolidada"],
        ["H1 (Regras Determ.)", "PARCIALMENTE\nCONFIRMADA", "Mod. A–C p<0,0001; livre de viés (p=0,370); líder em MAE (0,44), piso (0,268) e n=50 (QWK 0,291; ρ=0,381); QWK contínuo nulo e perdas em MSE/PPH/bypasses."],
        ["H2 (Scaffolding)", "PARCIALMENTE\nCONFIRMADA", "Eleva grounding (até +27,9 p.p.) e Mod. D (-15,98 vs. -7,16); mas sem QWK clínico sig. em ICL e com viés negativo de extensão em Mistral/OpenBioLLM/Subcomitê."],
        ["H3 (Dual-Pass 2k)", "REFUTADA\n(diagnóstico claro)", "4% JSON (Qwen) e 0% (LLaMA/BioMistral) por estouro de 450 tok saída e falha sintática nativa (mantida em BF16)."],
    ]
    th_s = s17.shapes.add_table(len(h_rows), 3, Inches(0.48), Inches(1.18), Inches(6.55), Inches(3.85))
    th = th_s.table
    for r_i, r_data in enumerate(h_rows):
        for c_i, val in enumerate(r_data):
            th.cell(r_i, c_i).text = val
    _style_table(th, [1.45, 1.45, 3.65], header_bg=C_NAVY, font_size=9.2)

    _add_card(s17, 0.48, 5.18, 6.55, 1.76, "Posicionamento Atual & Governança DUA",
              [
                  ("Papel operacional:", "recurso de apoio à triagem documental condicionado à revisão humana — não avaliador clínico autônomo."),
                  ("Reprodutibilidade:", "código, prompt v3.0, SHA-256 e JSONs agregados livres de texto clínico do MIMIC-IV."),
              ], accent_color=C_EMERALD, bg_color=C_BG_EMERALD, title_size=11.3, body_size=9.8, space_after=3)

    _add_card(s17, 7.25, 1.18, 5.60, 5.76, "Trabalhos Futuros Prioritários",
              [
                  ("1. Consenso Adjudicado Externo:", "calibrar rubrica D4 em piloto conjunto e incorporar 3º psiquiatra adjudicador independente para divergências > 1 ponto."),
                  ("2. NLI Neural + NegEx na Camada 2:", "substituir triagem determinística por encoder NLI clínico leve (ex.: DeBERTa) + NegEx/ConText para captar bypasses semânticos (D1–D3)."),
                  ("3. Decodificação CFG & Injetor:", "aplicar Grammar-Constrained Decoding (CFG) para garantir JSON 100% válido e eliminar artefato de cabeçalho BHC no injetor."),
                  ("4. Alinhamento Supervisionado:", "ajuste fino via QLoRA + DPO sobre consensos clínicos adjudicados (seguindo Croxford et al., 2025)."),
                  ("5. Validação Multicêntrica no SUS (PT-BR):", "adaptar Parser v2, lista ISMP Brasil e corpus nacional de altas psiquiátricas em português."),
              ], accent_color=C_TEAL, title_size=12.5, body_size=10.3, space_after=6)

    _add_notes(s17, """[TEMPO: 0:15–0:30 | ACUMULADO: 20:00]
Em síntese: H1 e H2 foram parcialmente confirmadas e H3 foi refutada com diagnóstico técnico preciso. Na ausência de ajuste fino supervisionado sobre consenso adjudicado, regras determinísticas auditáveis fornecem a base mais estável, cabendo aos modelos 7B-8B papel complementar em desambiguação e citações literais — posicionando o pipeline como ferramenta de apoio à triagem documental sob revisão humana. Como próximos passos: terceiro adjudicador externo, NLI neural + NegEx, CFG, QLoRA+DPO e validação multicêntrica em português no SUS. Muito obrigado e fico à disposição para perguntas!""")

    prs.save(str(PPTX_PATH))
    print(f"Apresentação salva com sucesso em: {PPTX_PATH}")


if __name__ == "__main__":
    chart_paths = generate_charts()
    print("Gráficos gerados:")
    for k, p in chart_paths.items():
        print(f"  {k}: {p}")
    build_presentation(chart_paths)
