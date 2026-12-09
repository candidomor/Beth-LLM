# 🩺 Avaliação da Qualidade Documental de Sumários de Alta de Psiquiatria com Modelos de Linguagem Abertos

**Projeto de Mestrado em Informática Médica e Computação Aplicada**  
**Submissão Alvo:** Formato de Artigo da Sociedade Brasileira de Computação (SBC)  
**Corpus Experimental:** MIMIC-IV-Note v2.2 — *Psychiatry Hospital Discharge Summaries* (`Service: PSYCHIATRY`, pool elegível $N = 7.131$, coorte congelada $N = 500$ de $486$ pacientes únicos)

---

## 📂 1. Estrutura do Repositório (Entregas Oficiais)

```text
├── artigo/                          # Entrega 1: Artigo científico em LaTeX (padrão SBC) e PDF compilado
├── apresentacao/                    # Entrega 2: Apresentação em PowerPoint (.pptx) e gráficos gerados
├── notebooks/                       # Entrega 3: Notebook Google Colab (execução reproduzível em GPU)
│   └── colab_pipeline_execution_v5.ipynb
├── pipeline/                        # Entrega 4 (Código): Camadas 1–4, parsers, heurísticas, LLM-as-a-Judge e CQ-DS
├── configs/                         # Configurações experimentais (matriz de 5 modelos e hiperparâmetros)
├── src/                             # Módulos de validação clínica e concordância inter-anotadores
├── scripts/                         # Scripts auxiliares (tabelas LaTeX, geração de slides, consolidação SAP)
├── tests/                           # Suíte de testes unitários automatizados
├── docs/                            # Especificação do projeto (projeto.md)
├── data/                            # Instruções de obtenção do MIMIC-IV-Note (dados brutos ignorados via .gitignore)
├── pipeline_output/                 # Saídas locais de execução (dados de pacientes ignorados via .gitignore)
├── freeze_cohort.py                 # Congelamento imutável da coorte (N=500 / n=50) e recalibração determinística
├── run_gpu_experiments.py           # Orquestrador dos experimentos em GPU (benchmark, ablações e degradações)
├── run_pipeline.py                  # Executor CLI da pipeline completa
└── test_pipeline.py                 # Teste ponta a ponta em modo sintético
```

---

## 📌 2. Alinhamento Terminológico e Escopo da Pesquisa

Este projeto estabelece uma metodologia computacional neuro-simbólica e clínica para auditoria e mensuração da qualidade documental de **Sumários de Alta Hospitalar de Psiquiatria** (*Psychiatric Hospital Discharge Summaries*), utilizando exclusivamente **modelos de linguagem de pesos abertos (*open-weights*)** executáveis em ambiente de GPU acessível (Google Colab com GPU T4 de 16 GB ou servidor Ollama local).

* **Foco 100% Psiquiatria:** A coorte experimental (`cohort_experimental_500.parquet`, $N = 500$ notas de $486$ pacientes únicos) e o padrão-ouro médico (`cohort_human_50.parquet`, $n = 50$ notas) são compostos exclusivamente por sumários de alta do serviço de **Psiquiatria (`PSYCHIATRY`)** do MIMIC-IV-Note v2.2.
* **Métricas Empíricas de Desempenho:** Throughput (documentos/s), latência por sumário, consumo de RAM/VRAM, taxa de adesão JSON e taxa de cobertura de tokens são mensurados empiricamente durante a execução.

---

## 🏗️ 3. Arquitetura da Pipeline Metodológica (5 Etapas + Validação)

```
====================================================================================================
              PIPELINE DE AVALIAÇÃO DOCUMENTAL EM SUMÁRIOS DE ALTA DE PSIQUIATRIA
====================================================================================================

 [ETAPA 0: Seleção Psiquiátrica, Estratificação e Perturbação Sintética]
   │  • Extração dedicada de sumários de Psiquiatria (Service: PSYCHIATRY; N_pool = 7.131)
   │  • Coorte congelada imutável N = 500 (486 pacientes) + padrão-ouro n = 50 (2 médicos cegos)
   │  • Reponderação IPW + Cluster Bootstrap por subject_id
   │  • Degradação sintética controlada (Mod A: posologia; Mod B: omissão; Mod C: ISMP;
   │    Mod D: contradição psicofarmacológica inter-seções como Lamotrigina/SJS ou Clozapina/ANC)
   ▼
 [CAMADA 1: Parser Estrutural Baseado em Âncoras MIMIC-IV (100% Psiquiatria)]
   │  • Segmentação por âncoras canônicas de topo (impede truncamento do BHC por subtítulos '# Legal:', etc.)
   │  • Tratamento de artefatos de desidentificação ('___rief Hospital Course:')
   │  • Classificação: DOCUMENTED, ABSENT, ANONYMIZED_PLACEHOLDER ('___') e NOT_APPLICABLE
   │  • Consolidação de prescrições multi-linha ('1. Drug... / Sig: / Disp:')
   │  • Extração de MSE, Past Psychiatric History, sinais de alarme (988/SI/HI/SJS) e restrições
   ▼
 [CAMADA 2: Métricas Determinísticas + Ficha de Fatos Determinística (Scaffolding)]
   │  • Legibilidade Flesch/FKGL higienizada (narrativa clínica vs. instruções ao paciente)
   │  • Auditoria contextual de siglas proibidas ISMP / Joint Commission ("Do Not Use")
   │  • Auditoria de Integridade Posológica Multi-Linha e conflito com alergias psicofarmacológicas
   │  • Triagem NLI Zero-Shot inter-seções + construção da Ficha de Fatos Determinística
   ▼
 [CAMADA 3: LLM-as-a-Judge com Scaffolding e Engenharia de Contexto (5 Modelos)]
   │  • 3 Gerais de Janela Ampla (8k): Qwen-2.5-7B, Mistral-7B-v0.3, LLaMA-3.1-8B (full_8k)
   │  • 1 Biomédico Clássico (2k): BioMistral-7B via Dual-Pass Split (2 grupamentos de tokens)
   │  • 1 Biomédico Nova Geração (8k): Llama3-OpenBioLLM-8B (full_8k)
   │  • Prompt clínico em inglês + Ficha de Fatos da Camada 2 + temperatura 0.0
   │  • Auditoria de ancoragem literal (literal_grounding_rate) + zero fallback silencioso para mock
   ▼
 [ETAPA DE VALIDAÇÃO: Padrão-Ouro com 2 Médicos + Ablação Tripla de Contexto]
   │  • Concordância cega contra 2 médicos avaliadores (n = 50): Kappa Quadrático, ICC(2,1), Spearman, MAE
   │  • Ablação tripla de entrada: Recorte Único (1.5k) vs. Dual-Pass Split (2x1.15k) vs. Full-Context (8k)
   │  • Teste de viés de tamanho com correlação parcial (MedJUDGE)
   ▼
 [CAMADA 4: Score Experimental CQ-DS, Trava de Segurança e Exportação SBC]
   │  • Índice Composto CQ-DS (0 a 100) com trava não-compensatória de segurança clínica
   │  • Classificação em Níveis I a IV e análise de sensibilidade de pesos (LOOCV / Spearman)
   │  • Exportação automatizada de tabelas LaTeX (booktabs) no padrão SBC
====================================================================================================
```

---

## 🔒 4. Governança de Dados PhysioNet e Integridade da Coorte

Em estrita conformidade com o **Data Use Agreement (DUA)** do PhysioNet para o MIMIC-IV-Note:

1. **Bloqueio de Versionamento (`.gitignore`):** Dados brutos (`discharge.csv.gz`), bases SQLite (`explorer.db`), arquivos `.parquet` e planilhas contendo textos reais não são versionados no Git.
2. **Modo Mock 100% Sintético:** [`pipeline/synthetic_fixtures.py`](pipeline/synthetic_fixtures.py) contém fixtures fictícias clínicas e **psiquiátricas (`SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES`)** para testes e CI/CD.
3. **Sem Fallback Silencioso para Mock:** Erros de conexão ou timeout em backends reais (`ollama` / `transformers`) não são mascarados com respostas simuladas (`allow_mock_fallback=False` por padrão).
4. **Imutabilidade da Coorte em Anotação Médica:** O comando `python freeze_cohort.py --recalibrate_only` recalcula métricas das Camadas 1 e 2 preservando intactos os exatos `500` e `50` `note_id`s congelados (com verificação SHA-256).

---

## 🤖 5. Matriz Experimental dos 5 Modelos Open-Weights

A pipeline compara um desenho experimental controlado com **5 modelos open-weights** ([`configs/experiment_config.yaml`](configs/experiment_config.yaml)):

| Grupo Experimental | Modelo | Identificador Hugging Face | Janela | Estratégia de Entrada |
|---|---|---|:---:|---|
| **Geral (8k)** | **Qwen 2.5 7B** | `Qwen/Qwen2.5-7B-Instruct` | 128k (op: 8k) | `full_8k` + Ficha Camada 2 |
| **Geral (8k)** | **Mistral 7B v0.3** | `mistralai/Mistral-7B-Instruct-v0.3` | 32k (op: 8k) | `full_8k` + Ficha Camada 2 |
| **Geral (8k)** | **LLaMA 3.1 8B** | `meta-llama/Meta-Llama-3.1-8B-Instruct` | 128k (op: 8k) | `full_8k` + Ficha Camada 2 |
| **Biomédico Clássico (2k)** | **BioMistral 7B** | `BioMistral/BioMistral-7B` | **2.048** | **`dual_pass_split` (2 grupamentos de tokens)** |
| **Biomédico Nova Geração (8k)** | **Llama3-OpenBioLLM-8B** | `aaditya/Llama3-OpenBioLLM-8B` | **8.192** | **`full_8k` + Ficha Camada 2** |

---

## 🚀 6. Comandos Rápidos

* **Executar toda a suíte de testes unitários:**
  ```cmd
  py -3.12 -m unittest discover -s tests -p "test_*.py" -v
  ```
* **Executar teste ponta a ponta da pipeline:**
  ```cmd
  py -3.12 test_pipeline.py
  ```
* **Recalibrar metadados da coorte congelada sem alterar os `note_id`s:**
  ```cmd
  py -3.12 freeze_cohort.py --recalibrate_only
  ```
* **Orquestrar execução em lote (com escolha automática de `full_8k` / `dual_pass_split`):**
  ```cmd
  py -3.12 run_pipeline.py --sample_size 50 --model openbiollm_8b --input_representation auto
  ```
