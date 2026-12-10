# 🩺 Auditoria Documental de Sumários de Alta Psiquiátrica no MIMIC-IV-Note v2.2 com Regras Determinísticas e LLMs de Pesos Abertos

**Programa de Pós-Graduação em Computação Aplicada (PPGCA) — Universidade Presbiteriana Mackenzie**  
**Disciplina:** Modelos de Linguagem e Generativos  
**Formato de Publicação:** Sociedade Brasileira de Computação (SBC)  
**Corpus Experimental:** MIMIC-IV-Note v2.2 — *Psychiatry Hospital Discharge Summaries* (`Service: PSYCHIATRY`, universo elegível $N_{\text{pool}} = 7.131$ de $5.279$ pacientes únicos; coorte congelada $N = 500$ de $486$ pacientes; referência clínica $n = 50$ / $n = 37$ pareados)

---

## 📂 1. Estrutura do Repositório (Entregas Públicas)

```text
├── artigo/                          # Entrega 1: Artigo científico em LaTeX (padrão SBC) e PDF compilado
├── apresentacao/                    # Entrega 2: Apresentação (.pptx) e gráficos gerados
├── notebooks/                       # Entrega 3: Notebook Google Colab (execução reproduzível em GPU)
│   └── colab_pipeline_execution_v5.ipynb
├── pipeline/                        # Entrega 4 (Código): Camadas 1–4, Parser v2, regras, LLM-as-a-Judge e escore S_doc
├── configs/                         # Configurações experimentais (matriz de 5 modelos, prompts e hiperparâmetros)
├── src/                             # Módulos de validação clínica, análise estatística (SAP) e concordância inter-avaliadores
├── scripts/                         # Scripts auxiliares (tabelas LaTeX, geração de figuras, consolidação de resultados)
├── tests/                           # Suíte de testes unitários automatizados
├── docs/                            # Especificação técnica do projeto (projeto.md)
├── data/                            # Instruções de obtenção do MIMIC-IV-Note (dados brutos ignorados via .gitignore)
├── pipeline_output/                 # Saídas locais de execução (textos clínicos ignorados via .gitignore; JSONs agregados preservados)
├── freeze_cohort.py                 # Congelamento imutável da coorte (N=500 / n=50) via SHA-256 e recalibração determinística
├── run_gpu_experiments.py           # Orquestrador dos experimentos em GPU (benchmark NF4/BF16, ablações, degradações e viés)
├── run_pipeline.py                  # Executor CLI da pipeline completa
└── test_pipeline.py                 # Teste ponta a ponta em modo 100% sintético
```

---

## 📌 2. Escopo da Pesquisa e Alinhamento Metodológico

Este projeto estabelece e avalia uma **arquitetura híbrida auditável em cinco estágios** (Etapa 0 e Camadas 1–4) que combina **regras determinísticas locais** e **modelos de linguagem de pesos abertos (*open-weights*) de 7B–8B parâmetros** para auditoria da qualidade documental de **Sumários de Alta Hospitalar de Psiquiatria** (*Psychiatric Hospital Discharge Summaries*).

* **Delimitação Epistêmica:** O estudo audita estritamente a **qualidade documental** (completude estrutural, clareza posológica e coerência lógica interna) e a **segurança documental na transição** (reconciliação medicamentosa e presença de sinais de alarme), sem mensurar a qualidade substantiva das condutas clínicas ou desfechos clínicos diretos.
* **Foco 100% Psiquiatria:** A coorte principal ($N = 500$ sumários de $486$ pacientes únicos, estratificada em quartis $E_1\text{--}E_4$) e a subamostra clínica ($n = 50$ avaliadas pelo Psiquiatra 1 e $n = 37$ pareadas em duplo-cego pelos Psiquiatras 1 e 2) são compostas exclusivamente por sumários do serviço de **Psiquiatria (`PSYCHIATRY`)** do MIMIC-IV-Note v2.2 (cuja extensão mediana é 32,9% superior à da clínica geral).
* **Conformidade Regulatória (DUA / LGPD / HIPAA):** Todo o processamento de dados brutos, o Parser v2 e as regras determinísticas operam estritamente em **CPU local**, enquanto a inferência generativa (Camada 3) ocorre em ambiente GPU controlado (`NVIDIA L4`, quantização NF4 4-bit e piloto BF16, temperatura $T = 0{,}0$), sem envio de textos clínicos a APIs comerciais externas.

---

## 🏗️ 3. Arquitetura do Pipeline Híbrido (5 Estágios + Validação)

```text
====================================================================================================
              PIPELINE HÍBRIDO DE AUDITORIA DOCUMENTAL EM SUMÁRIOS DE ALTA DE PSIQUIATRIA
====================================================================================================

 [ETAPA 0: Reconciliação do Corpus, Estratificação e Perturbação Sintética]
   │  • Filtro dedicado ao serviço PSYCHIATRY (N_pool = 7.131 sumários válidos; seed = 42)
   │  • Coorte congelada via SHA-256 (N = 500; 486 pacientes) + painel duplo-cego (n = 50 / n = 37)
   │  • Ponderação por Probabilidade Inversa (IPW) + Bootstrap BCa agrupado por paciente (5.000 réplicas)
   │  • Degradação sintética pareada (Mod. A: posologia; Mod. B: omissão; Mod. C: ISMP;
   │    Mod. D: contradição explícita BHC vs. alta + 3 bypasses semânticos D1–D3)
   ▼
 [CAMADA 1: Parser Estrutural v2 Baseado em Âncoras MIMIC-IV (CPU Local)]
   │  • Segmentação por 20 âncoras canônicas e 13 terminadores (impede truncamento do BHC)
   │  • Tratamento de artefatos de desidentificação HIPAA ('___rief Hospital Course:')
   │  • Classificação explícita: DOCUMENTED, ABSENT, ANONYMIZED_PLACEHOLDER ('___') e NOT_APPLICABLE
   │  • Consolidação de prescrições multi-linha ('1. Drug... / Sig: / Disp:')
   │  • Extração de MSE, Past Psychiatric History (PPH), sinais de alarme e restrições funcionais
   ▼
 [CAMADA 2: Auditoria Determinística e Ficha de Fatos Determinística (CPU Local)]
   │  • Cobertura estrutural obrigatória M (8 seções; excluindo marcadores anonimizados do denominador)
   │  • Integridade posológica multi-linha (5 campos obrigatórios) e conflitos com alergias (-40 pts)
   │  • Auditoria contextual de siglas proibidas ISMP / Joint Commission ("Do Not Use")
   │  • Triagem determinística de contradições inter-seções (regras + similaridade cosseno TF)
   │  • Geração da Ficha de Fatos Determinística (versão completa para 8k / compacta para 2k)
   ▼
 [CAMADA 3: LLM-as-a-Judge com Scaffolding e Ancoragem Literal (GPU L4 · T = 0,0)]
   │  • 3 Modelos Gerais (8k): Qwen-2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Meta-Llama-3.1-8B-Instruct
   │  • 1 Biomédico Nova Geração (8k): Llama3-OpenBioLLM-8B (full_8k)
   │  • 1 Biomédico Clássico (2k): BioMistral-7B via Dual-Pass Split (2 passes de 450 tok de saída)
   │  • Prompt clínico único em inglês (v3.0_pdqi9_psych_scaffold) + Ficha de Fatos da Camada 2
   │  • Validação JSON em 3 níveis (native_valid -> repaired -> unrecoverable; zero fallback mock)
   │  • Verificação de citações literais obrigatórias via SequenceMatcher (>= 0,85) + polaridade
   ▼
 [CAMADA 4: Escore Composto S_doc, Trava Não-Compensatória e Exportação SBC]
   │  • Fusão algébrica das Camadas 2 e 3 no índice experimental S_doc (0 a 100; chave legada cq_ds)
   │  • Trava não-compensatória de segurança clínica (rebaixamento compulsório ao Nível III < 70,0)
   │  • Classificação operacional em Níveis I a IV + análise de sensibilidade (13 vetores de pesos)
   ▼
 [VALIDAÇÃO CLÍNICA & AUDITORIA DE VIÉS: Duplo-Cego, Ablações e MedJUDGE]
   │  • Concordância cega contra 2 médicos psiquiatras (n = 37 pareados; n = 50 no P1): QWK, ICC(2,1), ρ, MAE
   │  • Ablação arquitetural em 4 vias + ablação cruzada de entrada (full_8k vs. segmented_payload vs. dual_pass)
   │  • Auditoria de viés de extensão MedJUDGE (equivalência TOST ±3,0 pts e correlação parcial)
====================================================================================================
```

---

## 📊 4. Síntese dos Principais Resultados Experimentais

* **Caracterização Determinística (Camadas 1–2):** Na coorte $N = 500$, a cobertura estrutural obrigatória ($\mathcal{M}$) atingiu **95,74%** e a integridade posológica estrita alcançou **86,6%** ($2.854/3.294$ prescrições). O escore determinístico isolado das Camadas 1–2 apresentou o menor erro absoluto frente à referência clínica ($\text{MAE} = 0{,}44$ vs. $\ge 0{,}67$ nos LLMs ativos), melhor associação ordinal contínua ($\rho = 0{,}299$ em $n=37$; $\rho = 0{,}381$, $p = 0{,}006$ em $n=50$) e ausência de viés de extensão ($\rho_{\text{parcial}} = 0{,}154$, $p = 0{,}370$).
* **Benchmark dos Modelos Open-Weights ($N = 500$, NF4):** O **Qwen-2.5-7B-Instruct** liderou em adesão sintática JSON (**98,8%**) e ancoragem literal macro (**83,9%**), atuando de forma complementar na desambiguação de negações e extração de citações literais. Os modelos biomédicos testados falharam em sintaxe (**BioMistral-7B**: 0,0% JSON válido) ou calibração (**Llama3-OpenBioLLM-8B**: 11,7% de ancoragem, severo efeito teto e 41,7% de acionamento de trava).
* **Ablações e Limites Operacionais:** Os experimentos refutaram a estratégia `dual_pass_split` sob janela de 2.048 tokens (colapso por truncamento de saída e falha sintática nativa, mesmo em BF16), revelaram viés negativo de extensão em juízes LLM ativos (Mistral, OpenBioLLM e Subcomitê) e demonstraram que, na métrica primária contínua arredondada, os intervalos de confiança de 95% do QWK incluíram zero para todos os sistemas.
* **Posicionamento Recomendado:** No estágio atual, sem ajuste fino supervisionado sobre consenso clínico adjudicado, o pipeline deve ser empregado como **ferramenta de apoio à triagem documental condicionado à revisão humana**, e não como avaliador clínico autônomo.

---

## 🔒 5. Governança de Dados PhysioNet e Reprodutibilidade

Em estrita conformidade com o **Data Use Agreement (DUA)** do PhysioNet para o MIMIC-IV-Note:

1. **Bloqueio de Versionamento (`.gitignore`):** Dados brutos (`discharge.csv.gz`), bases locais SQLite, arquivos `.parquet` e planilhas contendo textos clínicos não são versionados no repositório público.
2. **Modo Mock 100% Sintético:** [`pipeline/synthetic_fixtures.py`](pipeline/synthetic_fixtures.py) disponibiliza vinhetas e sumários psiquiátricos fictícios (`SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES`) para execução de testes unitários e integração contínua.
3. **Sem Fallback Silencioso para Mock:** Erros de inferência ou sintaxe em backends reais (`transformers` / `ollama`) são registrados explicitamente em três níveis (`INFERENCE_ERROR`), sem mascaramento por respostas simuladas (`allow_mock_fallback=False` por padrão).
4. **Imutabilidade da Coorte e Rastreabilidade:** Os hashes SHA-256 das coortes congeladas ($N = 500$ e $n = 50$), a semente aleatória (`seed=42`), o prompt `v3.0_pdqi9_psych_scaffold` e os JSONs agregados (100% livres de texto clínico, onde $S_{\text{doc}}$ aparece sob a chave legada `cq_ds`) garantem reprodutibilidade integral.

---

## 🤖 6. Matriz Experimental dos 5 Modelos Open-Weights

A pipeline compara cinco modelos open-weights de três famílias arquiteturais ([`configs/experiment_config.yaml`](configs/experiment_config.yaml)):

| Grupo Experimental | Modelo | Identificador Hugging Face | Janela (Op.) | Estratégia de Entrada |
|---|---|---|:---:|---|
| **Geral (8k)** | **Qwen 2.5 7B** | `Qwen/Qwen2.5-7B-Instruct` | 128k (8.192) | `full_8k` + Ficha Camada 2 |
| **Geral (8k)** | **Mistral 7B v0.3** | `mistralai/Mistral-7B-Instruct-v0.3` | 32k (8.192) | `full_8k` (5.600 tok) + Ficha Camada 2 |
| **Geral (8k)** | **LLaMA 3.1 8B** | `meta-llama/Meta-Llama-3.1-8B-Instruct` | 128k (8.192) | `full_8k` + Ficha Camada 2 |
| **Biomédico Clássico (2k)** | **BioMistral 7B** | `BioMistral/BioMistral-7B` | **2.048** | `dual_pass_split` (2 passes de 450 tok) |
| **Biomédico Nova Geração (8k)** | **Llama3-OpenBioLLM-8B** | `aaditya/Llama3-OpenBioLLM-8B` | **8.192** | `full_8k` + Ficha Camada 2 |

---

## 🚀 7. Comandos Rápidos

* **Executar toda a suíte de testes unitários:**
  ```cmd
  py -3.12 -m unittest discover -s tests -p "test_*.py" -v
  ```
* **Executar teste ponta a ponta da pipeline em modo sintético:**
  ```cmd
  py -3.12 test_pipeline.py
  ```
* **Recalibrar métricas determinísticas da coorte congelada sem alterar os `note_id`s:**
  ```cmd
  py -3.12 freeze_cohort.py --recalibrate_only
  ```
* **Orquestrar execução em lote (com seleção automática de `full_8k` / `dual_pass_split`):**
  ```cmd
  py -3.12 run_pipeline.py --sample_size 50 --model qwen25_7b --input_representation auto
  ```