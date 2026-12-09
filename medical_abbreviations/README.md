# Bases de Dados de Siglas e Abreviações Médicas

Este diretório contém duas das principais coleções abertas de abreviações e siglas clínicas e biomédicas, preparadas e descompactadas para uso em tarefas de PLN (Processamento de Linguagem Natural), desambiguação contextual e enriquecimento de LLMs.

---

## Estrutura do Diretório

```
medical_abbreviations/
│
├── README.md                                          <- Este arquivo de documentação
│
├── meta_inventory/                                    <- 1. Medical Abbreviation and Acronym Meta-Inventory
│   ├── clinical-abbreviations-v1.0.2.zip             <- Arquivo compactado oficial (Zenodo / GitHub Release v1.0.2)
│   ├── LICENSE.txt                                   <- Licença Apache 2.0
│   ├── README.md                                     <- Documentação original do Meta-Inventory
│   ├── metainventory/
│   │   ├── Metainventory_Version1.0.0.csv            <- Base consolidada (405.543 registros, 104.057 siglas únicas)
│   │   ├── README.md
│   │   └── auxiliary/                                <- Dicionários de dados e arquivos de suporte
│   ├── sources/                                      <- Dados brutos dos 8 inventários integrados:
│   │   ├── 1-umls/                                   <- LRABR do Unified Medical Language System
│   │   ├── 2-adam/                                   <- Base ADAM (Another Database of Abbreviations in MEDLINE)
│   │   ├── 3-berman/                                 <- Base Berman (Patologia)
│   │   ├── 4-vanderbilt/                             <- Inventários de Vanderbilt (DS e CV)
│   │   ├── 5-wikipedia/                              <- Lista de abreviações médicas da Wikipédia
│   │   ├── 6-stetson/                                <- Base Stetson et al.
│   │   └── 7-columbia/                               <- Base Columbia University
│   └── code/                                         <- Scripts e notebooks de pré-processamento e controle de qualidade
│
└── CARD/                                             <- 2. CARD (Clinical Abbreviation Recognition and Disambiguation)
    ├── CARD_dataset_tools.zip                        <- Pacote compactado oficial da UTHealth SBMI
    └── CARD_dataset_tools/                           <- Conteúdo extraído:
        ├── 12000_pathology_abbreviations.txt         <- 12.130 abreviações de patologia (Berman JJ)
        ├── adam_database.txt                         <- Base ADAM (57.865 entradas)
        ├── LRABR.txt                                 <- Base LRABR extraída do UMLS (46.563 entradas)
        ├── sense_distribution_448.txt                <- 448 abreviações com distribuição de frequência por sentido
        ├── VABBR_CV_beta.txt                         <- Inventário de sentidos de consultas ambulatoriais (Clinic Visits)
        ├── VABBR_DS_beta.txt                         <- Inventário de sentidos de sumários de alta (Discharge Summaries)
        ├── AbbreviationDetection_v1.1_beta.jar-02-19.zip  <- Módulo de reconhecimento/detecção em Java
        ├── SenseDetection_v1.0_beta.zip              <- Módulo de detecção de sentidos em Java
        └── disambiguation.zip                        <- Módulo de desambiguação contextual e wrapper MetaMap
```

---

## 1. Medical Abbreviation and Acronym Meta-Inventory

* **Autores:** Lisa V. Grossman et al. (Columbia University, Department of Biomedical Informatics).
* **Publicação:** *Scientific Data* (2021) — [PMC8172575](https://pmc.ncbi.nlm.nih.gov/articles/PMC8172575/).
* **Repositório oficial:** [GitHub lisavirginia/clinical-abbreviations](https://github.com/lisavirginia/clinical-abbreviations).
* **Arquivo Zenodo:** [Zenodo Record 4567594 / 4266962](https://zenodo.org/records/4567594).
* **Licença:** Apache 2.0.

### Métricas:
* **104.057** abreviações curtas únicas (`SF`).
* **179.015** pares distintos de `(SF, Sentido Normalizado)`.
* **405.543** mapeamentos no arquivo consolidado `Metainventory_Version1.0.0.csv`.

### Formato do arquivo consolidado (`metainventory/Metainventory_Version1.0.0.csv`):
Delimitado por barra vertical (`|`):
* `GroupID`: Identificador do agrupamento de sentidos semelhantes.
* `RecordID`: Identificador único do registro.
* `SF`: Short Form (a abreviação / sigla).
* `SFUI`: Identificador único da Short Form.
* `NormSF`: Short Form normalizada (minúsculas, pontuação limpa).
* `LF`: Long Form (o significado / expansão por extenso).
* `LFUI`: Identificador único da Long Form.
* `NormLF`: Long Form normalizada.
* `Source`: Base de origem (UMLS, ADAM, Berman, Vanderbilt, Wikipedia, Stetson, Columbia).
* `Modified`: Indicador de modificação/curadoria humana.

---

## 2. CARD – Clinical Abbreviation Recognition and Disambiguation

* **Autores:** Yonghui Wu, Jun Xu, Joshua C. Denny, S. Trent Rosenbloom, Hua Xu (UTHealth Houston School of Biomedical Informatics & Vanderbilt University).
* **Publicação:** *Journal of the American Medical Informatics Association (JAMIA)*, 2017 — [PMC7651947](https://pmc.ncbi.nlm.nih.gov/articles/PMC7651947/).
* **Origem:** UTHealth Houston CCB / Google Drive Repository oficial (`0B_WIBY5A024WQWtWOU5ER3lQeVk`).

### Componentes Principais:
1. **Inventários de Frequência e Sentidos Clínicos:**
   - `VABBR_DS_beta.txt`: Inventário de sentidos derivados de notas de alta hospitalar (Discharge Summaries), contendo `abbreviation`, `sense`, `variation`, `CUI` (UMLS) e `frequency` (probabilidade a priori do sentido).
   - `VABBR_CV_beta.txt`: Inventário de sentidos derivados de notas ambulatoriais (Clinic Visits), também com probabilidades empíricas.
   - `sense_distribution_448.txt`: Distribuição de sentidos de 448 abreviações frequentes em notas de admissão.
2. **Bases Lexicais Integradas:**
   - `LRABR.txt`: Mapeamentos de siglas do UMLS.
   - `adam_database.txt`: Siglas médicas da base ADAM.
   - `12000_pathology_abbreviations.txt`: Dicionário especializado de patologia.
3. **Módulos de Processamento (Java):**
   - Reconhecimento de abreviações via aprendizado de máquina.
   - Detecção de sentidos por clustering semi-supervisionado.
   - Desambiguação de sentido (WSD) com base em perfis de contexto e vetor espaço-vetorial, além de wrapper para integração com MetaMap.

---

## Exemplos Rápidos de Uso em Python

### Carregando e consultando o Meta-Inventory:
```python
import pandas as pd

# Carregar o arquivo do Meta-Inventory (delimitador '|')
df_meta = pd.read_csv(
    r"medical_abbreviations/meta_inventory/metainventory/Metainventory_Version1.0.0.csv",
    sep="|",
    dtype=str
)

# Buscar significados de uma sigla específica (ex: 'CAD')
cad_senses = df_meta[df_meta["NormSF"] == "cad"][["SF", "LF", "Source"]].drop_duplicates()
print(cad_senses)
```

### Carregando um inventário de probabilidades do CARD:
```python
import pandas as pd

# Carregar o inventário de sumários de alta do CARD (delimitador tabulação)
df_card_ds = pd.read_csv(
    r"medical_abbreviations/CARD/CARD_dataset_tools/VABBR_DS_beta.txt",
    sep="\t"
)

# Filtrar sentidos e probabilidades para uma abreviação (ex: 'pt')
pt_senses = df_card_ds[df_card_ds["abbreviation"] == "pt"]
print(pt_senses[["sense", "CUI", "frequency"]])
```
