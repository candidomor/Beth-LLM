"""
scripts/notas_estudo_parte1_v3.py
Guia detalhado de estudo, conceitos técnicos/estatísticos e defesa para banca,
inserido nas Notas do Apresentador de cada um dos 17 slides da Parte 1
(Apresentacao_Final_Modelos_de_Linguagem_e_Generativos_Candido_Moreira_v3.pptx).

Uso privado do autor (não enviado aos professores): combina explicação didática
dos conceitos de ML/NLP/estatística e arquitetura do projeto com analogias clínicas,
roteiro modular de fala e respostas prontas para perguntas exigentes da banca.
"""

SLIDE_NOTES_V3: dict[int, str] = {
    1: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 1 (CAPA)
====================================================================

1. O QUE ESTE SLIDE ESTABELECE (POSICIONAMENTO INICIAL)
• Já no título você faz três demarcações técnicas inteligentes que te protegem a apresentação inteira:
  (1) "Auditoria Documental" (e NÃO "avaliação da qualidade assistencial" — você já delimita o escopo epistêmico desde o primeiro segundo!);
  (2) "MIMIC-IV-Note v2.2" (base real, pública sob credenciamento ético/CITI, padrão mundial em Informática Médica);
  (3) "Regras Determinísticas e LLMs de Pesos Abertos" (arquitetura híbrida neuro-simbólica local, respeitando privacidade clínica).

2. CONCEITOS-CHAVE DO TÍTULO PARA DOMINAR
• O que é o MIMIC-IV-Note v2.2?
  - Base de notas clínicas desidentificadas do Beth Israel Deaconess Medical Center (BIDMC, Boston/EUA), mantida pelo MIT Lab for Computational Physiology no PhysioNet (~331,8 mil sumários de alta + laudos radiológicos).
  - Para acessar, exige treinamento ético CITI e assinatura do Data Use Agreement (DUA).
• Por que dizer "LLMs de Pesos Abertos" (open-weights) em vez de "open-source"?
  - Precisão terminológica que professores de computação ADORAM: um modelo "open-source" de verdade libera código, pesos E dados de treinamento. Modelos como Qwen-2.5, Mistral e BioMistral têm pesos sob licença Apache 2.0, enquanto LLaMA-3.1 e OpenBioLLM usam licenças comunitárias próprias (Llama 3 / 3.1) e não liberam o dataset de treino. Logo, o termo cientificamente mais rigoroso é "modelos de pesos abertos (open-weights)"!
• Repositório GitHub & QR Code (github.com/candidomor/Beth-LLM):
  - Contém código, prompts, schemas, hashes SHA-256 e resultados agregados — ZERO texto clínico individual do MIMIC-IV (100% conformidade DUA).

3. COMO MODULAR SUA FALA (ABERTURA SEGURA ~35 s)
• Cumprimente os professores (Profª. Marina e Prof. Rogério) e colegas.
• Diga em uma frase direta o que o projeto resolve: "Este trabalho investiga como combinar regras determinísticas auditáveis e modelos de linguagem de pesos abertos para auditar a qualidade documental de sumários de alta psiquiátrica no MIMIC-IV, sem enviar nenhum dado clínico para APIs comerciais externas."
• Mencione que o código e o pacote reprodutível estão acessíveis pelo QR Code / GitHub.

4. PERGUNTA PROVÁVEL DA BANCA (LOGO NA ABERTURA OU NO FINAL)
• P: "Qual foi o papel de ferramentas de IA generativa na construção do projeto?"
• R: "Com total transparência (declarada também no artigo SBC): ferramentas de IA auxiliaram na implementação em Python, diagramação LaTeX/TikZ e organização editorial; porém toda a concepção científica, definição clínica, auditoria direta dos artigos originais nos PDFs locais, execução dos experimentos em GPU, análise estatística e avaliação clínica cega foram conduzidas integralmente pelos autores — sem nunca enviar texto bruto do MIMIC-IV a APIs externas."
""",

    2: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 2 (ARTEFATOS — v1)
====================================================================

[AVISO RÁPIDO PARA VOCÊ ANTES DE APRESENTAR: note que o Slide 2 e o Slide 3 têm o mesmo título e quase a mesma lista — no Slide 2 aparece o 5º item "Escore Composto de Qualidade Documental" na coluna direita e no Slide 3 ele não aparece. Se não for efeito de transição proposital, vale escolher manter apenas um deles na sua versão final!]

1. O QUE ESTE SLIDE PROVA (VISÃO DE ENTREGA)
• Mostra que o projeto foi muito além do mínimo acadêmico exigido pela disciplina: além dos 4 artefatos previstos (Artigo SBC, Notebook Colab, GitHub, Apresentação), você construiu uma infraestrutura real de pesquisa e auditoria (4 painéis operacionais + o escore composto S_doc).

2. CONCEITOS DE ENGENHARIA PARA EXPLICAR COM SEGURANÇA
• Por que os artefatos adicionais estão marcados como "(.gitignore)"?
  - No Git, o arquivo .gitignore lista pastas e arquivos que existem na sua máquina local, mas são BLOQUEADOS de subir para o GitHub público.
  - Por que colocamos os painéis locais e bases no .gitignore? Por TRÊS razões de boa prática de engenharia e governança:
    (1) Conformidade DUA PhysioNet: o Explorador MIMIC-IV usa um banco SQLite local indexado a partir dos CSVs brutos (discharge.csv.gz) — proibido de subir em repositório público!
    (2) Direitos autorais: o Painel de Bibliografia armazena 62 PDFs completos de periódicos (JAMA, JMIR, Annals, etc.) para auditoria offline — também não podem ser redistribuídos em Git público.
    (3) Segurança de credenciais e arquitetura: o Painel de Auditoria Psiquiátrica foi implantado em produção privada no Google Cloud Run com login individual para os psiquiatras (sem expor notas do MIMIC publicamente).
• O que é o "Escore Composto de Qualidade Documental" (S_doc)?
  - É o índice experimental de 0 a 100 (Camada 4) que funde métricas determinísticas (Camada 2) com o julgamento estruturado do LLM (Camada 3), acrescido de uma trava não-compensatória de segurança — você o detalhará nos Slides 15 e 16!

3. COMO MODULAR SUA FALA
• Passe rápido (~30–40 s): "À esquerda estão os quatro entregáveis formais da disciplina — artigo SBC em LaTeX, notebook executável no Colab, repositório GitHub e esta apresentação. À direita, as ferramentas adicionais que construímos localmente — protegidas por .gitignore por questões de DUA PhysioNet e direitos autorais — para explorar a base, auditar a literatura offline e coletar a avaliação duplo-cega dos psiquiatras no Google Cloud Run."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Se esses módulos estão no .gitignore, o projeto continua reprodutível para outro pesquisador?"
• R: "Sim! Tudo o que é necessário para reproduzir integralmente os experimentos científicos está público no GitHub: o código do pipeline (Camadas 1 a 4), o congelamento da coorte (seed=42 e hashes SHA-256), o prompt v3.0, os notebooks de GPU e os JSONs agregados. O pesquisador que tiver credencial CITI/PhysioNet só precisa apontar o arquivo oficial discharge.csv.gz e rodar."
""",

    3: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 3 (ARTEFATOS — v2)
====================================================================

[AVISO RÁPIDO: este slide é a versão enxuta do Slide 2, sem o item "Escore Composto de Qualidade Documental". Se você mantiver apenas este slide (removendo o Slide 2), a separação entre "entregáveis formais" e "ferramentas/painéis de apoio" fica ainda mais limpa e sem redundância!]

1. O QUE ESTE SLIDE PROVA (ARQUITETURA DE ENGENHARIA DO PROJETO)
• Evidencia a separação rigorosa entre:
  - Camada Pública e Reprodutível (Previstos): Artigo LaTeX SBC + Notebook Colab + GitHub + Apresentação.
  - Camada Privada / Operacional (.gitignore): ferramentas locais e em nuvem privada criadas para dar lastro empírico ao estudo sem jamais vazar dados clínicos protegidos pelo DUA.

2. PAPEL DE CADA ARTEFATO ADICIONAL NO PROJETO
• Painel — Bibliografia Científica: organiza 83 artigos (62 com PDF offline) usados na revisão do estado da arte (mostrado no Slide 5).
• Explorador MIMIC-IV: interface sobre SQLite local para inspecionar especialidades, extensões textuais e tokenização antes de fechar o recorte em Psiquiatria (mostrado no Slide 4).
• Painel de Auditoria Psiquiátrica (Google Cloud Run): aplicação web containerizada em Docker com login individual, onde os dois psiquiatras avaliaram os sumários sob duplo cegamento (sem ver estratos nem notas de IA).
• Painel de Consolidação de Auditoria (Gestor e Médico): consolida escores, travas e divergências entre avaliadores humanos e modelos.

3. COMO MODULAR SUA FALA
• Use este slide como "trampolim" para os próximos dois slides visuais: "Para ilustrar concretamente essa infraestrutura de apoio que construímos por trás do artigo, vou mostrar rapidamente duas telas: o Explorador local do MIMIC-IV e o nosso Portal de Bibliografia Científica."

4. PERGUNTA PROVÁVEIS DA BANCA & RESPOSTAS
• P: "Por que vocês usaram Google Cloud Run para o painel dos psiquiatras?"
• R: "Porque precisávamos que dois psiquiatras independentes acessassem a mesma fila cega de sumários com autenticação individual, registro automático de tempo de leitura por nota (mediana 643 s e 1.272 s), bloqueio de vazamento de estratos e persistência segura das respostas — tudo sem exigir que os médicos instalassem Python ou ambiente local."
""",

    4: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 4 (EXPLORADOR MIMIC-IV)
====================================================================

1. O QUE ESTE SLIDE PROVA (RIGOR NA ANÁLISE EXPLORATÓRIA)
• Prova que a escolha do recorte em Psiquiatria e da janela de 8k tokens NÃO foi arbitrária: antes de modelar qualquer coisa, você indexou localmente o MIMIC-IV-Note em SQLite e mediu o perfil real de especialidades, extensão textual e tokenização!

2. CONCEITOS E NÚMEROS VISÍVEIS NA TELA (PARA APONTAR COM SEGURANÇA)
• Banco SQLite local indexado a partir de discharge.csv.gz e radiology.csv.gz:
  - SQLite é um banco de dados relacional em arquivo local único — rápido, portável e 100% offline (zero envio de texto à nuvem, respeitando DUA!).
• Os 5 cartões de KPI no topo da tela:
  1. 7.131 Sumários de Psiquiatria (média 2.099 palavras; 500 auditados na coorte congelada) — nosso foco!
  2. 6.000 Sumários de Alta (amostra geral estratificada, média 1.601 palavras / mediana 1.495) — grupo de comparação que provou que Psiquiatria é 32,9% mais extensa!
  3. 18.000 Laudos Radiológicos (média de apenas 168 palavras!) — mostra o contraste brutal entre auditar um laudo curto de radiologia vs. um sumário narrativo complexo de psiquiatria!
  4. 2.190 Internações Conectadas (via hadm_id): liga laudos de imagem ao sumário de alta da mesma internação (no MIMIC-IV, subject_id = paciente; hadm_id = internação específica).
  5. Análise de Tokens em 6 modelos/tokenizadores (LLaMA-2/3, GPT-4, Clinical-T5, UL2, BERT): permitiu ver cedo que modelos clássicos de 512 tokens (BERT/Clinical-T5) ou 2k tokens estourariam quase 100% das notas psiquiátricas!
• Gráfico inferior direito ("Distribuição por Especialidade"):
  - Mostra MEDICINE e SURGERY no topo e PSYCHIATRY como o 8º maior serviço do hospital (2,284% do corpus válido).

3. COMO MODULAR SUA FALA
• Aponte o contraste dos números: "Antes de escolher modelos, construímos este explorador local em SQLite sobre os arquivos oficiais do MIMIC-IV. Olhem o contraste: um laudo radiológico tem em média 168 palavras; a clínica geral tem ~1.600; já a Psiquiatria sobe para ~2.100 palavras — é o 8º maior serviço do hospital e um desafio muito mais severo de contexto longo."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Por que vocês escolheram Psiquiatria e não Clínica Médica (Medicine) ou Radiologia, que têm muito mais dados?"
• R: "Por três motivos combinados: (1) lacuna científica real — benchmarks de referência como o PDSQI-9 (Croxford et al., 2025) excluíram explicitamente Psiquiatria por sensibilidade/privacidade; (2) desafio técnico genuíno de NLP — sumários psiquiátricos são 32,9% mais longos que a clínica geral, ricos em narrativa psicopatológica e negações de risco; e (3) impacto clínico direto da transição pós-alta psiquiátrica (risco de suicídio, lítio, clozapina, abandono terapêutico)."
""",

    5: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 5 (PORTAL BIBLIOGRÁFICO)
====================================================================

1. O QUE ESTE SLIDE PROVA (FUNDAMENTAÇÃO CIENTÍFICA AUDITÁVEL)
• Mostra que o referencial teórico do artigo foi construído de forma estruturada e auditável, não com buscas soltas: 83 artigos catalogados e 62 PDFs completos baixados offline, organizados nos três eixos exatos do projeto.

2. DETALHES VISÍVEIS NA TELA PARA VALORIZAR
• Cabeçalho do "Beth LLM · Portal Unificado":
  - Mostra que um único servidor local (com o selo verde "Local · DUA") integra os 3 ambientes: Auditoria Documental (500 notas), Explorador MIMIC/CSVs (31,1k registros) e Bibliografia Científica (83 estudos).
• Os 3 eixos da biblioteca:
  1. MIMIC-IV-Note & Laudos Médicos (32 estudos): bases MIMIC-III/IV, PLN clínico e detecção de erros/inconsistências.
  2. Sumários de Alta & Tarefas Clínicas (34 estudos): transição de cuidados, PDQI-9, PDSQI-9, CareTransition-Audit, Williams (2025), Lu (2025).
  3. LLMs em Psiquiatria & Saúde Mental (17 estudos): modelos abertos em prontuários psiquiátricos, alucinação (Kim 2025), revisão em saúde mental (Jin 2025) e governança ética (FUTURE-AI, Lekadir 2025).
• Por que os "62 PDFs Prontos Offline" importam cientificamente?
  - Permitiu auditar os números originais diretamente nos PDFs primários (por exemplo, checar exatamente 73,5% = 36/49 no MedJUDGE, ICC 0,332 vs. 0,560 em Croxford, κ = 0,226 em Dasula), eliminando o risco de citações distorcidas ou alucinações bibliográficas!

3. COMO MODULAR SUA FALA
• Seja conciso (~20–30 s): "Em paralelo à exploração dos dados, organizamos neste portal local nossa revisão de literatura: 83 artigos catalogados, com 62 PDFs baixados offline para auditoria direta dos resultados originais nos três eixos do trabalho — MIMIC-IV, sumários de alta e LLMs em psiquiatria."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Essa revisão foi uma revisão sistemática formal (tipo PRISMA) ou narrativa estruturada?"
• R: "Foi uma revisão dirigida e estruturada da literatura recente (com foco em 2024–2026 e referências clássicas como Forster 2003 e Stetson 2012), mantida em acervo auditável de 83 artigos / 62 PDFs locais para embasar a arquitetura, a rubrica e o confronto empírico do artigo — não reivindicamos formato PRISMA de revisão sistemática."
""",

    6: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 6 (MOTIVAÇÃO CLÍNICA)
====================================================================

1. O QUE ESTE SLIDE PROVA (O "POR QUÊ" CLÍNICO E REGULATÓRIO)
• Conecta três forças reais que tornam o problema relevante tanto para a Medicina quanto para a Computação:
  (1) Alto risco na transição pós-alta psiquiátrica;
  (2) Sobrecarga documentada das equipes hospitalares e altíssima taxa de inconsistências no próprio MIMIC-IV;
  (3) Barreira legal/ética (HIPAA/LGPD/DUA) que impede usar APIs fechadas e exige modelos de pesos abertos locais.

2. REFERÊNCIAS E CONCEITOS PARA CITAR COM AUTORIDADE
• Transição crítica pós-alta em Psiquiatria:
  - Período de maior risco de suicídio, recaída aguda, abandono medicamentoso e toxicidade por fármacos de janela terapêutica estreita (lítio, clozapina — agranulocitose, lamotrigina — Stevens-Johnson). Se o sumário de alta omite a dose/via ou mantém um fármaco suspenso na internação, o risco ao paciente é imediato.
• Forster et al. (2003, Annals of Internal Medicine):
  - Estudo clássico sobre segurança na alta hospitalar: 19% dos pacientes tiveram eventos adversos pós-alta, sendo 66% eventos medicamentosos e cerca de 30% evitáveis. (Esse dado fundamenta depois darmos 50% do peso do escore S_doc para Consistência D2 + Segurança Medicamentosa D3!)
• Williams et al. (2025, JAMA Internal Medicine):
  - 44% dos médicos hospitalistas relatam falta de tempo como barreira direta para a qualidade dos sumários de alta.
• Lu et al. (2025):
  - No próprio MIMIC-IV, detectaram 69,7% de admissões com candidatos a inconsistências internas no prontuário — sendo 43,2% especificamente relacionadas a medicações!
• Barreira regulatória (HIPAA nos EUA / LGPD no Brasil / DUA do PhysioNet):
  - Dados clínicos são dados pessoais sensíveis. Além de HIPAA e LGPD, o DUA do PhysioNet proíbe expressamente enviar notas do MIMIC-IV para APIs comerciais de LLMs de terceiros. Solução: rodar modelos open-weights localmente!

3. COMO MODULAR SUA FALA
• Fale com a autoridade natural de quem é médico: "Quem trabalha na ponta assistencial sabe que a alta psiquiátrica é um dos momentos mais vulneráveis do cuidado. A literatura quantifica isso: Forster mostrou 19% de eventos pós-alta — dois terços medicamentosos — e Lu et al., estudando o próprio MIMIC-IV, encontraram quase 70% de candidatos a inconsistências internas. Como não podemos enviar prontuários para APIs comerciais fechadas por força de HIPAA, LGPD e do DUA do PhysioNet, precisamos investigar até onde vão modelos de pesos abertos rodando localmente."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Hoje existem APIs comerciais 'HIPAA-compliant' (como Azure OpenAI com BAA ou Google Cloud Vertex AI). Por que não usar um modelo de fronteira via nuvem corporativa?"
• R: "Por dois motivos práticos: primeiro, para o MIMIC-IV especificamente, o DUA do PhysioNet veda enviar registros a serviços externos de LLM de terceiros; segundo, pensando no cenário brasileiro (SUS e hospitais públicos/filantrópicos sob LGPD e restrição orçamentária), modelos open-weights compactos rodando em infraestrutura local garantem soberania de dados, previsibilidade de custo sem cobrança por token e auditabilidade de versão (checkpoints congelados)."
""",

    7: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 7 (ESCOPO E LIMITES)
====================================================================

1. O QUE ESTE SLIDE PROVA (DELIMITAÇÃO EPISTÊMICA — SEU ESCUDO!)
• Separa de maneira cirúrgica três coisas que muita gente mistura em IA médica — e que bancas exigentes costumam cobrar pesado:
  - Plano 1 — Qualidade Documental -> SIM (alvo principal): o texto está completo, a posologia tem os 5 campos, há coerência lógica interna?
  - Plano 2 — Segurança na Transição -> PARCIAL: verifica reconciliação medicamentosa no texto e sinais de alarme, mas "parcial" porque depende exclusivamente do que foi registrado no sumário.
  - Plano 3 — Qualidade do Cuidado -> NÃO (fora do escopo): o sistema NÃO julga se o médico conduziu bem ou mal a internação!

2. CONCEITO EPISTÊMICO CHAVE PARA DOMINAR
• Assimetria Contextual (Hegselmann et al., 2024):
  - O sumário de alta é uma SÍNTESE produzida no fim da internação, e não o prontuário eletrônico completo (que inclui evoluções diárias, exames laboratoriais, notas de enfermagem, interconsultas).
  - Portanto, um médico pode ter prestado um atendimento clínico excelente e, por sobrecarga de tempo, redigido um sumário incompleto; inversamente, um sumário impecavelmente redigido não garante por si só que a conduta clínica foi ótima.
  - Reconhecer esse limite desde a Introdução blinda seu trabalho contra acusações de exagero ou "overclaiming"!

3. COMO MODULAR SUA FALA
• Aponte diretamente a coluna "ESCOPO DO TRABALHO" (Sim / Parcial / Não): "Antes de entrar na literatura de LLMs, faço questão de uma delimitação metodológica rigorosa: nosso pipeline audita qualidade documental (SIM) e elementos textuais de segurança na transição (PARCIAL), mas NÃO avalia qualidade do cuidado clínico (NÃO), porque o sumário isolado não contém as evoluções diárias do prontuário."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Se vocês não avaliam se a conduta clínica foi correta, qual o impacto prático real do trabalho?"
• R: "A transição de cuidado depende diretamente da qualidade do documento que acompanha o paciente para o CAPS, ambulatório ou médico assistente. Mesmo quando a conduta intra-hospitalar foi perfeita, omitir dose/via, usar sigla ambígua proibida pela ISMP ou manter na lista de alta um psicofármaco suspenso por toxicidade pode causar dano grave evitável pós-alta. Auditar o documento é a primeira linha de segurança na transição."
""",

    8: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 8 (LACUNA CIENTÍFICA)
====================================================================

1. O QUE ESTE SLIDE PROVA (ESTADO DA ARTE 2025–2026 & LACUNA-ALVO)
• Mostra que cada peça do seu pipeline (testes de viés, validação dupla por psiquiatras, ancoragem literal, recorte em psiquiatria e comparação honesta com ICL) foi projetada para responder diretamente às lacunas abertas na literatura mais recente de LLM-as-a-Judge em saúde!

2. EXPLICAÇÃO DE CADA REFERÊNCIA NA TABELA (COMO LIGAR AO SEU PROJETO)
• O que é "LLM-as-a-Judge"?
  - Paradigma em que usamos um LLM como avaliador automatizado de textos segundo critérios estruturados (rubrica/checklist), em vez de apenas gerar texto.
• Li et al. (2026) — MedJUDGE:
  - Revisão de 49 estudos de LLM-as-a-Judge em saúde: 73,5% (36/49) NÃO fizeram testes de viés (ex.: viés de extensão/posição) e 26,5% (13/49) NÃO tinham validação humana!
  - Como seu projeto responde: você implementou auditoria de viés de extensão em 2 eixos (TOST + correlação parcial) E validação duplo-cega com 2 psiquiatras!
• Jin et al. (2025, JMIR):
  - Revisão focada em saúde mental: destaca falta de corpora clínicos anotados, restrições severas de privacidade e riscos de acurácia quando LLMs operam isolados em psiquiatria.
• Kim et al. (2025, JMIR):
  - Mediram 13,4% (inglês) a 30,2% (outro idioma) de alucinações em modelos 7B aplicados a notas psiquiátricas sem salvaguardas determinísticas!
  - Como seu projeto responde: você acoplou Ficha de Fatos determinística + verificação obrigatória de citação literal (SequenceMatcher >= 0,85) + checagem de polaridade!
• Croxford et al. (2025 — PDSQI-9):
  - Criaram uma excelente rubrica para resumos de IA, MAS excluíram notas psiquiátricas por privacidade! Além disso, mediram que o Llama-3.1-8B em zero-shot obteve apenas ICC = 0,332, subindo para 0,560 somente após fine-tuning supervisionado (QLoRA + DPO).
  - Por que essa citação é ouro na sua apresentação: ela já prepara a banca para entender (na Parte 2!) por que modelos 7B–8B em aprendizado em contexto (ICL) sem QLoRA+DPO têm concordância clínica limitada!
• Dasula et al. (2026 — CareTransition-Audit) e Grolleau et al. (2026 — MedFactEval):
  - CareTransition-Audit (no MIMIC-IV, n = 50, clínica geral, só 1 médico): Qwen-2.5-7B obteve kappa = 0,226.
  - MedFactEval: atingiu kappa = 0,75–0,81, MAS usando 10 modelos de fronteira proprietários/gigantes avaliando apenas 3 fatos BINÁRIOS (Sim/Não) já pré-extraídos — tarefa muito mais simples que pontuar escalas ordinais (1–5) em notas psiquiátricas inteiras!

3. COMO MODULAR SUA FALA
• Percorra a tabela como uma escada lógica que converge para o seu desenho: "A literatura de 2025–2026 expõe uma lacuna muito clara: o MedJUDGE mostra falta de testes de viés e validação humana; Kim mostra até 30% de alucinações em 7B na psiquiatria; Croxford excluiu psiquiatria e mostrou zero-shot fraco (ICC 0,332); e no MIMIC-IV, Dasula ficou em kappa 0,226 com Qwen 7B. Nosso trabalho ataca exatamente essa interseção: psiquiatria + modelos abertos locais + regras determinísticas + citações auditáveis + testes de viés + dois psiquiatras em duplo cego."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Se Croxford (2025) já mostrou que QLoRA+DPO melhora o LLaMA-3.1-8B de 0,332 para 0,560, por que vocês trabalharam com In-Context Learning (ICL) e scaffolding em vez de já fazer fine-tuning?"
• R: "Porque em Psiquiatria não existia uma base anotada grande pronta (Croxford excluiu psiquiatria!). Nossa coorte com anotação clínica dupla tem n = 50 sumários — usar esses 50 casos para treinar QLoRA+DPO destruiria o único conjunto independente de validação e geraria vazamento (data leakage). Assim, testamos até onde o scaffolding neuro-simbólico em ICL consegue ir sem fine-tuning."
""",

    9: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 9 (RQs E HIPÓTESES)
====================================================================

1. O QUE ESTE SLIDE PROVA (DESENHO CIENTÍFICO HIPOTÉTICO-DEDUTIVO)
• Formula três Perguntas de Pesquisa (RQs) e três Hipóteses falseáveis (H1, H2, H3) ANTES de apresentar resultados — exatamente como manda o método científico rigoroso (sem dar spoiler ainda de qual foi confirmada ou refutada!).

2. CONCEITOS TÉCNICOS EM CADA CARTÃO PARA DOMINAR
• RQ1 & H1 (Azul — Camadas Determinísticas):
  - O que testa: até onde vão âncoras estruturais e regras explícitas (completude, 5 campos posológicos, siglas ISMP — testadas nas Modalidades de degradação A–C com p < 0,05) e onde elas inevitavelmente falham.
  - Por que H1 já prevê limites? Porque em Psiquiatria, o Exame do Estado Mental (MSE) e a História Psiquiátrica Pregressa (PPH) muitas vezes vêm diluídos em texto livre dentro do HPI/BHC sem cabeçalho próprio, e regexes simples sem NegEx não distinguem negação ("denies suicidal ideation") nem temporalidade ("past attempt 10 years ago").
• RQ2 & H2 (Verde — Ganho do Scaffolding Neuro-Simbólico):
  - O que é Scaffolding? É fornecer um "andaime estruturado" ao LLM — aqui composto pela Ficha de Fatos Determinística (extraída na Camada 2) + exigência de citações literais verificadas.
  - Métricas citadas em H2:
    * Literal Grounding Rate: % de achados do juiz cuja citação existe literalmente no prontuário (SequenceMatcher >= 0,85 + polaridade coerente).
    * QWK / ICC: concordância ordinal e absoluta com os médicos psiquiatras.
    * TOST ±3 pontos: teste estatístico de equivalência (igual ao de bioequivalência farmacológica!) para checar se adicionar texto neutro não distorce a nota média em mais de 3 pontos.
• RQ3 & H3 (Âmbar — Dual-Pass Split em janelas < 8k):
  - Por que essa hipótese existiu? Porque modelos biomédicos clássicos como o BioMistral-7B têm janela física de apenas 2.048 tokens (enquanto quase 100% das notas psiquiátricas passam de 2k tokens!).
  - A ideia de H3 era testar se dividir a auditoria em 2 passadas menores (Dual-Pass Split: Passo 1 estrutura/evolução; Passo 2 medicações/transição) manteria desempenho não-inferior ao full_8k e superior à compressão em etapa única (segmented_payload), inclusive detectando contradições entre evolução e alta (Mod. D).
  - (Na Parte 2 você mostrará com orgulho científico que H3 foi testada rigorosamente e REFUTADA!)

3. COMO MODULAR SUA FALA
• Seja didático e limpo (~1 min):
  - "RQ1 e H1 olham para a base determinística: o que regras exatas capturam bem e onde a narrativa psiquiátrica escapa delas."
  - "RQ2 e H2 testam o coração neuro-simbólico: injetar a Ficha de Fatos e exigir citações literais melhora a ancoragem e a concordância médica em modelos 7B–8B sem criar viés de tamanho?"
  - "RQ3 e H3 investigam uma questão prática de modelos biomédicos de janela curta (2k): dividir em duas passadas resolve o limite de contexto?"

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Vocês pré-especificaram essas hipóteses e critérios de corte antes de rodar os modelos na GPU?"
• R: "Sim — tanto as três hipóteses quanto a coorte congelada por SHA-256, os pesos de S_doc, o corte de <= 5% de erro JSON e a margem TOST de ±3 pontos foram fixados antes da execução em GPU no Plano de Análise Estatística (SAP). A melhor prova de ausência de viés pós-hoc é que H3 foi integralmente refutada e mantida como hipótese original do trabalho."
""",

    10: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 10 (DADOS — FUNIL)
====================================================================

1. O QUE ESTE SLIDE PROVA (RASTREABILIDADE E GOVERNANÇA DA COORTE)
• Mostra o funil completo estilo STROBE (padrão ouro de transparência em estudos observacionais na medicina) — dos 331.794 sumários oficiais do MIMIC-IV-Note v2.2 até os 500 da coorte experimental e os 37 pareados na validação clínica.

2. CONCEITOS DE DADOS E ESTATÍSTICA PARA EXPLICAR COM DOMÍNIO
• Por que `331.794` caiu para `312.215` (94,10%) por corrupção DEFLATE?
  - DEFLATE é o algoritmo de compactação do arquivo .csv.gz oficial. O espelho local apresentou truncamento físico aos 94,12% (19.579 registros finais não recuperados = 5,90%; 21 linhas corrompidas).
  - Por que declaramos isso abertamente? Integridade científica total! Além disso, como o subject_id no MIMIC-IV é atribuído aleatoriamente na desidentificação, a proporção de Psiquiatria permaneceu praticamente idêntica (2,284% nos 312.215 válidos vs. 2,149% sobre o bruto oficial).
• `7.131` sumários em PSYCHIATRY (`5.279` pacientes únicos):
  - Filtro exato por `Service: PSYCHIATRY`. Aplicamos filtro mínimo de >= 150 palavras para evitar notas vazias — resultado: ZERO descartes (a menor nota psiquiátrica já tinha 227 palavras!).
• Estratificação por `S_pre = 0,5·Comp + 0,5·Pos` em Quartis E1–E4 (`seed = 42`):
  - Por que estratificar em 4 quartis (125 notas de cada estrato = 500) em vez de sorteio aleatório simples?
  - Para evitar VIÉS DE ESPECTRO: num sorteio aleatório simples, a maioria das notas poderia ficar concentrada perto do topo; estratificando, garantimos cobertura equilibrada desde sumários com maiores falhas estruturais/posológicas (E1) até os mais completos (E4).
• Ponderação IPW (`w ∈ [0,9776; 1,0244]`):
  - IPW = Inverse Probability Weighting (igual aos pesos amostrais em inquéritos epidemiológicos). Como pegamos exatamente 25% de cada estrato na amostra, mas no universo de 7.131 os quartis tinham frações ligeiramente diferentes (25,61%; 24,48%; 25,47%; 24,44%), o IPW repondera as estimativas para representar fielmente a população de 7.131 sumários.
• `500` notas = `486` pacientes únicos (e `50` notas clínicas = `50` pacientes únicos):
  - Nos 500, 14 pacientes tiveram reinternações (por isso os ICs bootstrap BCa na Parte 2 são agrupados por paciente!). Nos 50 da validação médica (12 E1, 12 E2, 13 E3, 13 E4), forçamos 1 nota por paciente único.
• Congelamento por hash SHA-256 (`ab9054c5...` para N=500; `bffefc1a...` para n=50):
  - Garante que todas as execuções de CPU, GPU (NF4 e BF16) e avaliação médica rodaram sobre exatamente os mesmos documentos.

3. COMO MODULAR SUA FALA
• Percorra o funil de cima para baixo em 45 segundos: destaque a transparência sobre o truncamento DEFLATE (94,10%), o universo de 7.131 notas psiquiátricas, a estratificação em 4 quartis com IPW e o congelamento criptográfico por SHA-256 antes de qualquer inferência em GPU.

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "O truncamento de 5,90% por erro DEFLATE não gerou viés de seleção?"
  R: "O dump do MIMIC-IV é ordenado por subject_id, que é atribuído de forma aleatória na desidentificação (sem ordem cronológica nem clínica). Os 312.215 registros preservam a fração esperada de Psiquiatria (2,284%). Ainda assim, como não foi possível inspecionar os 5,90% finais, registramos formalmente como limitação de cobertura."
• P2: "Por que quando vocês recalibraram o parser para a v2, mantiveram a coorte congelada da v1?"
  R: "Exatamente para preservar intactos os 50 note_ids já enviados aos médicos em duplo cegamento e evitar qualquer contaminação ou troca de amostra no meio do estudo (integridade do congelamento SHA-256)."
""",

    11: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 11 (EXTENSÃO E TOKENS)
====================================================================

1. O QUE ESTE SLIDE PROVA (JUSTIFICATIVA EMPÍRICA DA JANELA DE 8K)
• Prova numericamente por que sumários psiquiátricos são um teste duro de contexto longo: são **32,9% mais longos** que a clínica geral (mediana 1.987 palavras vs. 1.495), fazendo com que **95,2% a 98,0%** ultrapassem a janela de 2.048 tokens!

2. CONCEITOS DE NLP / TOKENIZAÇÃO PARA DOMINAR AQUI
• Palavras vs. Tokens BPE (Byte-Pair Encoding):
  - Um LLM não processa palavras inteiras como humanos; um tokenizador BPE quebra o texto em pedaços frequentes ("tokens").
  - Em inglês comum, 1 palavra ≈ 1,3 tokens. Porém, em texto médico do MIMIC-IV (nomes de psicofármacos, doses, siglas, pontuações, sequências '___'), as palavras raras são fatiadas em vários pedaços — subindo a taxa para ~1,6 a 2,15 tokens por palavra!
  - É por isso que 1.495 palavras do corpus geral já viram ~3.076 tokens BPE, e 1.987 palavras psiquiátricas facilmente ultrapassam 3.200–4.300 tokens!
• Por que aparece um intervalo ("95,2%–98,0%" acima de 2.048 e "0,4%–2,2%" acima de 8.192)?
  - Porque medimos o tamanho REAL usando o tokenizer.json e o chat_template exatos de CADA um dos 5 modelos nas 500 notas!
  - Modelos com vocabulário maior (Qwen-2.5 e LLaMA-3.1, ~128k–152k tokens no vocabulário) comprimem melhor o jargão médico (~95,2% > 2k); modelos com vocabulário menor (Mistral / BioMistral, 32k tokens) fragmentam muito mais (~2,15 tok/pal., chegando a 98,0% > 2k)!
• O que significa "0/500 após Camada 3" na barra verde?
  - Em texto bruto, apenas 2 a 11 das 500 notas passavam de 8.192 tokens. Aplicando nossa engenharia de contexto seletiva (que remove blocos administrativos repetitivos preservando a narrativa clínica), zeramos os estouros em entrada (**0/500**) em todos os modelos de 8k!

3. COMO MODULAR SUA FALA
• Painel de cima: "Psiquiatria é 32,9% mais extensa que a clínica geral (mediana de quase 2.000 palavras, chegando a 2.500 no Q3)."
• Painel de baixo: "Quando passamos pelos tokenizadores reais dos modelos, quase 100% das notas — de 95,2% a 98,0% — estouram uma janela de 2.048 tokens como a do BioMistral. Já em 8.192 tokens, menos de 2,2% excedem no bruto e 0/500 excedem após nosso recorte seletivo. Isso fundamenta por que 8k é o piso operacional para Psiquiatria."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Por que vocês não usaram janela de 32k ou 128k, já que Qwen e LLaMA-3.1 suportam 128k?"
• R: "Por duas razões metodológicas e computacionais: (1) menos de 2,2% das notas passam de 8.192 tokens no texto bruto, então 8k já cobre praticamente o sumário inteiro sem desperdício de memória de atenção (KV-cache); (2) fixar 8.192 tokens como teto operacional garantiu comparação justa (paridade de contexto) frente ao OpenBioLLM-8B, cuja janela nativa máxima é exatamente 8.192 tokens."
""",

    12: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 12 (5 MODELOS & BPE)
====================================================================

1. O QUE ESTE SLIDE PROVA (RIGOR DA MATRIZ EXPERIMENTAL E ENGENHARIA DE CONTEXTO)
• Apresenta os 5 modelos open-weights avaliados (3 gerais + 2 biomédicos em 3 famílias arquiteturais), o perfil real de hardware na GPU NVIDIA L4 (4,3 a 6,9 GB de VRAM — super acessível!), e a calibração de entrada que garantiu **0/500 estouros de contexto**.

2. CONCEITOS TÉCNICOS DA TABELA E DO CARTÃO AZUL EXPLICADOS
• As 3 Famílias Base (pareamento justo Geral vs. Biomédico):
  - Família Qwen: Qwen-2.5-7B-Instruct (geral, 128k nativa -> 8.192 operacional).
  - Família Mistral: Mistral-7B-Instruct-v0.3 (geral, 32k -> 8.192) pareado com BioMistral-7B (biomédico, janela nativa máxima 2.048 -> dual_pass_split).
  - Família LLaMA 3: Meta-LLaMA-3.1-8B-Instruct (geral, 128k -> 8.192) pareado com Llama3-OpenBioLLM-8B (biomédico, janela nativa 8.192).
• Ambiente técnico ("Colab NVIDIA L4, NF4 duplo, float16, T = 0,0"):
  - NVIDIA L4: GPU intermediária de data center com ~22 GB de VRAM.
  - NF4 duplo (double quantization via bitsandbytes): compacta os pesos em 4 bits e também as constantes de quantização -> consumo de apenas 4,34 a 6,93 GB de VRAM! (Cabe até em GPUs menores de 8–12 GB.)
  - float16: precisão dos cálculos intermediários de ativação.
  - T = 0,0: decodificação determinística (greedy) para reprodutibilidade exata.
• Latência Média / p95:
  - p95 (percentil 95) significa que 95% das notas foram processadas em até aquele tempo (ex.: 55s a 65s). É melhor que só a média porque mostra o pior caso típico!
  - Nota sobre o asterisco do BioMistral (6,7s): foi rápido só porque falhou precocemente no formato JSON (não dê o spoiler inteiro ainda — você aprofunda na Parte 2!).
• Cartão Azul — Engenharia de Contexto (BPE Real):
  1. Compressão seletiva: quando uma nota rara chega perto de 8k, em vez de cortar o final cegamente (o que apagaria Discharge Medications e Followup!), removemos seções administrativas e preservamos 42% do orçamento para BHC/HPI em ordem cronológica.
  2. Calibração por tokenizador: como o Mistral fragmenta termos médicos em 2,15 tok/pal., ajustamos o teto de texto de entrada dele para 5.600 tokens, garantindo folga para prompt + Ficha + 900 tokens de saída dentro dos 8.192 -> Estouro Ctx = 0/500 em TODOS os 5 modelos!
  3. Dual-Pass (2k): divide o prompt em Passo 1 (D1/D2/D5) + Passo 2 (Medicações/D3/D4) usando uma Ficha compacta (113 tokens) e 450 tokens de saída por passo.

3. COMO MODULAR SUA FALA
• Destaque o desenho equilibrado: "Selecionamos cinco modelos abertos de 7B a 8B em três famílias — três modelos gerais e dois especializados em biomedicina — todos rodando abaixo de 7 GB de VRAM em NF4 numa GPU L4."
• Valorize o cuidado pré-GPU: "Calibramos o orçamento pelo tokenizador BPE real de cada modelo (ajustando o Mistral para 5.600 tokens de entrada pela maior fragmentação médica), zerando estouros de contexto em entrada (0/500)."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Por que apenas 3 famílias arquiteturais (Qwen, Mistral e LLaMA)?"
  R: "Porque os dois modelos biomédicos open-weights de referência nessa faixa (BioMistral e OpenBioLLM) derivam justamente de Mistral e LLaMA — então pareamos cada biomédico com sua família-base geral e adicionamos o Qwen-2.5-7B como referência geral forte em saída estruturada. Declaramos como limitação de diversidade não incluir famílias como Gemma-2 ou Phi-3/4."
• P2: "Por que fixar 900 tokens de saída nos modelos 8k e 450 por passo no Dual-Pass?"
  R: "Nos modelos 8k, 900 tokens comportam com folga o JSON completo (9 itens de checklist + 6 notas Likert + achados com citações literais + veredicto). No Dual-Pass 2k, como a janela total é 2.048 tokens e cada metade da nota + Ficha + prompt já ocupam ~1.500–1.600 tokens, o teto físico restante de saída era ~450 tokens por passo — e na Parte 2 veremos exatamente o impacto disso sobre H3!"
""",

    13: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 13 (PIPELINE 5 ESTÁGIOS)
====================================================================

1. O QUE ESTE SLIDE PROVA (O MAPA-MESTRE DA ARQUITETURA HÍBRIDA)
• É o slide mais importante da Parte 1 para o professor enxergar a elegância do sistema em 1 minuto: mostra a arquitetura NEURO-SIMBÓLICA dividida em duas faixas claras — em cima o núcleo determinístico (CPU local, explicável e auditável); embaixo o juiz neural (GPU controlada), a fusão com trava e a validação clínica!

2. CONCEITOS DE ARQUITETURA PARA DOMINAR
• Por que "Híbrido Neuro-Simbólico"?
  - "Simbólico" (faixa superior: Etapa 0 + Camada 1 + Camada 2) = regras explícitas, expressões regulares estruturadas, aritmética exata em Python. Vantagens: 100% explicável, custo quase zero (milissegundos em CPU), zero alucinação de contagem. Limite: não entende nuances semânticas ou paráfrases.
  - "Neural" (Camada 3) = LLM open-weights de 7B–8B em GPU. Vantagens: lê texto narrativo livre, desambigua negações, avalia coerência e organização. Limite: pode alucinar ou sofrer efeito teto se rodar solto!
  - A "ponte" entre os dois mundos é a **Ficha de Fatos**: em vez de mandar o texto bruto cru pro LLM, injetamos os achados objetivos da Camada 2 no prompt (versão completa ~240–307 tok em 8k; compacta ~113 tok em 2k).
• Separação por Fronteira de Governança (DUA):
  - Tudo na faixa superior (e também a Camada 4 + estatística) roda 100% em CPU local. Apenas a Camada 3 usa GPU controlada (NVIDIA L4, NF4, T = 0,0) com pesos baixados localmente — zero API externa!

3. COMO MODULAR SUA FALA (BASEADA NO SEU ROTEIRO DE FALA — ~1 min 15 s)
• Faixa de cima (núcleo determinístico):
  - "Etapa 0: congelamento da coorte de 500 notas com seed 42, SHA-256 e estratos E1–E4 com IPW."
  - "Camada 1 (Parser): 20 âncoras e 13 terminadores segmentam as 8 seções obrigatórias e consolidam prescrições multilinha."
  - "Camada 2 (Regras): audita completude, posologia, siglas perigosas ISMP, sinais de alarme e faz triagem inicial de contradições."
  - "Ficha de Fatos: condensa tudo isso numa síntese determinística injetada no prompt do LLM."
• Faixa de baixo (neural + fusão + padrão-ouro):
  - "Camada 3 (Juiz LLM): 5 modelos abertos 7B–8B em GPU L4 (NF4, T=0,0) devolvendo JSON estruturado com citações literais auditadas por SequenceMatcher >= 0,85."
  - "Camada 4 (Escore): funde regras e juiz no S_doc (0–100) com trava não-compensatória até o Nível III."
  - "Validação Clínica: fecha o ciclo com dois psiquiatras em duplo cegamento (37 casos pareados + 50 do P1)."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Por que não simplificar tudo e mandar o sumário direto para o LLM com um bom prompt?"
• R: "Testamos exatamente essa alternativa na ablação arquitetural (configuração zero-shot, Parte 2)! Sem a Ficha de Fatos e as regras, a ancoragem literal despenca (no LLaMA caiu de 47% para 19,1%) e o checklist isolado gera efeito teto extremo (Qwen subiu para 98,8 pontos). A ponte simbólica ancora o LLM em fatos verificáveis e permite ainda isolar o desempenho determinístico vs. generativo."
""",

    14: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 14 (CAMADAS 1 E 2)
====================================================================

[NOTA PRÁTICA VISUAL: no cartão superior esquerdo deste slide, os itens "20 âncoras + 13 terminadores:", "Artefato de desidentificação:" e "Prescrições multi-linha" ficaram apenas com o cabeçalho curto no slide — ótimo para você explicar oralmente sem poluir o visual! Abaixo está exatamente o que falar em cada um deles.]

1. O QUE ESTE SLIDE PROVA (ENGENHARIA DO PARSER + DIAGNÓSTICO REAL N=500)
• Mostra que extrair estrutura de prontuários reais do MIMIC-IV exige lidar com "sujeira" real do texto clínico (subtítulos psiquiátricos, artefatos HIPAA e prescrições quebradas) — e traz a radiografia empírica das 500 notas nas Camadas 1–2, incluindo os limites honestos de regex que motivam a Camada 3!

2. DETALHES TÉCNICOS DE CADA ITEM DO SLIDE (COLINHA COMPLETA)
• Camada 1 — Parser Estrutural v2 (o que falar nos 4 bullets):
  1. "20 âncoras + 13 terminadores": regexes simples da v1 cortavam o Brief Hospital Course (BHC) no meio sempre que apareciam subtítulos internos típicos da psiquiatria como '# Legal:' ou '# Safety:'. Os 13 terminadores explícitos de seção principal impediram esse truncamento!
  2. "Artefato de desidentificação": o desidentificador HIPAA do PhysioNet às vezes substitui letras iniciais de cabeçalhos — por exemplo, '___rief Hospital Course:'. O Parser v2 reconhece e recupera esses cabeçalhos mutilados!
  3. "4 estados explícitos": DOCUMENTED, ABSENT, ANONYMIZED_PLACEHOLDER ('___' — ex.: 492/500 notas em Followup são apenas '___' e são EXCLUÍDAS do denominador para jamais punir o médico por anonimização!) e NOT_APPLICABLE.
  4. "Prescrições multi-linha": no MIMIC-IV uma prescrição vem em blocos quebrados ('1. Quetiapine 100 mg / Sig: One tab PO QHS / Disp: #30'). O Parser v2 junta tudo numa única prescrição para auditar os 5 campos posológicos (fármaco, dose, unidade, via, frequência), isentando medicações domiciliares/condicionais.
• Camada 2 — Auditoria Determinística (fórmulas & regras):
  - Completude Comp_i sobre 8 seções obrigatórias M: BHC = 25%; HPI e Discharge Diagnosis (DDx) = 15% cada; Chief Complaint, PMH, Discharge Meds e Discharge Instructions = 10% cada; Discharge Condition = 5% (soma = 100%).
  - Posologia: avalia os 5 campos obrigatórios (86,6% completas em 2.854/3.294 prescrições; 85,0% macro) e aplica penalidade forte de -40 pontos quando há conflito com alergias registradas (3 ocorrências reais detectadas em N=500!).
  - Lista ISMP 'Do Not Use': penaliza siglas perigosas (-15 críticas / -10 moderadas), como 'U' (confundida com 0), 'QD' (confundida com QID), 'MSO4', trailing zero ('10.0 mg' lido como 100 mg) e naked decimal ('.5 mg' lido como 5 mg).
  - Triagem NLI por regras (SEM checkpoint neural): cruza BHC e Alergias contra Discharge Medications usando 14 classes alergênicas + 2 padrões de suspensão medicamentosa — funciona como SINAL AUXILIAR, nunca prova clínica definitiva!
• Leitura do Gráfico à Direita (Caracterização Real N = 500):
  - Cobertura obrigatória M = 95,74%! A ausência formal de cabeçalho BHC em 14,6% das notas (BHC presente em 85,4%) explica sozinha 3,65 dos 4,26 p.p. perdidos!
  - PPH (61,4%) e MSE (60,2%) têm cabeçalho próprio em apenas ~60% — nas outras ~40%, vêm embutidos na narrativa do HPI/BHC!
  - Sinais de alarme lexicais (31,4% = 157/500): achado crítico de autocrítica sobre regex! Sem filtro NegEx/ConText, 8/157 tinham negação explícita (ex.: 'denies SI'), 5 eram históricos e 51%–74% careciam de condicionalidade ("retornar ao pronto-socorro SE...") — provando exatamente por que acoplamos a Camada 3!

3. COMO MODULAR SUA FALA
• Explique os 4 problemas reais resolvidos pelo Parser v2 (subtítulos '# Safety:', '___rief Hospital Course:', os 4 estados evitando penalizar '___', e prescrições multilinha).
• Aponte o gráfico à direita: "Na prática das 500 notas, cobertura obrigatória bate 95,7% e posologia completa 86,6%. Mas olhem as três barras laranjas embaixo: MSE e PPH muitas vezes estão embutidos na narrativa sem título, e nos 31,4% de alarmes lexicais havia 8 negações explícitas. É exatamente onde as regras batem no teto e precisamos do Juiz LLM."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Por que MSE (Exame Psíquico) e PPH (História Psiquiátrica) não entraram com peso na completude obrigatória M, sendo um trabalho de Psiquiatria?"
• R: "Justamente por evidência empírica da própria base: no MIMIC-IV (BIDMC), ~40% dos psiquiatras redigem MSE e PPH embutidos em prosa dentro do HPI ou BHC sem criar um cabeçalho separado. Dar peso obrigatório de cabeçalho penalizaria injustamente sumários excelentes; por isso eles entram como descritores na Ficha de Fatos (peso 0 em M) e são avaliados semanticamente pelo LLM e pelos psiquiatras."
""",

    15: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 15 (CAMADAS 3 E 4)
====================================================================

1. O QUE ESTE SLIDE PROVA (CONTRATO DE SAÍDA AUDITÁVEL & PESOS A PRIORI)
• Mostra de forma limpa e direta o contrato estruturado da Camada 3 (o que o LLM é obrigado a produzir) e a arquitetura de pesos da Camada 4 (como as 5 dimensões se somam no escore S_doc de 0 a 100).

2. CONCEITOS TÉCNICOS PARA EXPLICAR COM SEGURANÇA
• Camada 3 — Saída JSON do Juiz:
  - Checklist de 9 itens (YES / PARTIAL / NO / N/A): força o modelo a verificar itens objetivos de transição antes de dar notas globais (inspirado no CareTransition-Audit / DISCHARGED).
  - 6 escores Likert inteiros (1 a 5): por que 6 escores para 5 dimensões? Porque D2 (Consistência e nexo causal) combina a média de DOIS escores Likert do juiz: internal_consistency e clinical_coherence! Os outros quatro correspondem a D1 (completeness), D3 (medication_and_safety), D4 (functional_&_followup) e D5 (organization_and_clarity).
  - Achados CRITICAL / MAJOR / MINOR com citação literal obrigatória: nenhuma crítica "solta" conta na nota final — o pós-processador verifica se a citação existe no texto original com SequenceMatcher >= 0,85 (similaridade de caracteres) E checa se não houve inversão de polaridade (negação)!
  - Veredicto categórico: APPROVE_SAFE, APPROVE_WITH_REMARKS ou REJECT_UNSAFE (qualquer saída fora desse enum vira UNKNOWN e dispara proteção conservadora!).
  - Prompt único em inglês (v3.0_pdqi9_psych_scaffold): mantido em inglês para coincidir com o idioma das notas do MIMIC-IV (reduzindo erro multilíngue e alucinação). T = 0,0 garante determinismo; JSON validado em 3 níveis (native_valid -> repaired -> unrecoverable) sem preenchimento sintético (allow_mock_fallback=False).
• Camada 4 — Escore S_doc (0–100) e Pesos Fixos a Priori:
  - D1 Completude estrutural (0,20): 50% regra + 50% juiz.
  - D2 Consistência e nexo causal (0,25): juiz descontando contradições ancoradas (Delta_inc).
  - D3 Segurança farmacológica (0,25): 50% regra + 50% juiz.
  - D4 Transição e alarmes (0,15): juiz combinado com indicadores de alarme/funcionalidade.
  - D5 Organização e clareza (0,15): 100% juiz.
  - Por que 50% do peso em D2 + D3? Fundamentação clínica direta: Forster (2003) mostrou que 66% dos eventos adversos pós-alta são medicamentosos e Lu (2025) achou 43,2% de inconsistências em medicações no MIMIC-IV.
  - Por que pesos fixos A PRIORI (sem treinar/otimizar)? Para proibir data leakage sobre os 50 casos clínicos! (E na Parte 2 provamos sensibilidade com 13 vetores de pesos, mantendo rho >= 0,962!)

3. COMO MODULAR SUA FALA
• Esquerda (Camada 3): "Na Camada 3, não pedimos ao LLM uma opinião livre — impomos um contrato JSON estrito em inglês com checklist, 6 notas Likert, veredicto e, principalmente, citação literal verificada contra o texto original para filtrar alucinações."
• Direita (Camada 4): "Na Camada 4, esses sinais viram o escore S_doc de 0 a 100, concentrando metade do peso em consistência clínica (D2) e segurança farmacológica (D3), protegido por uma trava crítica que limita riscos graves ao Nível III — como detalho no próximo slide."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Por que usar SequenceMatcher >= 0,85 em vez de similaridade de cosseno de embeddings para auditar as citações?"
• R: "Porque nosso objetivo é auditoria forense anti-alucinação, não busca semântica. Embeddings dão similaridade altíssima mesmo se o modelo trocar '10 mg' por '100 mg' ou inverter uma negação ('denies SI' vs. 'has SI'). Exigir correspondência literal (SequenceMatcher >= 0,85) somada à verificação de polaridade garante lastro textual real — e testamos sensibilidade em 0,80 e 0,90 com variação <= 1,3 p.p."
""",

    16: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 16 (FUSÃO & TRAVA)
====================================================================

1. O QUE ESTE SLIDE PROVA (CAIXA-BRANCA MATEMÁTICA + TRAVA DE SEGURANÇA)
• Abre integralmente a álgebra da Camada 4 (100% determinística em Python — numpy/pandas/scipy — zero inferência extra em GPU!) e explica a principal salvaguarda clínica da arquitetura: a **Trava Não-Compensatória de Segurança**.

2. CONCEITOS MATEMÁTICOS E CLÍNICOS PARA EXPLICAR COM CLAREZA
• Fórmula Geral: S_doc = 100 × Soma(w_k · S_tilde_k), com Soma(w_k) = 1,0.
  - O Likert (1–5) do LLM é normalizado linearmente para [0, 1] pela conta simples: (nota - 1) / 4 (logo: 1 -> 0,0; 3 -> 0,5; 5 -> 1,0).
• Papel de cada dimensão nas barras verde (Regra) vs. azul (LLM):
  - D1 (20%) e D3 (25%) — 50% Regra / 50% LLM: equilíbrio deliberado para impedir que a fluência textual do LLM ("nota 5 bonita") mascare ausência de BHC, falta de dose/via ou sigla proibida ISMP!
  - D2 (25%) — Juiz − Delta_inc: média de consistência e coerência descontada por contradições da triagem NLI + achados ancorados pelo juiz. Detalhe de rigor: há DEDUPLICAÇÃO (anti-dupla contagem) para não descontar duas vezes se tanto a regra quanto o LLM pegarem a mesma contradição!
  - D4 (15%) — 70% Juiz + até 30% Regras (ponderado por aplicabilidade): normaliza dividindo por 0,70 + 0,15·(a_rf + a_func), eliminando um teto artificial injusto quando sinais de alarme específicos não se aplicam ao caso!
  - D5 (15%) — 100% Juiz LLM: por que FKGL (Flesch-Kincaid Grade Level, índice clássico de escolaridade/legibilidade textual) e densidade geral de siglas ficaram só como descritores sem descontar nota? Porque em medicina termos técnicos polissilábicos ("esquizofrenia", "carbamazepina") elevam o FKGL sem indicar texto mal escrito!
• A TRAVA NÃO-COMPENSATÓRIA DE SEGURANÇA (Caixa Vermelha à Direita — PONTO ALTO DO SLIDE!):
  - O que significa "não-compensatória"? Num índice ponderado comum (compensatório), se um sumário tem excelente redação, todas as seções e boas orientações, mas mantém na lista de alta um lítio ou clozapina suspensos por toxicidade, a média matemática ainda daria ~88 pontos (Nível I — "qualidade elevada")! Em segurança do paciente, isso é inaceitável!
  - Como a trava impede isso: dispara CRITICAL_SAFETY_FLAG e REBAIXA compulsoriamente a classificação final para no máximo Nível III (< 70) se ocorrer:
    * Gatilho Determinístico (det_crit): contradição NLI OU conflito de alergia medicamentosa OU M_3 < 40;
    * OU S_3 < 0,40;
    * OU >= 1 achado crítico ancorado do LLM (e atenção: no MODO COMITÊ exigimos QUÓRUM >= 2 modelos independentes para que uma alucinação isolada de um modelo 7B não dispare alarme falso!).
• Os 4 Níveis Operacionais: I (>= 85, sem trava); II (70–84,9, sem trava); III (50–69,9 OU TRAVA); IV (< 50, deficiência severa).
• Nota de rigor no rodapé/bloco conceitual: reforçar que a rubrica D1–D5 e o escore S_doc são construções ad hoc inspiradas em PDQI-9, PDSQI-9, CareTransition-Audit e Williams (2025) — sem validação psicométrica prévia.

3. COMO MODULAR SUA FALA
• Esquerda: "A Camada 4 roda 100% em Python determinístico em CPU — em todo o pipeline, apenas a Camada 3 precisa de GPU. Vejam o equilíbrio das barras: D1 e D3 dividem meio a meio regra e juiz; D2 desconta contradições ancoradas com anti-dupla contagem; D5 fica com o LLM."
• Direita (dê ênfase!): "Mas a peça de segurança mais importante é a trava não-compensatória em vermelho: se houver alergia, contradição medicamentosa crítica ou falha grave confirmada, o sistema impede que uma boa média esconda o risco e rebaixa o sumário no máximo ao Nível III. No comitê, exigimos quórum de dois modelos para evitar falsos alarmes por alucinação."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Se vocês fundem Camada 2 e Camada 3 no S_doc, como conseguem saber depois nos experimentos se o acerto veio das regras ou do LLM?"
• R: "Excelente pergunta! Para separar exatamente o mérito de cada parte, em TODOS os experimentos (ablações, degradação e validação clínica) calculamos três curvas paralelas: (1) Camadas 1–2 isoladas (100% determinístico); (2) S_doc (juiz puro) — isolando apenas a contribuição do LLM; e (3) S_doc Híbrido completo! Na Parte 2 essa separação vai revelar descobertas muito importantes."
""",

    17: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 17 (PROTOCOLO CLÍNICO)
====================================================================

[NOTA PRÁTICA VISUAL PARA VOCÊ: no título interno do cartão branco deste slide está escrito "Escore Composto de Qualidade Documental" — provavelmente ficou de um copiar-colar do Slide 16. Vale alterar para "Desenho & Rubrica Ad Hoc (D1–D5)" quando editar sua versão final!]

1. O QUE ESTE SLIDE PROVA (RIGOR DO PADRÃO-OURO HUMANO + GANCHO PARA PARTE 2)
• Encerra a Parte 1 mostrando como foi desenhada a validação clínica duplo-cega que servirá de referência real para julgar todos os sistemas automatizados — com transparência ética (FUTURE-AI), cegamento real e paridade justa de regras entre humanos e LLMs.

2. CONCEITOS METODOLÓGICOS E ÉTICOS PARA DOMINAR
• 2 Psiquiatras com registro no CFM e > 10 anos de experiência:
  - Por que declaramos que são coautores? O guideline internacional FUTURE-AI (Lekadir et al., 2025) para IA em saúde exige transparência explícita sobre vínculo dos anotadores clínicos.
  - Duplo cegamento: os psiquiatras avaliaram na plataforma web (Google Cloud Run) completamente cegos aos estratos E1–E4, a todas as saídas automatizadas das Camadas 1–3 e às notas um do outro.
• Coorte pareada (n = 37) + Sensibilidade completa (n = 50):
  - P1 concluiu todas as 50 notas (12 E1, 12 E2, 13 E3, 13 E4); P2 concluiu 37 notas (7 E1, 6 E2, 11 E3, 13 E4), totalizando 185 pares dimensionais (37 × 5 dimensões) com 0,0% de marcações N/A!
  - Como não houve sessão de adjudicação por 3º especialista, definimos o conjunto pareado (n = 37) como referência clínica pré-adjudicação, suplementada por: (i) discretização pelo piso floor((r1+r2)/2), (ii) sensibilidade completa nos 50 casos do P1, e (iii) teste de Mann-Whitney entre os 37 pareados e os 13 exclusivos de P1 (confirmando ausência de viés de atrito!).
• Rubrica ad hoc (Likert 1–5) — NUNCA chamar de "PDQI-9 validado"!
  - Sintetizada especificamente para Psiquiatria a partir de 4 referências clássicas:
    (1) PDQI-9 (Stetson et al., 2012) -> completude, consistência interna e clareza (D1, D2, D5);
    (2) PDSQI-9 (Croxford et al., 2025) -> formato ancorado 1–5 (lembrando que Croxford alerta expressamente que modificar itens/redação anula a validação psicométrica original!);
    (3) CareTransition-Audit / DISCHARGED (Dasula et al., 2026) -> segurança medicamentosa e transição (D3, D4);
    (4) Williams et al. (2025, JAMA Intern. Med.) -> escala Likert 1–5 em sumários de alta.
• Paridade justa de instruções (Mesma diretriz dos LLMs):
  - Tanto os psiquiatras quanto os 5 LLMs receberam a MESMA orientação explícita: JAMAIS penalizar marcadores HIPAA ('___') nem a ausência de códigos CID numéricos em diagnósticos descritivos americanos. Isso garante que eventuais discrepâncias entre humano e máquina reflitam julgamento real, e não regras diferentes!

3. COMO MODULAR SUA FALA (E FAZER A PONTE PARA A PARTE 2!)
• Apresente o protocolo em 40 segundos destacando os 4 pilares do cartão (2 psiquiatras seniores em duplo cegamento; n = 37 pareados + n = 50 sensibilidade; rubrica ad hoc transparente sintetizada de 4 ferramentas clássicas; mesma diretriz aplicada aos LLMs).
• Gancho perfeito para abrir a Parte 2: "Com toda a metodologia e o protocolo clínico definidos, passamos agora à segunda parte da apresentação para mostrar os resultados empíricos na GPU, os testes de ablação, estresse e viés, o confronto contra os psiquiatras e as conclusões do estudo."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "A rubrica D1–D5 é uma escala psicométrica validada?"
  R: "Não — declaramos explicitamente tanto aqui quanto no artigo que D1–D5 é uma rubrica ad hoc ancorada (1–5) sintetizada a partir de quatro instrumentos referenciais da literatura (PDQI-9, PDSQI-9, CareTransition-Audit e Williams 2025), sem validação psicométrica prévia. Assumir isso com clareza evita alegações indevidas e inclusive ajuda a explicar os achados de concordância em D4 que veremos na Parte 2."
• P2: "Os médicos avaliadores têm acesso autorizado ao MIMIC-IV e há parecer de CEP?"
  R: "A plataforma no Google Cloud Run exige autenticação individual e foi estruturada para requerer certificação CITI e aceite do DUA PhysioNet por cada avaliador. Quanto ao parecer ou dispensa formal de CEP institucional para a avaliação humana sobre dados secundários desidentificados, registramos no próprio manuscrito como verificação documental obrigatória antes da submissão final à SBC."
""",
}
