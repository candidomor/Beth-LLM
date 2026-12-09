"""
scripts/notas_estudo_parte2.py
Guia detalhado de estudo, conceitos técnicos/estatísticos e defesa para banca,
inserido nas Notas do Apresentador de cada um dos 12 slides da Parte 2.

Uso privado do autor (não enviado aos professores): combina explicação didática
dos conceitos de ML/NLP/estatística com analogias clínicas, roteiro modular de fala
e respostas prontas para as perguntas mais exigentes da banca.
"""

SLIDE_NOTES: dict[int, str] = {
    1: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 1 (CAPA PARTE 2)
====================================================================

1. O QUE ESTE SLIDE FAZ (TESE E TRANSIÇÃO)
• Faz a ponte direta entre o Slide 17 da Parte 1 ("Protocolo Psiquiátrico") e toda a bateria de resultados empíricos.
• Em vez de jogar um único "número mágico de acurácia" (o que em IA médica é frágil e enganoso), você mostra que o projeto foi avaliado como um ENSAIO DIAGNÓSTICO EM FASES:
  (1) Benchmark completo em GPU (N = 500) + comitês + estabilidade amostral (IPW e 13 vetores de pesos);
  (2) Controle de reprodutibilidade (reteste T = 0,0) e controle de variável confundidora (quantização NF4 vs. precisão plena BF16);
  (3) Ablações controladas (desligar componentes para provar o que realmente contribui — RQ2 e RQ3);
  (4) Testes de estresse sintético (A–D + 3 bypasses adversariais) e auditoria de viés MedJUDGE;
  (5) Validação clínica duplo-cega frente ao padrão-ouro humano (2 psiquiatras, n = 37 pareados / n = 50 P1);
  (6) Síntese das hipóteses (H1–H3), limitações e agenda de trabalhos futuros.

2. CONCEITOS DO PROJETO PARA DOMINAR AQUI
• Coorte congelada por SHA-256 (seed = 42):
  - Antes de rodar qualquer LLM, fixamos seed=42 para sortear N = 500 e n = 50 e gravamos o hash SHA-256 (uma assinatura criptográfica imutável da lista exata de note_ids: ab9054c5... e bffefc1a...).
  - Por que isso pesa muito para professores de computação: prova que NÃO houve "cherry-picking" (trocar notas difíceis no meio do experimento). Mesmo ao atualizar o Parser da v1 para a v2, mantivemos exatamente as mesmas 500 e 50 notas.
• Conformidade DUA PhysioNet (Data Use Agreement):
  - O contrato do MIMIC-IV proíbe enviar texto clínico individual a APIs comerciais de terceiros (OpenAI, Anthropic, etc.) e proíbe reproduzir trechos reais de pacientes em slides ou repositórios públicos.
  - Por isso usamos 100% modelos de pesos abertos (open-weights) em GPU controlada e exibimos aqui apenas métricas agregadas e vinhetas sintéticas.
• Visão geral NF4 vs. BF16:
  - NF4 = quantização em 4 bits (pesos compactados para caber em ~5–7 GB de VRAM); BF16 = precisão plena de 16 bits (~14–16 GB de VRAM), rodada no piloto de controle (Slide 4) para descartar a compressão como causa das falhas biomédicas.

3. COMO MODULAR SUA FALA (SEM DECORAR)
• Transição natural: "Apresentada a arquitetura do pipeline e o protocolo psiquiátrico, passamos agora aos resultados experimentais. Estruturamos a validação em seis blocos progressivos — da bancada computacional até o confronto duplo-cego com psiquiatras."
• Seja breve (~30 s): não antecipe os veredictos aqui; use o slide como mapa mental para a banca acompanhar a lógica.

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "Rodar o MIMIC-IV no Google Colab não viola o DUA do PhysioNet?"
• R: "O DUA proíbe compartilhar dados com terceiros não autorizados e proíbe explicitamente enviar registros a APIs comerciais externas de LLMs. Nossa execução ocorreu sob conta autenticada dos próprios autores com certificação CITI ativa, baixando pesos abertos diretamente na instância efêmera da GPU sem transmissão a APIs externas — embora infraestrutura hospitalar local (on-premise) seja preferível em produção. Além disso, nem o GitHub nem esta apresentação contêm qualquer texto clínico individual do MIMIC-IV."
""",

    2: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 2 (BENCHMARK N=500)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Achado contraintuitivo nº 1 do projeto: gerar JSON sintaticamente válido NÃO basta para auditar prontuários, e os DOIS modelos biomédicos testados (BioMistral-7B e OpenBioLLM-8B) colapsaram na tarefa de juiz estruturado, enquanto os modelos gerais instruídos dominaram — com liderança técnica clara do Qwen-2.5-7B-Instruct.

2. CONCEITOS TÉCNICOS E ESTATÍSTICOS EXPLICADOS
• Aderência JSON (política em 3 níveis + zero mock):
  - Todo LLM da Camada 3 precisa devolver um esquema JSON estrito (checklist de 9 itens + 6 notas Likert + lista de achados com citação literal + veredicto).
  - Nossa validação tem 3 níveis: native_valid (JSON perfeito bruto) -> repaired (pequeno reparo sintático determinístico, ex.: vírgula sobrando) -> unrecoverable (INFERENCE_ERROR).
  - Decisão crucial de engenharia: allow_mock_fallback = False — nunca inventamos resposta sintética quando o modelo falha! E definimos a priori o corte de 95% de JSON válido (erro <= 5%) para um modelo entrar no comitê (evitando viés de casos perdidos). Por isso o LLaMA-3.1-8B (91,8%; 8,2% de erro) foi excluído automaticamente.
• Ancoragem Literal (Literal Grounding Rate — Macro vs. Micro):
  - Para impedir que o LLM "alucine" falhas inexistentes, exigimos que cada achado traga uma citação literal do sumário.
  - Verificamos automaticamente com SequenceMatcher >= 0,85 (similaridade de sequência de caracteres — como comparar strings quase exatas) + checagem de polaridade/negação.
  - Por que NÃO usar embeddings/busca semântica? Porque embeddings dariam alta similaridade mesmo se o LLM inventasse uma dose diferente ou invertesse uma negação!
  - Macro (83,9% no Qwen) = média da taxa de ancoragem por sumário; Micro (83,5%) = total de citações ancoradas dividido pelo total de citações geradas (1.211/1.450).
• Inversão de Polaridade (polarity_mismatch):
  - Acontece quando a string citada existe no prontuário (SequenceMatcher >= 0,85), MAS o sentido clínico foi invertido! Ex.: prontuário diz "denies active suicidal ideation" e o juiz acusa "patient has active suicidal ideation". O LLaMA teve 83 inversões desse tipo — quase 3x mais que Qwen (29) e Mistral (28).
• Efeito Teto (Ceiling Effect) e IQR (Intervalo Interquartil = Q3 - Q1):
  - Se um juiz dá nota 95–100 para quase tudo, ele perde poder discriminativo (como um exame diagnóstico que dá "normal" para todo mundo).
  - OpenBioLLM teve média IPW 95,36, mediana 97,50 e IQR minúsculo de 4,27 pts (97,2% dos sumários >= 85)! Já o Qwen teve IQR de 22,75 pts — separando bem sumários robustos de deficientes.
• Por que o OpenBioLLM disparou 41,7% de trava se deu nota 95,36?
  - Quando um modelo gera JSON válido mas preenche um rótulo fora do enum permitido (APPROVE_SAFE / APPROVE_WITH_REMARKS / REJECT_UNSAFE) ou omite o campo clinical_verdict, nossa política de segurança conservadora marca UNKNOWN e aciona a trava (princípio fail-safe: na dúvida, nunca assumir aprovação!). Qwen e LLaMA tiveram 0/494 e 0/459 UNKNOWN; Mistral teve 1/491; OpenBioLLM teve 205/492 (41,7%)!
• Por que modelos biomédicos falharam? ("alignment tax" / "catastrophic forgetting"):
  - Modelos biomédicos como BioMistral e OpenBioLLM passaram por treinamento adicional (continual pretraining / SFT) focado em perguntas e respostas médicas curtas (QA tipo USMLE/PubMedQA). Esse ajuste costuma degradar a capacidade original do modelo base de seguir instruções complexas de formato JSON longo e de atuar como juiz calibrado.

3. COMO MODULAR SUA FALA
• Painel esquerdo: "Vejam que a barra azul (JSON) engana se olhada sozinha — o OpenBioLLM bate 98,4% de JSON, mas sua barra verde de ancoragem literal desaba para 11,7%. Só o Qwen sustenta os dois pilares juntos (98,8% e 83,9%)."
• Painel direito: "Isso se reflete na distribuição de níveis: o Qwen discrimina bem (IQR 22,75), enquanto o OpenBioLLM colapsa em dois extremos — nota quase máxima em 97% das notas, mas 41,7% de trava por devolver veredicto UNKNOWN."
• Feche destacando que o BioMistral (janela 2k) falhou em 100% das 500 notas (0/500 JSON válido).

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "O prompt não estava injusto ou enviesado contra os modelos biomédicos?"
  R: "Adaptamos o formato técnico a cada modelo: no BioMistral removemos role='system' (que ele rejeita) e fatiávamos a entrada para 2.048 tokens; no OpenBioLLM usamos o chat template nativo do LLaMA-3 em janela 8k completa. Ainda assim, BioMistral teve 0/500 JSON e OpenBioLLM ancorou só 11,7% e errou o enum em 205 casos. Isso reflete perda de seguimento de contrato estruturado após ajuste em QA biomédico — sem generalizar para toda a classe biomédica, mas sendo taxativo nos checkpoints testados."
• P2: "Esses 205 UNKNOWN do OpenBioLLM não são um bug no parser de vocês?"
  R: "Não — o mesmo parser registrou 0 UNKNOWN no Qwen (0/494), 0 no LLaMA (0/459) e apenas 1 no Mistral (1/491). O OpenBioLLM literalmente omitiu ou violou o enum de veredicto em 41,7% das notas válidas, e por segurança clínica (fail-safe) o pipeline não presume aprovação."
• P3: "A trava em 16,6% (Qwen) ou 41,7% (OpenBioLLM) não gera fadiga de alerta (alert fatigue) num hospital?"
  R: "Em 41,7% (OpenBioLLM) certamente geraria — razão extra para excluí-lo do Subcomitê Geral. Já 13,6% a 16,6% (Subcomitê / Qwen) é clinicamente plausível frente a Lu et al. (2025), que acharam 43,2% de candidatos a inconsistências medicamentosas no MIMIC-IV — e no comitê exigimos quórum >= 2 modelos para evitar disparos por alucinação isolada."
""",

    3: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 3 (TABELA N=500 & IPW)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Demonstra rigor estatístico e viabilidade operacional: as estimativas populacionais são altamente estáveis (bruto vs. IPW varia <= 0,05 pt; 13 vetores de pesos preservam o ranqueamento com rho >= 0,962), e o Subcomitê Geral (Qwen + Mistral) atinge 100% de cobertura (500/500) sem a inflação de teto do OpenBioLLM.

2. CONCEITOS ESTATÍSTICOS E DE PROJETO EXPLICADOS (COM ANALOGIAS CLÍNICAS)
• O que é IPW (Inverse Probability Weighting — Ponderação Inversa de Probabilidade)?
  - Analogia epidemiológica: igual à padronização de taxas ou pesos amostrais de uma pesquisa populacional (como a PNS/IBGE).
  - Na Etapa 0, sorteamos exatamente 125 notas de cada estrato E1–E4 (25% cada) para garantir boa representação de sumários ruins e bons. Porém, na população real de 7.131 sumários psiquiátricos, os estratos tinham proporções ligeiramente diferentes (E1: 25,61%, E2: 24,48%, E3: 25,47%, E4: 24,44%).
  - O IPW multiplica cada estrato por um peso próximo de 1 (1,0244; 0,9792; 1,0188; 0,9776) para projetar a média da amostra (N=500) de volta à população de 7.131 notas sem viés de seleção.
  - Por que a diferença Bruto vs. IPW foi <= 0,05 ponto? Porque os estratos eram quase quartis exatos (~25%), confirmando ótima calibração amostral.
• O que é IC 95% BCa (Bootstrap Bias-Corrected and Accelerated, 5.000 réplicas)?
  - Por que NÃO usar um intervalo de confiança tradicional (média ± 1,96 * EP)? Porque S_doc tem forte assimetria à esquerda (efeito teto próximo de 100) e não segue distribuição normal!
  - O bootstrap reamostra os dados 5.000 vezes com reposição para estimar empiricamente a incerteza; a variante BCa corrige viés e assimetria.
  - Detalhe de ouro: fizemos bootstrap AGRUPADO POR PACIENTE (cluster bootstrap), porque os 500 sumários pertencem a 486 pacientes únicos (alguns pacientes tiveram reinternações — observações correlacionadas!). Isso evita subestimar a largura do IC.
• Complete-case vs. Interseção Comum (n = 439) vs. Média Penalizada:
  - Complete-case: calcula a média apenas nos casos em que o modelo gerou JSON válido (ex.: 459/500 no LLaMA = 88,54).
  - Média penalizada: atribui nota 0 aos casos em que o modelo falhou no JSON (LLaMA cai de 88,54 para 81,33; Qwen vai de 87,94 para 86,93) — evita que um modelo "fique com média alta" simplesmente falhando nos sumários difíceis!
  - Interseção comum (n = 439): compara os 4 modelos válidos EXATAMENTE nas mesmas 439 notas onde todos acertaram o JSON (evita viés de comparação entre subamostras diferentes).
• Sensibilidade aos 13 vetores de pesos (rho_mín >= 0,962):
  - Como os pesos de D1–D5 (0,20; 0,25; 0,25; 0,15; 0,15) foram definidos a priori por relevância clínica (sem otimizar nos dados para evitar data leakage), testamos 13 combinações alternativas (uniforme 0,20 cada, ±0,05 em cada dimensão, foco segurança/nexo). A ordem dos 500 sumários quase não mudou (correlação de Spearman >= 0,962)!
• Comitê Elegível (3 modelos) vs. Subcomitê Geral (Qwen + Mistral):
  - No comitê de 3 (Qwen + Mistral + OpenBioLLM), usar a mediana puxava a nota para cima (92,11 IPW; mediana 96,20) por causa da leniência extrema do OpenBioLLM. O Subcomitê Geral (apenas os 2 modelos gerais elegíveis) resolve 500/500 casos com S_doc IPW 88,14 e taxa equilibrada de travas (13,6%, com quórum >= 2 para achados de LLM).

3. COMO MODULAR SUA FALA
• Não leia todas as células da tabela! Aponte apenas as duas linhas destacadas: Qwen-2.5-7B (verde) como líder individual e Subcomitê Geral (azul) como melhor agregação.
• Enfatize os 2 cartões de baixo como prova de robustez metodológica: estabilidade IPW/interseção, 13 vetores de pesos e eliminação da distorção do OpenBioLLM.

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Os pesos (0,20; 0,25; 0,25; 0,15; 0,15) não são arbitrários?"
  R: "Foram fixados a priori antes de qualquer leitura médica justamente para proibir data leakage — concentrando 50% em consistência (D2) e segurança medicamentosa (D3), porque Forster (2003) e Lu (2025) mostram que dois terços dos eventos pós-alta são medicamentosos. E nossa sensibilidade com 13 vetores alternativos mostrou que o ranqueamento em N = 500 é altamente estável (rho mínimo >= 0,962)."
• P2: "45 segundos por nota em GPU L4 é viável na rotina de um hospital?"
  R: "Para auditoria retrospectiva e gestão de qualidade (nosso escopo), 100 altas psiquiátricas levam cerca de 75 minutos numa única GPU de baixo custo — e isso rodando inferência sequencial simples no transformers (com vLLM e batching contínuo cai de 5x a 10x). Já à beira-leito, na hora da alta, as Camadas 1–2 rodam em milissegundos em CPU e já barram posologia incompleta e siglas ISMP instantaneamente."
• P3: "Estratificar por Camada 2 (E1–E4) e depois avaliar S_doc não cria circularidade?"
  R: "Reconhecemos esse risco na Etapa 0 e aplicamos duas travas: (1) ponderação IPW para reverter qualquer distorção amostral nas médias populacionais; (2) isolamento de S_doc (juiz puro) e confronto final contra dois psiquiatras cegos aos estratos."
""",

    4: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 4 (RETESTE & BF16)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Responde antecipadamente a duas críticas técnicas clássicas de professores de IA:
  (1) "LLMs não são aleatórios/instáveis?" -> NÃO aqui: com temperatura T = 0,0, obtivemos 100,0% de reprodutibilidade exata no teste-reteste (MAE = 0,00; ICC = 1,000) em NF4 e em BF16.
  (2) "Os modelos biomédicos não falharam por causa da quantização em 4 bits (NF4)?" -> NÃO: no piloto em precisão plena BF16 (n = 20), o BioMistral seguiu 0/20 e o OpenBioLLM caiu de 100% para 80% de JSON, descartando NF4 como causa raiz!

2. CONCEITOS DE ENGENHARIA DE LLMs EXPLICADOS DE FORMA INTUITIVA
• O que é Quantização NF4 (4 bits) vs. BF16 (16 bits)?
  - Um LLM de 7 bilhões de parâmetros é uma matriz gigante com 7 bilhões de números decimais (pesos).
  - Em BF16 (Brain Float 16-bit — precisão plena usada no treinamento moderno), cada número ocupa 2 bytes: 7 bilhões × 2 bytes = ~14 GB de memória de vídeo (VRAM), mais o cache de atenção (KV-cache) -> total ~14 a 16,4 GB de VRAM.
  - Em NF4 (NormalFloat 4-bit, via biblioteca bitsandbytes com double quantization), cada peso é mapeado para apenas 4 bits (16 níveis não-uniformes calibrados para a curva normal/gaussiana que os pesos das redes neurais naturalmente seguem!). Resultado: VRAM cai ~2,4x (para ~5,6–6,9 GB), cabendo facilmente em GPUs acessíveis (T4/L4) ou servidores hospitalares modestos.
• O que é Temperatura T = 0,0 (Greedy Decoding)?
  - Quando um LLM gera texto, ele calcula probabilidades para cada próxima palavra (token). Com T > 0 (ex.: 0,7), ele sorteia entre opções prováveis (criativo, mas não reprodutível). Com T = 0,0 (do_sample=False), ele escolhe SEMPRE o token nº 1 mais provável — tornando a auditoria determinística (mesma entrada -> mesma saída, 100% exato no reteste n = 20 × 2).
• Por que BF16 elevou a ancoragem literal (+9,6 a +24,0 p.p.) e reduziu levemente o S_doc do Qwen (89,27 -> 83,17)?
  - Detalhe sutil que mostra domínio profundo: com precisão plena (16 bits), os modelos "lembram" com mais fidelidade as palavras exatas ao copiar citações do texto (Qwen subiu de 81,5% para 91,1% de ancoragem!). Como MAIS achados críticos do Qwen passaram no filtro de ancoragem literal (>= 0,85), esses achados passaram a ser aceitos na Camada 4 e a descontar pontos em D2/trava — tornando o juiz mais rigoroso (83,17 vs. 89,27)!
• Estabilidade do limiar de SequenceMatcher (0,80 vs. 0,85 vs. 0,90):
  - Um avaliador pode perguntar se 0,85 foi "escolhido a dedo". Testamos 0,80 e 0,90 em N = 500: a ancoragem do Qwen variou apenas 1,1 ponto percentual (84,2% -> 83,1%) e do Mistral 1,3 p.p. — provando que o resultado não depende do limiar.

3. COMO MODULAR SUA FALA
• Comece pela pergunta-chave: "Antes das ablações, precisávamos responder duas dúvidas de engenharia: o sistema é determinístico? E a quantização em 4 bits distorceu os resultados?"
• Mostre o gráfico esquerdo: "Em BF16, a memória de vídeo dobra para 2,4x e a ancoragem literal realmente melhora no Qwen (91,1%) e no LLaMA (69,2%)."
• Aponte o gráfico direito (o golpe de mestre): "Mas olhem a aderência JSON à direita: em precisão plena BF16, o BioMistral continua em 0% e o OpenBioLLM até piora de 100% para 80%. Isso descarta a quantização NF4 como causa do colapso biomédico."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Por que vocês não rodaram o benchmark inteiro de 500 notas em BF16 ou usaram modelos maiores (32B / 70B)?"
  R: "Por duas razões objetivas: (1) restrição de hardware acessível — um modelo 70B em 4 bits exige ~40 GB de VRAM, inviável em GPUs hospitalares comuns ou Colab T4/L4; (2) nosso objetivo era testar viabilidade operacional local em 7B–8B NF4 (~6 GB VRAM). O piloto BF16 em n = 20 cumpriu o papel de controle de confundimento — e declaramos expressamente nas limitações que o piloto BF16 não foi estendido para n = 100 nos bypasses."
• P2: "Por que no gráfico da esquerda o Mistral caiu levemente de 50,5% para 46,7% em BF16?"
  R: "Em n = 20, pequenas flutuações de poucos achados geram ±3–4 p.p.; o padrão consistente relevante está no Qwen (+9,6 p.p.), LLaMA (+15,5 p.p.) e OpenBioLLM (+24,0 p.p., embora ainda muito baixo em 36,5%)."
""",

    5: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 5 (ABLAÇÃO ARQ. RQ2)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL — TESTE DE RQ2 / H2)
• Mostra de forma separada e imediata os DOIS efeitos do scaffolding (Ficha de Fatos + checklist + citação literal) na subamostra clínica (n = 50):
  - Painel 1 (Esquerda — Ancoragem Literal): sair do zero-shot para a arquitetura com scaffolding faz o LLaMA quase TRIPLICAR a ancoragem factual (19,1% -> 47,0%; +27,9 p.p.) e eleva o Qwen (69,3% -> 79,0%, chegando a 86,1% no checklist).
  - Painel 2 (Direita — Calibração do Escore S_doc): usar apenas o checklist SEM a Ficha de Fatos gerou efeito teto extremo no Qwen (barra âmbar: 98,8 pts, DP 4,82); ao injetar a Ficha de Fatos + fusão híbrida, o escore recalibrou para 87,0 pts (DP 15,55), aproximando-se da base determinística das Camadas 1–2 (linha verde: 75,06 pts).

2. CONCEITOS DE ML E ARQUITETURA EXPLICADOS
• O que é um Estudo de Ablação (Ablation Study)?
  - "Ablar" significa desligar componentes do sistema um de cada vez (como um ensaio fatorial ou "knockout" em biologia molecular) para provar o que cada peça realmente faz:
    (i) Camadas 1–2 isoladas (linha verde tracejada: 75,06 pts) — só regras determinísticas;
    (ii) Zero-Shot PDQI-9 — LLM recebe o texto puro, sem checklist nem Ficha;
    (iii) Checklist sem Ficha — LLM usa o checklist estruturado, mas SEM a Ficha determinística;
    (iv) Híbrido Completo — Ficha de Fatos + checklist + citações literais + fusão na Camada 4.
• O que é Scaffolding Neuro-Simbólico vs. RAG tradicional?
  - No RAG clássico, recuperam-se trechos por similaridade vetorial (vulnerável a abreviações e negações).
  - No nosso scaffolding neuro-simbólico, a Camada 2 audita objetivamente seções faltantes, 5 campos posológicos, alergias e siglas ISMP, e injeta essa "Ficha de Fatos" verificada no prompt — permitindo ao LLM focar no raciocínio clínico.
• Por que o Checklist sem Ficha inflou o Qwen para 98,79 pts?
  - Sem a Ficha apontando falhas objetivas de BHC ou posologia, o Qwen ficou complacente (sycophancy / efeito teto), encontrando problemas em apenas 6 das 50 notas (DP minúsculo de 4,82). Com a Ficha + fusão, passou a detectar desvios em 23 das 50 notas (média 87,01; DP 15,55).
• A ressalva clínica honesta (Cartão Âmbar — LLaMA zero-shot):
  - No confronto contra os psiquiatras (n = 36), o LLaMA zero-shot teve MAE = 0,39 e QWK = 0,171 — aparentemente bons à primeira vista. Por que isso é um "falso conforto"? Porque ele só ancorou 19,1% das suas citações (81% sem lastro verificável!) e teve correlação ordinal nula (rho = 0,134; p = 0,434): acertou a média próxima de 4 por compressão, sem ordenar quem era melhor ou pior!

3. COMO MODULAR SUA FALA (SUPER INTUITIVO AGORA!)
• Aponte o Painel 1 (esquerda): "Para testar H2, desligamos as peças do pipeline uma por uma. Na ancoragem literal, o scaffolding quase triplica a fidelidade do LLaMA (19% para 47%) e eleva o Qwen (69% para 79%)."
• Aponte o Painel 2 (direita): "E olhem a barra âmbar na direita: usar checklist SEM a Ficha de Fatos faz o Qwen bater no teto de 98,8 pontos. Injetar a Ficha de Fatos recalibra o escore para 87,0 — corrigindo o efeito teto."
• Feche citando a ressalva honesta do LLaMA zero-shot (19,1% de ancoragem).

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Qual a diferença prática entre a Ficha de Fatos de vocês e um RAG?"
  R: "RAG busca fragmentos brutos por similaridade vetorial. Nossa Ficha entrega fatos auditados deterministicamente pela Camada 2 (posologia, siglas ISMP, alergias, seções faltantes), atuando como scaffolding neuro-simbólico."
• P2: "Por que a ancoragem do Qwen foi 86,1% no checklist sem Ficha e 79,0% no híbrido completo?"
  R: "Porque sem a Ficha o Qwen só reportou achados em 6 das 50 notas (quase nada — efeito teto de 98,8 pts!). Quando a Ficha o obrigou a auditar de verdade (23/50 notas com desvios), ele gerou muito mais achados críticos mantendo ainda ~79% de ancoragem em n = 50 (e 83,9% em N = 500)."
""",

    6: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 6 (ABLAÇÃO ENTRADA RQ3)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL — REFUTAÇÃO CLARA DE H3!)
• Responde diretamente à RQ3 / H3 testando 3 formas de alimentar o texto na subamostra n = 50:
  - Painel 1 (Esquerda): full_8k e segmented_payload mantêm alta validade JSON nos modelos gerais (88%–98%), mas o dual_pass_split COLAPSA nos três modelos (4% Qwen; 0% LLaMA e BioMistral) -> H3 REFUTADA!
  - Painel 2 (Direita — Diagnóstico nos Logs): em vez de apenas dizer "deu erro", a telemetria separa DUAS causas raízes completamente diferentes — estouro do teto de saída de 450 tokens em Qwen (48/50) e LLaMA (50/50) vs. falha sintática nativa no BioMistral (hit_max = 0/50)!

2. CONCEITOS DE ENGENHARIA DE CONTEXTO EXPLICADOS
• As 3 representações de entrada testadas:
  1. full_8k (Referência): janela operacional de 8.192 tokens (entrada até ~6.000 tok; saída até 900 tok). Cobre 77,9% do texto bruto (remove apenas blocos administrativos).
  2. segmented_payload (1,5k): recorte truncado em passo único para caber em ~1.500 tokens de texto. Funciona bem em JSON no Qwen (96%) e LLaMA (88%), mas perde quase METADE do sumário (cobre só 54,3%), fazendo a correlação com full_8k cair para r = 0,699 (MAE 5,74 pts)!
  3. dual_pass_split (2×1k): estratégia testada em H3 para modelos de janela 2.048 tokens (como BioMistral) — divide o sumário em 2 passos (Passo 1: D1/D2/D5; Passo 2: Medicações/D3/D4) com Ficha compacta (~113 tok) e max_new_tokens = 450 por passo.
• Por que o teto de 2.048 tokens cria um "dilema geométrico impossível"?
  - Em 2.048 tokens totais (entrada + saída), se o prompt + Ficha compacta + metade da nota psiquiátrica já consomem ~1.550–1.780 tokens, sobram fisicamente apenas ~450 tokens para o modelo escrever o JSON inteiro com citações literais!
  - Resultado nos logs (Painel 2):
    * Barra âmbar (Qwen 96% = 48/50; LLaMA 100% = 50/50): o modelo estava gerando o JSON normalmente, mas bateu no limite max_new_tokens=450 e teve o JSON cortado no meio antes de fechar as chaves!
    * Barra vermelha (BioMistral 100% = 50/50 com hit_max = 0): o BioMistral NEM chegou aos 450 tokens — ele falhou nativamente em produzir sintaxe JSON válida (e mesmo em full_8k ou BF16 seguiu falhando)!

3. COMO MODULAR SUA FALA (SUPER FÁCIL COM OS 2 PAINÉIS!)
• Aponte o Painel 1 (esquerda): "Aqui testamos H3 — se dividir a nota em dois passos (dual_pass_split) salvaria modelos de janela 2k. A área vermelha mostra o colapso total: 4% no Qwen e 0% no LLaMA e no BioMistral. H3 foi refutada."
• Aponte o Painel 2 (direita): "Mas a auditoria dos logs nos deu um diagnóstico cirúrgico em duas cores: em âmbar, Qwen e LLaMA falharam porque 450 tokens de saída cortaram o JSON no meio; em vermelho, o BioMistral teve hit_max = 0 — erro sintático nativo antes mesmo de estourar o limite."
• Feche citando o cartão azul: "O segmented_payload em passo único até salvou o JSON (96% no Qwen), mas enxergando só 54% do prontuário — confirmando que 8k é o patamar mínimo para Psiquiatria."

4. PERGUNTA PROVÁVEL DA BANCA & RESPOSTA
• P: "H3 não falhou apenas porque vocês configuraram errado max_new_tokens = 450?"
• R: "Esse é justamente o achado central do dilema de 2.048 tokens: numa janela física de 2k, prompt + Ficha + metade de uma nota psiquiátrica de 2.000 palavras já ocupam ~1.600 tokens, não deixando espaço físico para 900 tokens de saída JSON! Se aumentarmos a saída, teríamos que cortar ainda mais o texto clínico (como no segmented_payload, que já perdeu quase metade da nota). E no BioMistral, hit_max foi ZERO — ele falhou na sintaxe JSON mesmo dentro dos 450 tokens."
""",

    7: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 7 (DEGRADAÇÃO n = 100)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Duas provas complementares e igualmente valiosas em 100 notas pareadas com Qwen-2.5-7B:
  (1) O pipeline híbrido tem sensibilidade dose-resposta forte para falhas clínicas estruturais, posológicas, ISMP e contradições explícitas (A–D) onde métricas clássicas de NLP (ROUGE-L) são totalmente cegas;
  (2) Os 3 testes adversariais (Bypasses D1–D3) demonstram o limite real de um modelo 7B quantizado em 4 bits quando a Camada 2 não sinaliza o problema — justificando objetivamente a adoção futura de um encoder NLI neural.

2. CONCEITOS ESTATÍSTICOS E EXPERIMENTAIS EXPLICADOS
• O que é Degradação Sintética Pareada?
  - Analogia de laboratório clínico: pegar 100 amostras reais e "dopar" (injetar erros controlados em doses de 5%, 15% e 30%) nos MESMOS 100 sumários, medindo a queda pareada: Delta = Escore_Degradado - Escore_Original.
  - Modalidades de sanidade: Mod. A = apagar atributos de posologia (dose/via/frequência); Mod. B = omitir seções obrigatórias; Mod. C = trocar termos seguros por siglas proibidas ISMP (ex.: DAILY -> QD, units -> U); Mod. D explícita = injetar frase de suspensão medicamentosa no BHC mantendo o fármaco na lista de alta.
• Por que o ROUGE-L ficou travado em 0,985–0,999?
  - ROUGE-L mede a maior subsequência comum de palavras entre o texto degradado e o original. Em um sumário de ~2.000 palavras, trocar "10 mg" por "10.0 mg" ou inserir uma única frase contraditória de suspensão de lamotrigina altera menos de 1% das palavras! Logo, o ROUGE-L fica em 0,99 e diz que os textos são "quase idênticos" — provando matematicamente por que métricas superficiais de n-gramas não servem para segurança clínica. (Só na Mod. B a 30%, quando seções inteiras somem, o ROUGE-L cai para 0,461.)
• Estatísticas do slide traduzidas para linguagem clínica:
  - Teste de Friedman: versão não-paramétrica da ANOVA de medidas repetidas (testa se 5% -> 15% -> 30% produzem queda monotônica nos mesmos 100 documentos). Em A–C deu p < 0,0001. Na Mod. D explícita deu p = 0,249 NÃO porque falhou, mas porque a TRAVA DE SEGURANÇA já disparou e saturou a queda logo em 5% (-14,96 pts vs. -15,98 em 30%)!
  - Tamanho de efeito d_z (Cohen pareado): média das diferenças dividida pelo desvio-padrão das diferenças. Em clínica/psicometria, |d_z| >= 0,8 já é efeito GRANDE; aqui variou de -0,89 a -2,11!
  - p_Holm (correção de Holm-Bonferroni): ajuste contra inflação de erro tipo I (falsos positivos) ao testar múltiplas comparações simultâneas.
• Os 3 Bypasses Regex (D1–D3) + O Artefato Experimental do Injetor:
  - Desenhamos propositalmente 3 erros sutis SEM as palavras-gatilho dos regexes da Camada 2:
    * Bypass D1 (Paráfrase): descreve a suspensão do fármaco com redação clínica indireta sem usar os verbos da regex;
    * Bypass D2 (Dose silenciosa): altera o valor numérico da dose entre BHC e alta mantendo os 5 campos posológicos preenchidos;
    * Bypass D3 (Siglas não-ISMP): injeta siglas ambíguas fora da tabela ISMP (CPZ, BT, TIW, LiCO3).
  - Resultado: sem o alerta da Camada 2 na Ficha, o Qwen 7B NF4 NÃO penalizou nenhum dos três (p_Holm = 1,0).
  - Mais ainda: descobrimos um ARTEFATO DO INJETOR! Em ~15% das notas que não tinham cabeçalho formal "Brief Hospital Course:", o script injetou esse cabeçalho para inserir a frase sintética. Com isso, a Camada 1 passou a pontuar a presença do BHC (+2,82 a +3,19 pts), fazendo a nota degradada subir levemente (barras negativas no gráfico direito)! Reportar esse artefato demonstra auditoria científica exemplar.

3. COMO MODULAR SUA FALA
• Painel esquerdo: "Vejam as curvas limpas de dose-resposta em A, B e C, enquanto o ROUGE-L fica cego em 0,99. Na Mod. D explícita, a trava atua imediatamente já em 5% (-15 pts) e o pipeline híbrido (-16 pts) supera tanto as regras isoladas (-7,2) quanto o LLM isolado (-12,6)."
• Painel direito: "Mas não ficamos só no cenário fácil — testamos 3 bypasses desenhados para driblar nossas regexes. Aqui está o achado negativo mais importante de engenharia: sem o aviso da Camada 2, o modelo 7B em 4 bits deixou passar os três, agravado por um artefato do nosso injetor no cabeçalho BHC. Isso aponta cirurgicamente onde precisamos de um encoder NLI neural."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1 (A PERGUNTA MAIS PERIGOSA DA BANCA!): "Se o Qwen 7B não detectou NADA nos 3 bypasses sem a regex avisar, para que serve o LLM no pipeline?"
  R (Estruturada em 3 pilares firmes): "Excelente ponto — esse achado negativo delimita exatamente o papel atual de um 7B em 4 bits, mas não elimina sua utilidade por três motivos medidos nos dados: (1) Na Mod. D explícita, as regras sozinhas caem só -7,16 pts, enquanto o Híbrido cai -15,98 pts — o LLM amplifica e contextualiza o sinal clínico; (2) Regras determinísticas não avaliam organização/clareza (D5), coerência narrativa (D2) nem resolvem negações em red flags (8/157 negados no regex, onde o Qwen desambigua via citação literal com 83,9% de ancoragem); (3) A falha nos bypasses define a prioridade nº 1 de evolução arquitetural: trocar a triagem por regex da Camada 2 por um encoder NLI neural leve (como DeBERTa clínico)."
• P2: "Por que vocês não colocaram um NLI neural (DeBERTa) desde o início?"
  R: "Na primeira arquitetura priorizamos CPU local ultraleve e 100% explicável (14 classes alergênicas + padrões de suspensão). Foram exatamente esses testes adversariais que comprovaram empiricamente a necessidade do upgrade para NLI neural na próxima versão."
""",

    8: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 8 (VIÉS MEDJUDGE)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Cumpre diretamente a exigência da revisão MedJUDGE (Li et al., 2026 — que mostrou que 73,5% dos estudos de LLM-as-a-Judge em saúde omitem testes de viés!).
• Mostra um resultado duplo e muito sofisticado:
  - No Eixo (a) (padding neutro, n = 100), o pipeline passa no teste de equivalência TOST na MÉDIA (+0,096 pts; p = 0,008), porém esconde instabilidade local em casos extremos (máx. 75,2 pts);
  - No Eixo (b) (correlação parcial controlada pela qualidade real dada pelos psiquiatras, n = 37 e n = 50), APENAS as Camadas 1–2 determinísticas são livres de viés de extensão (p = 0,370), enquanto Mistral, OpenBioLLM e o Subcomitê penalizam sistematicamente sumários mais longos!

2. CONCEITOS ESTATÍSTICOS EXPLICADOS (COM ANALOGIA FARMACOLÓGICA!)
• O que é o Teste TOST (Two One-Sided Tests — Teste de Equivalência)?
  - Analogia médica DIRETA: é exatamente o mesmo teste usado pela ANVISA/FDA em ensaios de BIOEQUIVALÊNCIA de medicamentos genéricos!
  - Num teste t comum, "p > 0,05" NÃO prova que dois tratamentos são iguais (pode significar apenas falta de poder estatístico — "ausência de evidência não é evidência de ausência").
  - No TOST, você inverte as hipóteses: define a priori uma margem de equivalência clínica (aqui, ±3,0 pontos em 100) e faz dois testes unilaterais. Quando p < 0,05 no TOST (aqui p = 0,008 no Híbrido), você PROVA estatisticamente que a deriva média está dentro da margem segura de ±3,0 pontos!
• O que foi o Padding Neutro (+311 palavras administrativas)?
  - Injetamos ~311 palavras de texto administrativo neutro (sem alterar nada clínico: nem medicação, nem evolução, nem diagnóstico) em 100 notas e rodamos tudo de novo. Se o juiz não tiver viés de tamanho, a nota deveria ficar igual.
  - Por que houve salto máximo de 75,2 pontos se a média foi +0,096? Porque 70% das notas variaram <= ±3 pts, mas em poucas notas de fronteira, adicionar 311 palavras deslocou o orçamento de tokens da janela 8k ou fez um único achado cruzar o gatilho BINÁRIO da trava de segurança (ou erro JSON), criando um degrau discreto! Isso justifica o uso de comitê por mediana + revisão humana.
• O que é Correlação Parcial de Spearman (Eixo b) e por que ela é tão inteligente?
  - Se você fizer uma correlação simples entre tamanho do sumário e nota, o resultado fica confundido (confounding): sumários mais longos podem ser de pacientes mais graves ou simplesmente mais completos!
  - A correlação PARCIAL remove matematicamente o efeito da qualidade real (consenso dos psiquiatras em n = 37 e P1 em n = 50). Ela responde: "Comparando dois sumários que os PSIQUIATRAS consideraram igualmente bons, o modelo dá nota diferente só porque um tem mais palavras?"
  - Resposta nos dados: Camadas 1–2 -> NÃO (+0,154, p = 0,370 — livre de viés). Qwen (-0,282, p = 0,100) e LLaMA (-0,289, p = 0,108) ficaram não significativos. Já Mistral (-0,502, p = 0,002), Subcomitê (-0,406, p = 0,014) e OpenBioLLM (-0,348, p = 0,038) PENALIZARAM sumários mais longos!

3. COMO MODULAR SUA FALA
• Comece conectando com a lacuna da Parte 1: "A revisão MedJUDGE mostrou que quase 3/4 dos estudos em saúde não testam viés. Nós auditamos viés de extensão em dois eixos."
• Painel esquerdo: "No padding neutro (Eixo a), passamos no teste de equivalência TOST na média (+0,096 pontos, p = 0,008), mas fazemos questão de reportar a instabilidade de cauda (máximo de 75,2 pontos)."
• Painel direito: "No Eixo b, controlando pela nota dos psiquiatras, só as Camadas 1–2 ficaram isentas de viés; Mistral, OpenBioLLM e o Subcomitê penalizaram sumários mais extensos."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Como confiar numa ferramenta que varia 75,2 pontos ao adicionar texto administrativo neutro?"
  R: "Reportar esse máximo ao lado do TOST é exatamente a nossa transparência metodológica. Na média não há viés direcional (+0,096 pts; 70% dentro de ±3 pts), mas em casos limítrofes de uma única instância, deslocar 311 tokens pode disparar ou desligar a trava binária (que rebaixa para Nível III) ou causar falha pontual de JSON. É justamente por essa sensibilidade de degrau que defendemos comitê por mediana + quórum e supervisão humana, nunca autonomia."
• P2: "Na literatura geral, LLMs costumam ter viés POSITIVO para textos longos (verbosity bias). Por que aqui o viés no Eixo (b) foi NEGATIVO?"
  R: "Excelente observação! Em respostas curtas de chat, LLMs preferem textos mais longos. Já em sumários psiquiátricos longos (~2.000 a 4.000+ palavras sob janela 8k), quanto maior o prontuário, maior a diluição de atenção ('lost in the middle'), maior o corte pela compressão seletiva e maior a probabilidade de acumular achados negativos — gerando penalização sistemática de extensão nos juízes LLM, mas NÃO nas Camadas 1–2 determinísticas."
""",

    9: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 9 (PAINEL A: P1 vs P2)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Apresenta o padrão-ouro humano antes de confrontar as IAs: dois psiquiatras experientes (CFM > 10 anos) sob duplo cegamento alcançaram concordância global razoável/moderada (QWK = 0,355; Spearman rho = 0,369, p < 0,0001; 84,9% dentro de ±1 ponto; 0,0% N/A), liderada por D1 (0,521) e D5 (0,357), enquanto D4 concentrou 17 das 23 divergências > 1 ponto devido ao mascaramento HIPAA ('___').

2. CONCEITOS ESTATÍSTICOS E METODOLÓGICOS EXPLICADOS
• Por que houve 50 notas no P1 e 37 no P2 — e para que serve o Teste de Mann-Whitney (p >= 0,070)?
  - P1 concluiu todas as 50 notas (mediana 10,7 min/nota); P2 concluiu 37 notas (mediana 21,2 min/nota), gerando 37 pares completos (37 × 5 dimensões = 185 pares dimensionais).
  - Crítica óbvia de qualquer banca médica/estatística: "E se as 13 notas que P2 não avaliou fossem sistematicamente mais longas ou piores (viés de atrito / attrition bias)?"
  - Para testar isso, rodamos Mann-Whitney (teste não-paramétrico que compara dois grupos independentes) entre os 37 casos pareados e os 13 exclusivos de P1 em extensão, estrato e escores -> p >= 0,070 (nulo!), indicando ausência de viés de atrito detectável!
• O que mede CADA métrica da tabela (para você explicar sem gaguejar!):
  1. QWK (Quadratic Weighted Kappa — métrica primária do SAP): mede concordância ordinal descontando o acaso, penalizando erros ao quadrado (divergir em 2 pontos pesa 4x mais que divergir em 1 ponto). CUIDADO: sofre do "paradoxo do Kappa" quando há efeito teto! Olhe D3: 89,2% de acordo em ±1 ponto e MAE baixíssimo (0,49), mas QWK só 0,279 porque ambos deram quase sempre nota 4 ou 5 (acaso esperado altíssimo!).
  2. ICC(2,1) (Intraclass Correlation Coefficient — modelo two-way random, concordância absoluta): versão contínua da concordância absoluta; aqui acompanhou quase exatamente o QWK (0,357 vs. 0,355).
  3. Alfa de Krippendorff (alpha): métrica de confiabilidade muito sensível a viés sistemático de nível (um avaliador sistematicamente mais rigoroso que o outro). Por isso em D4 ficou NEGATIVO (-0,224): P1 deu média 2,86 e P2 deu média 3,92 (deslocamento sistemático de 1,06 ponto!).
  4. Spearman rho: mede apenas correlação de RANKING (ordenação relativa), ignorando se um médico dá notas sistematicamente mais altas que o outro.
  5. MAE (Mean Absolute Error): erro médio na própria escala 1–5 (0,72 global; apenas 0,49 em D3 e 0,54 em D5).
  6. Agr. ±1 pt: percentual de casos em que P1 e P2 diferiram em no máximo 1 ponto na escala 1–5 (100,0% em D5! 91,9% em D1!).
• Por que D4 teve tanta divergência (17/37 casos > 1 pt)?
  - D4 avalia "Orientações pós-alta, funcionalidade e sinais de alarme". No MIMIC-IV, a seção Followup Instructions vem mascarada por '___' em 492/500 notas (desidentificação HIPAA de nomes de médicos, telefones e datas de consulta)! Embora ambos tenham recebido a diretriz de não penalizar '___', sem um piloto prévio de calibração conjunta, P1 foi mais rigoroso diante da falta de plano explícito (média 2,86) e P2 mais benevolente (média 3,92).

3. COMO MODULAR SUA FALA
• Destaque primeiro o rigor do protocolo (faixa verde): 0% N/A, duplo cegamento total, ~11 a 21 minutos de leitura médica por sumário, e Mann-Whitney nulo descartando viés de atrito.
• Aponte o gráfico à direita (mais visual que ler a tabela inteira): "D1 (0,521) e D5 (0,357, com 100% em ±1 ponto) tiveram os melhores acordos; D3 sofreu efeito teto (MAE 0,49); e D4 explica quase toda a divergência global (17/23 casos > 1 pt) por conta dos campos mascarados por '___'."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Um QWK global de 0,355 entre dois psiquiatras não mostra que a rubrica D1–D5 não é confiável?"
  R: "Mostra exatamente o que a literatura de avaliação holística de notas longas sem calibração piloto reporta — e assumimos com transparência que D1–D5 é uma rubrica ad hoc sem validação psicométrica prévia (inspirada em PDQI-9, PDSQI-9, CareTransition-Audit e Williams 2025). Notem que o problema foi localizado, não generalizado: D1 atingiu 0,521, D5 teve 100% em ±1 ponto e D3 teve MAE de 0,49. O global caiu especificamente por D4 (deslocamento de 1,06 pt sobre seguimento mascarado '___'), definindo nossa recomendação nº 1: sessão piloto de calibração + 3º psiquiatra adjudicador."
• P2: "Por que apenas n = 50 / n = 37 notas? Isso tem poder estatístico?"
  R: "Tratamos como referência clínica exploratória — exatamente o mesmo tamanho de amostra do CareTransition-Audit (Dasula et al., 2026, n = 50 no MIMIC-IV, que aliás teve só 1 médico avaliador). Com 87 leituras médicas completas de 11 a 21 min cada (~24 horas líquidas de psiquiatras seniores), temos poder para detectar diferenças amplas de calibração, exigindo cautela em diferenças finas — por isso reportamos todos os ICs de 95%."
""",

    10: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 10 (PAINEL B: SISTEMAS)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL — O ACHADO CENTRAL DO ARTIGO!)
• Confronta TODOS os sistemas automatizados contra os psiquiatras em n = 37 (consenso pareado) e n = 50 (sensibilidade P1).
• Dois lados indissociáveis deste resultado:
  (A) CAUTELA OBRIGATÓRIA: na métrica primária contínua arredondada (QWK), os ICs de 95% de TODOS os sistemas incluíram zero (Camadas 1–2 = 0,000; LLMs <= 0,158) — logo, NÃO afirmamos concordância clínica robusta nesse critério.
  (B) LIDERANÇA EMPÍRICA DAS CAMADAS 1–2: nas métricas contínuas (MAE 0,44 vs. 0,67–0,82; acordo ±1 = 91,9%; D4 rho = 0,380, p = 0,020), no QWK de piso discreto (0,268) e na sensibilidade em n = 50 (QWK = 0,291; rho = 0,381, p = 0,006), as Camadas 1–2 determinísticas SUPERARAM todos os juízes LLM 7B–8B em ICL!

2. CONCEITOS ESTATÍSTICOS CRUCIALÍSSIMOS (A EXPLICAÇÃO QUE IMPRESSIONA A BANCA!)
• Como projetamos S_doc (0–100) para a escala Likert dos médicos (1–5)?
  - Fórmula linear exata: y_Likert = 1 + 0,04 * S_doc (assim: 0 -> 1,0; 50 -> 3,0; 75 -> 4,0; 100 -> 5,0). Sem nenhum ajuste de curva sobre os dados médicos (zero data leakage!).
• PERGUNTA DE OURO: "Como as Camadas 1–2 tiveram QWK primário = 0,000 em n = 37, mas MAE = 0,44, QWK_piso = 0,268 e QWK = 0,291 em n = 50?!"
  DOMINE ESSA EXPLICAÇÃO EM 4 PASSOS SIMPLES:
  1. Em n = 37, o consenso é a MÉDIA de dois inteiros (P1 e P2), gerando muitos SEMI-INTEIROS (como 3,5 e 4,5).
  2. A regra padrão de arredondamento do Python/IEEE 754 (np.round(), "round-half-to-even") arredonda tanto 3,5 -> 4 quanto 4,5 -> 4! Como 64,9% da amostra já estava nos estratos altos E3–E4 (média ~4,0), quase toda a referência humana arredondada colapsou numa única categoria ("4")!
  3. Quando quase tudo cai na mesma nota ("4"), a concordância esperada ao acaso (P_e) explode e o denominador do Kappa (1 - P_e) entra em colapso — é o famoso PARADOXO DE TETO/PREVALÊNCIA DO KAPPA!
  4. Quando removemos esse colapso usando:
     - a discretização conservadora pelo piso floor((r1+r2)/2) (que separa 3,5 -> 3 de 4,5 -> 4): QWK_piso sobe para 0,268 nas Camadas 1–2 (líder!);
     - OU as notas inteiras originais de P1 em n = 50 (sem semi-inteiros!): Camadas 1–2 atingem QWK = 0,291, rho = 0,381 (p = 0,006) e MAE = 0,46!
     - E nas métricas contínuas (que não sofrem arredondamento!), Camadas 1–2 têm metade do erro dos LLMs (MAE 0,44 vs. 0,67–0,82) e 91,9% em ±1 ponto!
• O que é ICL (In-Context Learning) vs. Fine-Tuning Supervisionado (QLoRA + DPO)?
  - ICL = ensinar o modelo apenas com instruções no prompt, sem alterar os pesos da rede neural.
  - Nosso achado replica exatamente a literatura internacional: Croxford et al. (2025) observaram que LLaMA-3.1-8B em zero-shot/ICL tinha ICC baixo (0,332) e só subiu para 0,560 após ajuste fino supervisionado (QLoRA + DPO); Dasula et al. (2026) obtiveram kappa = 0,226 com Qwen-2.5-7B em ICL no MIMIC-IV; e CliniBench (2025) também mostrou a solidez de sistemas determinísticos frente a LLMs compactos não calibrados.

3. COMO MODULAR SUA FALA
• Comece com transparência absoluta (cartão âmbar): "Primeiro, a cautela obrigatória: na métrica primária QWK com arredondamento de semi-inteiros, o IC de 95% cruzou zero em todos os sistemas devido ao efeito teto perto da nota 4."
• Aponte os dois gráficos verdes no topo: "Mas vejam o que acontece quando olhamos o erro absoluto (MAE) à esquerda e a ordenação ordinal à direita (incluindo n = 50 sem semi-inteiros): as Camadas 1–2 determinísticas lideram todas as métricas — MAE de 0,44, 91,9% em ±1 ponto e correlação significativa em n = 50 (rho = 0,381, p = 0,006)."
• Feche conectando com Croxford e Dasula: "Isso não é uma surpresa isolada — confirma exatamente o estado da arte sobre limites de LLMs 7B–8B em ICL sem fine-tuning supervisionado."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Se as Camadas 1–2 ganharam dos LLMs e o QWK primário cruzou zero, isso não invalida o uso de LLMs no projeto?"
  R: "Pelo contrário — esse é o achado científico mais valioso e honesto do artigo! Em ciência, descobrir empiricamente que regras determinísticas auditáveis superam LLMs compactos em ICL (sem fine-tuning) é uma contribuição concreta que evita o hype acrítico de usar LLM para tudo. Os LLMs 7B–8B continuam tendo papel complementar claro (desambiguar negações em red flags, gerar citações literais auditáveis e amplificar contradições explícitas), mas a base de pontuação mais estável hoje é determinística — e o próximo passo lógico para elevar os LLMs é QLoRA+DPO sobre consensos adjudicados."
• P2: "Por que vocês não fizeram QLoRA + DPO logo neste trabalho?"
  R: "Porque nossa base clínica anotada tem n = 50 sumários. Se treinássemos QLoRA+DPO sobre esses 50 casos, consumiríamos o único padrão-ouro independente disponível e geraríamos data leakage (ou ficaríamos sem conjunto de teste). Manter ICL preservou a integridade estatística da validação."
""",

    11: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 11 (DISCUSSÃO & DUA)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Traduz os resultados quantitativos em mecanismos clínicos concretos (via 4 vinhetas sintéticas compatíveis com o DUA), delimita com precisão filosófica/epistêmica o que o sistema PODE e NÃO PODE afirmar (Taxonomia em 4 níveis), e explica tecnicamente por que benchmarks como MedFactEval atingiram kappas maiores.

2. CONCEITOS-CHAVE PARA DOMINAR AQUI (SUA FORÇA COMO MÉDICO!)
• Por que "Vinhetas Sintéticas"?
  - O DUA do PhysioNet proíbe copiar trechos literais de pacientes do MIMIC-IV em artigos ou slides públicos. Vinhetas sintéticas reconstroem fielmente os 4 padrões empíricos observados sem expor nenhum paciente real:
    * Q1 (Negação): mostra o papel COMPLEMENTAR real do Qwen — onde o regex dispara falso positivo em "denies active suicidal ideation" (8/157 casos), o Qwen lê o contexto e desambigua pela citação literal!
    * Q2 (Contradição): mostra a TRAVA NÃO-COMPENSATÓRIA funcionando — um sumário impecavelmente redigido que suspende lítio no BHC mas mantém lítio na prescrição de alta é obrigatoriamente rebaixado ao Nível III (evitando que "boa ortografia" esconda risco letal!).
    * Q3 (Extensão > 3.500 pal.): mostra na prática o valor do SCAFFOLDING (Ficha de Fatos) evitando que o LLM se perca em notas gigantescas.
    * Q4 (Mascaramento '___'): mostra o impacto humano real do mascaramento HIPAA no MIMIC-IV causando 45,9% de divergência > 1 ponto em D4.
• Taxonomia em 4 Níveis Epistêmicos (seu escudo contra perguntas fora de escopo!):
  - Nível 1 (Inconsistência Textual): formato/sintaxe -> Camadas 1–2 resolvem com altíssima especificidade (siglas ISMP, dose/via/frequência).
  - Nível 2 (Inconsistência Documental): contradição lógica INTERNA ao texto do sumário -> Camada 3 + Trava.
  - Nível 3 (Inconsistência Clínica): saber se o psiquiatra escolheu o medicamento certo segundo diretrizes médicas -> exige especialista humano (FORA do escopo do pipeline!).
  - Nível 4 (Assimetria Contextual — Hegselmann et al., 2024): o sumário de alta é um RESUMO, não o prontuário inteiro! Um exame ou discussão de risco pode existir na evolução diária e não ter sido copiado no sumário. Logo, uma falha documental não prova automaticamente falha assistencial.
• Por que MedFactEval (Grolleau et al., 2026) obteve kappa = 0,75–0,81 enquanto aqui o acordo foi menor?
  - Comparação justa de complexidade:
    * MedFactEval: 10 modelos de FRONTEIRA (muito maiores/proprietários) respondendo perguntas BINÁRIAS (Sim/Não) sobre 3 fatos já PRÉ-EXTRAÍDOS!
    * Nosso estudo: modelos abertos compactos (7B–8B) pontuando escalas ORDINAIS (1–5) em 5 dimensões sobre sumários psiquiátricos INTEGRAIS, 32,9% mais longos que a clínica geral e cheios de mascaramento '___'.

3. COMO MODULAR SUA FALA
• Use Q1 e Q2 rapidamente para dar "cor clínica" aos gráficos anteriores (um médico falando de lítio e ideação suicida negada prende imediatamente a atenção da banca!).
• Reforce a Taxonomia em 4 níveis: "Como médico, fiz questão de separar rigorosamente qualidade documental de qualidade do cuidado clínico — nosso sistema atua nos níveis 1 e 2."
• Feche com o quadro do MedFactEval para mostrar domínio comparativo da literatura de 2025/2026.

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Como vocês garantem que um sumário bem pontuado teve um bom atendimento clínico?"
  R: "Não garantimos — e essa delimitação epistêmica (Níveis 3 e 4) é intencional! O sumário isolado tem assimetria contextual frente ao prontuário completo. Nosso pipeline audita integridade documental e segurança da transição (Níveis 1 e 2), nunca conduta médica."
• P2: "Nos 8/157 casos negados em red flags (Q1), o regex da Camada 2 não dispara a trava de segurança injustamente?"
  R: "Não! Um red flag lexical NUNCA aciona a trava de segurança na Camada 4 — ele entra apenas em D4 (peso 0,15) e vai na Ficha de Fatos para que o LLM (ou o médico) desambigue a negação. E acoplar NegEx/ConText na Camada 2 resolve isso na origem."
""",

    12: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 12 (H1–H3 & LIMITAÇÕES)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL)
• Mostra maturidade e honestidade científica raras em dissertações/artigos: fecha objetivamente cada uma das 3 hipóteses levantadas na Parte 1 (Slide 9) sem maquiar resultados — H1 e H2 parcialmente confirmadas, H3 refutada — e assume com transparência as 5 limitações estruturais do estudo.

2. REVISÃO CIRÚRGICA DE CADA VEREDICTO E LIMITAÇÃO (PARA DEFENDER COM SEGURANÇA)
• H1 (Camadas Determinísticas) -> PARCIALMENTE CONFIRMADA:
  - Confirmado: alta detecção em Mod. A–C (p < 0,0001; d_z até -2,11), isenção total de viés de extensão (p = 0,370), liderança clínica em MAE (0,44), QWK_piso (0,268) e n = 50 (QWK 0,291; rho = 0,381).
  - Por que "Parcialmente"? Porque o QWK primário contínuo cruzou zero (efeito escala/teto) e houve as perdas previstas em MSE/PPH embutidos na narrativa (~60%), negações sem NegEx (8/157) e nos bypasses semânticos D1–D3.
• H2 (Scaffolding: Ficha + Citações Literais) -> PARCIALMENTE CONFIRMADA:
  - Confirmado: elevou drasticamente a ancoragem literal (até +27,9 p.p. no LLaMA), corrigiu o efeito teto do checklist isolado (98,79 -> 87,01) e potencializou a detecção na Mod. D explícita (-15,98 vs. -7,16).
  - Por que "Parcialmente"? Porque não produziu QWK clínico significativo em ICL nem impediu viés negativo de extensão em Mistral, OpenBioLLM e Subcomitê — e expôs que citação literal boa nem sempre equivale a calibração clínica (OpenBioLLM como extremo oposto).
• H3 (Dual-Pass Split sob 2.048 tokens) -> REFUTADA:
  - Colapsou em JSON (4% Qwen; 0% LLaMA e BioMistral) por estouro de max_new_tokens=450 e falha sintática nativa (mantida em BF16), sendo superado pelo segmented_payload (96% no Qwen).
• Como defender cada uma das 5 limitações sem parecer "fraqueza":
  1. Truncamento DEFLATE (5,90% = 19.579 notas finais do espelho local): o subject_id no MIMIC-IV é atribuído aleatoriamente na desidentificação, e a fração de Psiquiatria ficou estável (~2,28% vs. ~2,15% do total oficial) — declaramos por rastreabilidade total do funil!
  2. Avaliação clínica (n = 37; 2 coautores sem 3º adjudicador): seguimos o guideline FUTURE-AI (Lekadir et al., 2025) declarando que os psiquiatras são coautores, mantendo duplo cegamento rigoroso e reportando integralmente a divergência em D4.
  3. Construto ad hoc (D1–D5 e S_doc sem validação psicométrica): transparência evita alegações falsas de "PDQI-9 validado".
  4. Perturbações sintéticas + artefato BHC nos bypasses: nós mesmos auditamos e descobrimos o artefato do injetor em vez de aceitar os números cegamente!
  5. Escopo experimental (prompt único, BF16 n = 20, max_new_tokens=450, sem CFG): delimita exatamente o que foi testado e cria a ponte direta para o Slide 12.

3. COMO MODULAR SUA FALA
• Sugestão de fala natural para a tabela (~40 s): "Voltando às três hipóteses do início: as regras determinísticas fizeram bem o que se esperava delas — pegaram as falhas explícitas e ficaram mais próximas dos psiquiatras —, mas não leem o que está implícito na narrativa. A Ficha de Fatos fez os modelos citarem o texto com muito mais fidelidade, mas isso não bastou para aproximá-los do julgamento clínico. E a divisão em duas passagens simplesmente não coube em 2 mil tokens — essa hipótese caiu."
• Transição para as limitações (~30 s): "Essas conclusões têm fronteiras claras. Do lado dos dados: um único hospital americano, dois avaliadores sem desempate e um instrumento ainda não validado. Do lado do desenho: erros sintéticos, um único prompt e um piloto BF16 pequeno. São exatamente esses pontos que orientam os próximos passos."

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Se H1 e H2 foram só parcialmente confirmadas e H3 foi refutada, qual foi a contribuição real do trabalho?"
  R: "A contribuição é exatamente construir o primeiro pipeline e benchmark reprodutível em Psiquiatria no MIMIC-IV sob DUA que testa hipóteses com rigor estatístico: (1) provou que modelos biomédicos ajustados em QA podem colapsar como juízes estruturados mesmo em BF16; (2) refutou o Dual-Pass em janelas 2k; (3) cumpriu a auditoria de viés MedJUDGE expondo viés negativo de extensão em LLMs; e (4) demonstrou em validação duplo-cega com psiquiatras que, sem fine-tuning, regras determinísticas superam juízes 7B–8B em ICL."
• P2: "O truncamento de 5,90% (DEFLATE) não introduziu viés de seleção?"
  R: "Os 312.215 registros válidos cobrem 94,10% do arquivo sequencial por subject_id — que no MIMIC-IV é randomizado na desidentificação — preservando a proporção de Psiquiatria (~2,28%). Ainda assim, como não foi possível verificar a cauda corrompida, registramos explicitamente como limitação."
""",

    13: """====================================================================
GUIA DE ESTUDO, CONCEITOS E ARGUMENTAÇÃO — SLIDE 13 (CONCLUSÃO & FUTURO)
====================================================================

1. O QUE ESTE SLIDE PROVA (TESE CENTRAL DE FECHAMENTO)
• Entrega uma conclusão cientificamente blindada e clinicamente responsável:
  - Sem ajuste fino supervisionado sobre consenso clínico adjudicado, regras determinísticas auditáveis (Camadas 1–2) oferecem a base mais estável (menor MAE, sem viés de extensão), enquanto modelos compactos bem instruídos como Qwen-2.5-7B-Instruct atuam em papel complementar (negações e citações literais).
  - Posicionamento operacional inegociável: recurso de APOIO À TRIAGEM DOCUMENTAL CONDICIONADO À REVISÃO HUMANA — jamais um avaliador clínico autônomo.
  - Cada um dos 5 Trabalhos Futuros resolve diretamente uma limitação medida nos slides anteriores!

2. GLOSSÁRIO TÉCNICO DOS 5 TRABALHOS FUTUROS (PARA EXPLICAR COM DOMÍNIO!)
• 1. Consenso Clínico Adjudicado Externo:
  - Fazer primeiro um pequeno piloto conjunto de calibração entre os avaliadores (alinhando critérios principalmente em D4 sobre campos mascarados) e incluir um 3º psiquiatra independente ("adjudicador") para resolver casos com divergência > 1 ponto — padrão-ouro em pesquisa clínica.
• 2. Encoder NLI Neural (ex.: DeBERTa) + NegEx/ConText na Camada 2:
  - O que é um Encoder NLI (Natural Language Inference)? É um modelo neural pequeno e especializado (~100M–400M parâmetros, roda até em CPU!), treinado especificamente para ler um PAR de frases (Premissa = trecho do BHC; Hipótese = prescrição de alta) e classificar em 3 rótulos: Entailment (consistente), Neutral (neutro) ou Contradiction (contradição). Diferente de regex, ele entende PARÁFRASES clínicas e divergências de dose (resolvendo os Bypasses D1–D2 do Slide 6!).
  - O que é NegEx / ConText? Algoritmo clássico de NLP clínico baseado em gatilhos e escopo sintático que detecta se um sintoma/alerta está NEGADO ("denies suicidal ideation"), HISTÓRICO ("prior attempt 5 years ago") ou de FAMILIAR — zerando os falsos positivos em red flags (8/157).
• 3. Decodificação CFG (Context-Free Grammar / Grammar-Constrained Decoding) + Correção do Injetor:
  - O que é CFG na inferência de LLMs? Durante a geração token a token (em motores como Outlines, vLLM ou llama.cpp), uma máquina de estados deriva da gramática do esquema JSON e coloca probabilidade ZERO em qualquer token que quebraria a sintaxe JSON ou um enum permitido! Resultado: garante 100% de JSON válido e 0% de UNKNOWN por construção matemática (eliminando as falhas de LLaMA e BioMistral).
  - Correção do injetor: impedir que a injeção sintética dos bypasses adicione cabeçalho BHC onde não existia.
• 4. Alinhamento Supervisionado (QLoRA + DPO):
  - QLoRA (Quantized Low-Rank Adaptation): técnica de fine-tuning eficiente que mantém os pesos do modelo base congelados em 4 bits e treina apenas pequenas matrizes adaptadoras ("de baixo posto") sobre exemplos rotulados — cabe em 1 GPU acessível!
  - DPO (Direct Preference Optimization): etapa seguinte que treina o modelo com pares "avaliação preferida (alinhada ao consenso médico) vs. avaliação rejeitada (ex.: nota inflada no teto)", corrigindo a calibração sem a complexidade do RLHF clássico. Foi exatamente essa receita que fez Croxford et al. (2025) subirem o ICC do LLaMA-3.1-8B de 0,332 para 0,560!
• 5. Validação Multicêntrica em PT-BR no SUS:
  - Adaptação necessária para hospitais brasileiros (ver pergunta P1 abaixo).

3. COMO MODULAR SUA FALA (FECHAMENTO DE ALTO IMPACTO)
• Leia a ideia central (caixa azul) com voz calma e firme — mostrando postura de pesquisador maduro que não exagera resultados.
• Destaque a caixa verde ("Posicionamento Operacional"): como médico, essa frase ("apoio à triagem documental sob revisão humana, não avaliador autônomo") dá enorme credibilidade ética e técnica.
• Conecte os 5 trabalhos futuros em 30 segundos ("cada item aqui nasce diretamente de um achado medido nos slides anteriores") e encerre agradecendo com o link do GitHub.

4. PERGUNTAS PROVÁVEIS DA BANCA & RESPOSTAS
• P1: "Se quisermos rodar esse sistema amanhã em um hospital do SUS no Brasil, o que quebraria imediatamente?"
  R: "Quatro pontos exatos: (1) o Parser v2 usa âncoras em inglês do BIDMC/MIMIC-IV, enquanto o Brasil varia entre AGHU, MV e Tasy; (2) dicionários de posologia, alergias e siglas precisam migrar para ANVISA / ISMP Brasil em português (ex.: '1 cp VO 12/12h' vs. 'PO BID'); (3) Kim et al. (2025) mostraram mais que o dobro de alucinações em notas psiquiátricas fora do inglês (30,2% vs. 13,4%), exigindo recalibração do grounding; e (4) necessidade de corpus local com aprovação de CEP brasileiro."
• P2: "Se você tivesse mais 3 meses no mestrado, qual desses 5 trabalhos futuros atacaria primeiro?"
  R: "Duas frentes em paralelo: em engenharia, ativar decodificação CFG + acoplar um encoder NLI neural (DeBERTa clínico) e NegEx na Camada 2, o que resolve de imediato erros JSON e bypasses D1–D3; em validação clínica, calibrar a rubrica D4 com um 3º psiquiatra adjudicador externo para formar um padrão-ouro limpo que finalmente permita testar QLoRA + DPO sem data leakage."
""",
}
