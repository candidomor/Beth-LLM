# Guia de Anotação Clínica Cega - Padrão Ouro de Psiquiatria (Artigo SBC)
## Avaliação de Qualidade de Sumários de Alta Hospitalar Psiquiátricos (MIMIC-IV-Note)

> [!IMPORTANT]
> **TERMO DE GOVERNANÇA E CONFIDENCIALIDADE (PhysioNet DUA & CITI Program):**
> As planilhas `anotacao_cega_medico_1.csv` e `anotacao_cega_medico_2.csv` contêm texto clínico real derivado do banco de dados MIMIC-IV-Note 2.2.
> O manuseio desses dados é estritamente restrito a médicos avaliadores e pesquisadores que possuam credenciamento individual ativo no PhysioNet (com aprovação no curso CITI 'Data or Specimens Only Research' e assinatura válida do Data Use Agreement - DUA).
> É terminantemente vedado o compartilhamento, upload em plataformas públicas, serviços de IA de terceiros sem acordo institucional ou transmissão por canais não seguros.

Prezado Médico Psiquiatra Avaliador,
Este protocolo compõe o padrão-ouro clínico para validação de modelos de linguagem abertos na auditoria documental de sumários de internação psiquiátrica.
A fundamentação teórica baseia-se nos instrumentos validados internacionalmente **PDQI-9** (*Physician Documentation Quality Instrument*) e no protocolo **CareTransition-Audit**.

Avalie cada sumário atribuindo notas inteiras de **1 a 5** em cada uma das cinco dimensões canônicas:

### D1: Cobertura Estrutural & Padrões Regulatórios (1 a 5)
- **5 (Excelente):** Cobertura documental integral e discriminada, com formulação nosológica formal e seções plenamente detalhadas.
- **4 (Bom):** Estrutura clínica substancialmente completa, contemplando todas as seções canônicas de alta.
- **3 (Regular):** Seções essenciais presentes, com síntese adequada das informações clínicas principais.
- **2 (Insuficiente):** Omissão de seção clínica relevante ou formulação diagnóstica excessivamente indeterminada.
- **1 (Muito Insuficiente):** Múltiplas seções essenciais ausentes (ex.: sem diagnóstico principal ou sem prescrição de alta).
*Nota 1:* Prontuários psiquiátricos norte-americanos registram diagnósticos em formato nosológico descritivo formal (ex.: 'Major Depressive Disorder', 'Bipolar Disorder'); a codificação numérica alfanumérica (Fxx) é tarifária/administrativa e não consta no texto do sumário.
*Nota 2:* Marcadores de anonimização ('___' ou '[**...**]') decorrem do protocolo ético HIPAA e não constituem omissão.

### D2: Consistência Clínica, Nexo Causal & Factualidade (1 a 5)
- **5 (Excelente):** Plena congruência clínica e nexo causal consistente entre admissão, curso evolutivo, diagnóstico e condutas finais. Zero contradições internas.
- **4 (Bom):** Boa consistência clínica; encadeamento lógico claro entre curso hospitalar, diagnóstico e plano de alta.
- **3 (Regular):** Coerência clínica aceitável e nexo causal plausível, ainda que com elipses descritivas parciais.
- **2 (Insuficiente):** Baixa coerência interna ou rupturas relevantes no encadeamento causal do relato clínico.
- **1 (Muito Insuficiente):** Incongruência clínica manifesta entre a evolução hospitalar e o plano terapêutico de alta.

### D3: Segurança Medicamentosa & Integridade Posológica (1 a 5)
- **5 (Excelente):** Regime farmacológico integralmente documentado, com especificações inequívocas de doses, vias e horários; ausência de incompatibilidades com alergias documentadas.
- **4 (Bom):** Prescrição farmacológica bem discriminada e adequada para a continuidade do cuidado ambulatorial.
- **3 (Regular):** Regime farmacológico parcialmente detalhado, sem comprometimento imediato da continuidade do tratamento.
- **2 (Insuficiente):** Omissões posológicas importantes em fármacos de uso contínuo ou instruções de administração ambíguas.
- **1 (Muito Insuficiente):** Omissão crítica de posologia ou prescrição incompatível com alergia documentada.
*Nota:* Orientações de titulação gradual, planos de desmame ou instruções como 'manter medicações prévias de uso contínuo' refletem condutas clínicas usuais na prática médica.

### D4: Orientações de Alta, Funcionalidade & Sinais de Alarme (1 a 5)
- **5 (Excelente):** Plano de alta completo e acionável, com sinais de alerta bem caracterizados e encaminhamento de referência formalizado.
- **4 (Bom):** Orientações claras para o paciente/cuidador, com sinais de alerta identificáveis e encaminhamento estabelecido.
- **3 (Regular):** Instruções pós-alta adequadas, porém com detalhamento limitado quanto a sinais de alarme ou retorno.
- **2 (Insuficiente):** Orientações excessivamente genéricas, sem sinais clínicos de alerta ou plano de seguimento definido.
- **1 (Muito Insuficiente):** Ausência de orientações pós-alta, sem registro de sinais de alerta ou plano de encaminhamento.

### D5: Organização Textual, Redação Médica & Clareza (1 a 5)
- **5 (Excelente):** Redação médica impecável, estruturação lógica exemplar, concisão técnica e máxima clareza interprofissional.
- **4 (Bom):** Boa qualidade redacional, texto bem articulado, ordenado e com terminologia médica adequada.
- **3 (Regular):** Redação compreensível, com organização razoável, embora com estilo informal, redundâncias ou concisão limitada.
- **2 (Insuficiente):** Baixa clareza textual, fragmentação excessiva ou prolixidade que dificulta a leitura técnica.
- **1 (Muito Insuficiente):** Redação desorganizada, truncada ou com ambiguidades que comprometem a compreensão clínica.
