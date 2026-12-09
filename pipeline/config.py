"""
pipeline/config.py
Configurações centrais, pesos da rúbrica clínica e definições de modelos para a
Pipeline de Avaliação de Qualidade de Sumários de Alta (MIMIC-IV-Note).
"""

import os
from pathlib import Path

# Diretórios base
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "explorer.db"
ABBR_DIR = BASE_DIR / "medical_abbreviations"
META_INVENTORY_CSV = ABBR_DIR / "meta_inventory" / "metainventory" / "Metainventory_Version1.0.0.csv"
OUTPUT_DIR = BASE_DIR / "pipeline_output"

# Criação de diretórios necessários
OUTPUT_DIR.mkdir(exist_ok=True)

# ==============================================================================
# DIMENSÕES DE QUALIDADE CLÍNICA E PESOS (Rúbrica CQ-DS)
# Clinical Quality Discharge Summary Index
# ==============================================================================

QUALITY_DIMENSIONS = {
    "d1_completeness": {
        "name": "Completude Estrutural & Padrões Regulatórios",
        "weight": 0.20,
        "description": "Presença e preenchimento adequado das seções canônicas (Diagnóstico, HPI, Curso Hospitalar, Condição e Medicações de Alta) e codificabilidade ICD.",
        "eval_type": "hybrid",  # avaliado por heurística + juiz LLM
    },
    "d2_consistency_causality": {
        "name": "Consistência Clínica, Nexo Causal & Factualidade",
        "weight": 0.25,
        "description": "Nexo causal entre queixa principal, evolução clínica, procedimentos realizados e diagnósticos finais. Ausência de contradições internas ou alucinações.",
        "eval_type": "llm_judge",
    },
    "d3_medication_safety": {
        "name": "Segurança Farmacológica, Posologia e Siglas ISMP",
        "weight": 0.25,
        "description": "Completude posológica (fármaco, dose, unidade, via, frequência), checagem de alergias e ausência de siglas/notações inseguras ISMP ('Do Not Use').",
        "eval_type": "hybrid",
    },
    "d4_instructions_actionability": {
        "name": "Orientações de Alta, Funcionalidade & Sinais de Alarme",
        "weight": 0.15,
        "description": "Clareza das limitações funcionais ('o que o paciente não consegue fazer'), sinais de alarme ('red flags') aplicáveis e agendamento de seguimento.",
        "eval_type": "hybrid",
    },
    "d5_linguistic_abbreviations": {
        "name": "Organização Textual, Redação Médica e Clareza",
        "weight": 0.15,
        "description": "Estruturação lógica, concisão técnica e clareza interprofissional (FKGL e densidade geral de abreviações mantidos como indicadores exploratórios fora do índice CQ-DS).",
        "eval_type": "llm_judge",
    }
}

# Validação dos pesos (deve somar 1.0)
TOTAL_WEIGHT = sum(d["weight"] for d in QUALITY_DIMENSIONS.values())
assert abs(TOTAL_WEIGHT - 1.0) < 1e-6, f"Os pesos das dimensões devem somar 1.0. Soma atual: {TOTAL_WEIGHT}"

# Níveis de Classificação de Qualidade Documental (Níveis I a IV para evitar colisão com Tiers A-C do MedJUDGE)
# Taxonomia estritamente documental (focada na qualidade da escrita e registro clínico)
QUALITY_LEVELS = [
    {
        "level": "Nível I",
        "tier": "I",
        "label": "Qualidade Documental Alta",
        "min_score": 85.0,
        "color": "#10b981",
        "action": "Documentação de alta abrangente e estruturalmente completa."
    },
    {
        "level": "Nível II",
        "tier": "II",
        "label": "Qualidade Documental Adequada",
        "min_score": 70.0,
        "color": "#3b82f6",
        "action": "Documentação clinicamente adequada com omissões descritivas menores."
    },
    {
        "level": "Nível III",
        "tier": "III",
        "label": "Qualidade Documental Intermediária (Requer Revisão)",
        "min_score": 50.0,
        "color": "#f59e0b",
        "action": "Requer revisão de documentação: lacunas parciais de posologia ou instruções genéricas."
    },
    {
        "level": "Nível IV",
        "tier": "IV",
        "label": "Qualidade Documental Insuficiente (Deficiências Estruturais/Críticas)",
        "min_score": 0.0,
        "color": "#ef4444",
        "action": "Deficiências estruturais ou de concisão graves na documentação. Requer complementação."
    }
]

# Alias para compatibilidade reversa
QUALITY_TIERS = QUALITY_LEVELS

# Nota oficial de governança documental
DOCUMENTAL_QUALITY_DISCLAIMER = (
    "O índice composto experimental proposto CQ-DS (Clinical Quality Discharge Summary) "
    "avalia exclusivamente a qualidade documental do texto e não substitui julgamento clínico profissional."
)

# Status da Trava Não-Compensatória de Segurança
SAFETY_ALERT_STATUS_NO_CRITICAL = "NO_CRITICAL_FINDINGS"
SAFETY_ALERT_STATUS_MAJOR_GAP = "MAJOR_DOCUMENTATION_GAP"
SAFETY_ALERT_STATUS_CRITICAL_FLAG = "CRITICAL_SAFETY_FLAG"
SAFETY_ALERT_STATUSES = [
    SAFETY_ALERT_STATUS_NO_CRITICAL,
    SAFETY_ALERT_STATUS_MAJOR_GAP,
    SAFETY_ALERT_STATUS_CRITICAL_FLAG,
]

# ==============================================================================
# SEÇÕES OBRIGATÓRIAS DO SUMÁRIO DE ALTA (Diretrizes Hospitalares / MIMIC-IV-Note)
# ==============================================================================

MANDATORY_SECTIONS = [
    "chief_complaint",
    "history_present_illness",
    "past_medical_history",
    "brief_hospital_course",
    "discharge_diagnosis",
    "discharge_medications",
    "discharge_condition",
    "discharge_instructions"
]

SECTION_DISPLAY_NAMES = {
    "service": "Especialidade / Serviço",
    "chief_complaint": "Queixa Principal (Chief Complaint)",
    "history_present_illness": "História da Doença Atual (HPI)",
    "past_medical_history": "História Patológica Pregressa (PMH)",
    "past_psychiatric_history": "História Psiquiátrica Pregressa (PPH)",
    "mental_status_exam": "Exame do Estado Mental (MSE)",
    "brief_hospital_course": "Evolução Hospitalar Sucinta (Hospital Course)",
    "medications_admission": "Medicações na Admissão (Admission Meds)",
    "discharge_diagnosis": "Diagnóstico de Alta (Discharge Diagnosis)",
    "discharge_medications": "Medicações de Alta (Discharge Medications)",
    "discharge_condition": "Condição Clínica na Alta (Discharge Condition)",
    "discharge_disposition": "Destino na Alta (Discharge Disposition)",
    "discharge_instructions": "Instruções ao Paciente (Discharge Instructions)",
    "followup_instructions": "Seguimento e Retorno (Follow-up)"
}

# ==============================================================================
# SIGLAS DE RISCO (Joint Commission / ISMP "Do Not Use" List)
# ==============================================================================

DANGEROUS_ABBREVIATIONS = {
    "U": "Pode ser confundido com '0', '4' ou 'cc'. Deve-se escrever 'unit' ou 'unidade'.",
    "IU": "Pode ser confundido com 'IV' (intravenoso) ou '10'. Escrever 'International Unit'.",
    "Q.D.": "Pode ser confundido com Q.O.D. Escrever 'daily' ou 'todos os dias'.",
    "QD": "Pode ser confundido com QOD. Escrever 'daily'.",
    "Q.O.D.": "Pode ser confundido com Q.D. Escrever 'every other day' ou 'dias alternados'.",
    "QOD": "Pode ser confundido com QD. Escrever 'every other day'.",
    "MS": "Ambiguidade crítica: Morfina ou Sulfato de Magnésio. Escrever por extenso.",
    "MSO4": "Pode ser confundido com MgSO4. Escrever 'morphine sulfate'.",
    "MGSO4": "Pode ser confundido com MSO4. Escrever 'magnesium sulfate'."
}

# ==============================================================================
# MODELOS DE LINGUAGEM DE PESOS ABERTOS (Open-Weights para GPU / Ollama)
# Matriz de 5 Modelos: 3 Gerais (8k+) + 1 Biomédico 2k (Dual-Pass) + 1 Biomédico 8k
# ==============================================================================

MODEL_FAMILY_DIVERSITY_NOTE = (
    "Os 5 checkpoints avaliados distribuem-se em 3 famílias base distintas "
    "(Qwen, Mistral e Llama), o que limita a generalização entre arquiteturas fora dessas três linhagens."
)

OPEN_MODELS_REGISTRY = {
    "qwen25_7b": {
        "name": "Qwen-2.5-7B-Instruct",
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "license": "Apache 2.0",
        "base_family": "Qwen",
        "ollama_tag": "qwen2.5:7b",
        "context_window": 128000,
        "operational_num_ctx": 8192,
        "max_target_tokens": 6000,
        "bpe_tokens_per_word": 1.92,
        "max_new_tokens": 1200,
        "supports_system_role": True,
        "has_chat_template": True,
        "gated_repo": False,
        "vram_gb_4bit": 5.6,
        "colab_t4_compatible": True,
        "recommended_input_mode": "full_8k",
        "model_family": "general_wide",
        "description": "Líder de pesos abertos em raciocínio analítico e aderência estrita a schemas JSON (janela operacional 8k)."
    },
    "mistral_7b": {
        "name": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "license": "Apache 2.0",
        "base_family": "Mistral",
        "ollama_tag": "mistral:7b-instruct-v0.3",
        "context_window": 32768,
        "operational_num_ctx": 8192,
        "max_target_tokens": 5600,
        "bpe_tokens_per_word": 2.15,
        "max_new_tokens": 1200,
        "supports_system_role": True,
        "has_chat_template": True,
        "gated_repo": False,
        "vram_gb_4bit": 5.2,
        "colab_t4_compatible": True,
        "recommended_input_mode": "full_8k",
        "model_family": "general_wide",
        "description": "Alta velocidade e síntese documental eficiente sob licença permissiva (janela operacional 8k calibrada para SentencePiece)."
    },
    "biomistral_7b": {
        "name": "BioMistral-7B",
        "repo_id": "BioMistral/BioMistral-7B",
        "revision": "9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5",
        "license": "Apache 2.0",
        "base_family": "Mistral",
        "ollama_tag": "biomistral:7b",
        "context_window": 2048,  # Limite estrito de 2.048 tokens
        "operational_num_ctx": 2048,
        "max_target_tokens": 860,
        "pass1_max_tokens": 860,
        "pass2_max_tokens": 760,
        "bpe_tokens_per_word": 2.40,
        "pass1_bpe_ratio": 2.40,
        "pass2_bpe_ratio": 2.75,
        "max_new_tokens": 450,
        "max_new_tokens_dual_pass": 450,
        "use_compact_fact_sheet": True,
        "supports_system_role": False,  # Chat template Mistral-Instruct v0.1 do BioMistral rejeita role='system'
        "has_chat_template": True,
        "gated_repo": False,
        "vram_gb_4bit": 5.2,
        "colab_t4_compatible": True,
        "recommended_input_mode": "dual_pass_split",
        "model_family": "biomedical_short_2k",
        "description": "Modelo biomédico pré-treinado em PubMed Central (2.048 tokens); utiliza Dual-Pass Split recalibrado pelo tokenizador real."
    },
    "openbiollm_8b": {
        "name": "Llama3-OpenBioLLM-8B",
        "repo_id": "aaditya/Llama3-OpenBioLLM-8B",
        "revision": "70d6bb521cab6ca755b675ade38831eedf89d31c",
        "license": "Llama 3 Community License",
        "base_family": "Llama",
        "ollama_tag": "taozhiyuai/openbiollm-llama-3:8b_q4_k_m",
        "context_window": 8192,
        "operational_num_ctx": 8192,
        "max_target_tokens": 6000,
        "bpe_tokens_per_word": 1.92,
        "max_new_tokens": 1200,
        "supports_system_role": True,
        "has_chat_template": False,  # Requer formatação explícita Llama-3 Instruct em runtime Transformers
        "gated_repo": False,
        "vram_gb_4bit": 5.5,
        "colab_t4_compatible": True,
        "recommended_input_mode": "full_8k",
        "model_family": "biomedical_wide_8k",
        "description": "Modelo biomédico especializado (LLaMA-3 8B) com janela completa de 8.192 tokens."
    },
    "llama3_8b": {
        "name": "Meta LLaMA-3.1-8B-Instruct",
        "repo_id": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "revision_note": "gated_repo_pinned_sha_from_gpu_pilot_20",
        "tokenizer_verified_mirror_sha": "a2856192dd7c25b842431f39c179a6c2c2f627d1",
        "license": "Llama 3.1 Community License",
        "base_family": "Llama",
        "ollama_tag": "llama3.1:8b",
        "context_window": 128000,
        "operational_num_ctx": 8192,
        "max_target_tokens": 6000,
        "bpe_tokens_per_word": 1.92,
        "max_new_tokens": 1200,
        "supports_system_role": True,
        "has_chat_template": True,
        "gated_repo": True,
        "vram_gb_4bit": 5.5,
        "colab_t4_compatible": True,
        "recommended_input_mode": "full_8k",
        "model_family": "general_wide",
        "description": "Modelo instruct de uso geral com janela operacional 8k (requer token Hugging Face autenticado para repo gated)."
    }
}

# Modelos experimentais adicionais (v6b: diversidade arquitetural e escala em BF16 nativo)
# Mantidos separados de OPEN_MODELS_REGISTRY para preservar os 5 checkpoints oficiais v5.
EXPERIMENTAL_MODELS_REGISTRY = {
    "gemma2_9b": {
        "name": "Gemma-2-9B-IT",
        "repo_id": "google/gemma-2-9b-it",
        "revision": "main",
        "license": "Gemma Terms of Use",
        "base_family": "Gemma",
        "ollama_tag": "gemma2:9b",
        "context_window": 8192,
        "operational_num_ctx": 8192,
        "max_target_tokens": 6000,
        "bpe_tokens_per_word": 1.95,
        "max_new_tokens": 1200,
        "supports_system_role": False,  # Template Gemma-2 Instruct rejeita role='system'
        "has_chat_template": True,
        "gated_repo": True,
        "vram_gb_4bit": 6.8,
        "vram_gb_8bit": 11.5,
        "vram_gb_bf16": 21.0,
        "recommended_gpu_bf16": "A100",
        "colab_t4_compatible": False,
        "recommended_input_mode": "full_8k",
        "model_family": "general_wide",
        "description": "4ª família arquitetural (Google Gemma 2, 9B, 8k); requer aceite de licença Gemma no HF e A100 em BF16."
    },
    "phi4_14b": {
        "name": "Phi-4-14B",
        "repo_id": "microsoft/phi-4",
        "revision": "main",
        "license": "MIT",
        "base_family": "Phi",
        "ollama_tag": "phi4:14b",
        "context_window": 16384,
        "operational_num_ctx": 8192,
        "max_target_tokens": 6000,
        "bpe_tokens_per_word": 1.92,
        "max_new_tokens": 1200,
        "supports_system_role": True,
        "has_chat_template": True,
        "gated_repo": False,
        "vram_gb_4bit": 10.2,
        "vram_gb_8bit": 17.0,
        "vram_gb_bf16": 31.5,
        "recommended_gpu_bf16": "A100",
        "colab_t4_compatible": False,
        "recommended_input_mode": "full_8k",
        "model_family": "general_wide_14b",
        "description": "5ª família arquitetural (Microsoft Phi-4, 14B, licença MIT não-gated, 16k ctx); alto raciocínio clínico/JSON em A100 BF16."
    },
    "qwen25_14b": {
        "name": "Qwen-2.5-14B-Instruct",
        "repo_id": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "main",
        "license": "Apache 2.0",
        "base_family": "Qwen",
        "ollama_tag": "qwen2.5:14b",
        "context_window": 128000,
        "operational_num_ctx": 8192,
        "max_target_tokens": 6000,
        "bpe_tokens_per_word": 1.92,
        "max_new_tokens": 1200,
        "supports_system_role": True,
        "has_chat_template": True,
        "gated_repo": False,
        "vram_gb_4bit": 10.2,
        "vram_gb_8bit": 17.0,
        "vram_gb_bf16": 31.5,
        "recommended_gpu_bf16": "A100",
        "colab_t4_compatible": False,
        "recommended_input_mode": "full_8k",
        "model_family": "general_wide_14b",
        "description": "Análise de escala (7B -> 14B) na família Qwen líder do experimento 4-bit (Apache 2.0 não-gated, A100 em BF16)."
    },
}

ALL_MODELS_REGISTRY = {**OPEN_MODELS_REGISTRY, **EXPERIMENTAL_MODELS_REGISTRY}


def get_model_info(model_key: str) -> dict:
    """Retorna metadados do modelo a partir do registro completo (oficial + experimental)."""
    return ALL_MODELS_REGISTRY[model_key]
