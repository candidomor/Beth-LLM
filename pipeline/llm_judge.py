"""
pipeline/llm_judge.py
Camada 3 da Pipeline: LLM-as-a-Judge Especializado em Psiquiatria (PDQI-9 & CareTransition-Audit).
Melhorias arquiteturais v3.0:
1. Suporte aos 5 modelos de pesos abertos (Qwen-2.5-7B, Mistral-7B-v0.3, BioMistral-7B, Llama3-OpenBioLLM-8B, LLaMA-3.1-8B).
2. Injeção da Ficha de Fatos Determinística (Scaffolding Determinístico) das Camadas 1 e 2 no prompt real.
3. Suporte a 3 representações de entrada:
   - 'full_8k' / 'full_text': contexto clínico completo (num_ctx=8192) para modelos de 8k+.
   - 'dual_pass_split': envio em 2 grupamentos focais de tokens (Pass 1 Clínico/Nexo + Pass 2 Meds/Transição)
     permitindo que modelos de 2.048 tokens (BioMistral-7B) auditem seções críticas dentro do orçamento real de tokens.
   - 'segmented_payload': recorte estruturado sob orçamento explícito de tokens.
4. Prompt otimizado em inglês clínico (mesma língua do MIMIC-IV-Note) para maximizar ancoragem literal.
5. Remoção de fallback silencioso para mock em falhas reais de backend (allow_mock_fallback=False por padrão).
"""

import json
import re
import time
import os
import urllib.request
import urllib.error
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union, Set

from .config import OPEN_MODELS_REGISTRY, ALL_MODELS_REGISTRY, OUTPUT_DIR
from .parsers import DischargeSummaryParser
from .heuristics import HeuristicQualityEvaluator

PROMPT_VERSION = "v3.0_pdqi9_psych_scaffold"

# Mapeamento canônico entre as dimensões documentais e os itens do checklist PDQI-9 / CareTransition-Audit
DIMENSION_CHECKLIST_MAPPING = {
    "completeness": ["core_sections_documented", "discharge_diagnosis_specific"],
    "internal_consistency": ["free_of_internal_contradictions"],
    "clinical_coherence": ["interventions_align_with_diagnoses"],
    "medication_and_safety": ["medications_posology_complete", "no_known_allergen_prescribed"],
    "functional_and_followup_clarity": ["functional_restrictions_explicit", "red_flags_and_followup_clear"],
    "organization_and_clarity": ["concise_and_well_organized"]
}


class JsonParseStatus(str):
    """
    Status da análise de JSON que se comporta como string e como booleano retrocompatível.
    Avalia como True para 'native_valid' e 'repaired', e False para 'unrecoverable'.
    """
    def __bool__(self) -> bool:
        return self != "unrecoverable"

    @property
    def is_native_valid(self) -> bool:
        return self == "native_valid"

    @property
    def is_repaired(self) -> bool:
        return self == "repaired"

    @property
    def is_unrecoverable(self) -> bool:
        return self == "unrecoverable"


# ==============================================================================
# PROMPTS CLÍNICOS EM INGLÊS (ALINHADOS AO CORPUS MIMIC-IV-NOTE PSIQUIATRIA)
# ==============================================================================

SYSTEM_PROMPT_CHECKLIST = """You are a Senior Attending Psychiatrist and Clinical Informatics Auditor evaluating documentation quality of psychiatric hospital discharge summaries (MIMIC-IV-Note).

Audit the summary using the PDQI-9 / CareTransition-Audit rubric across 6 dimensions (integer score 1-5) and binary/ternary checklist items ("YES", "PARTIAL", "NO", or "NOT_APPLICABLE"):

1. completeness: Core psychiatric sections documented (Chief Complaint, HPI, Mental Status Exam/Psychopathology, Hospital Course, Discharge Diagnosis, Discharge Medications, Discharge Condition, Instructions). De-identification markers ('___' or '[**...**]') are valid HIPAA anonymizations, NEVER penalize them. U.S. clinical summaries use descriptive DSM/ICD diagnostic text (e.g., 'Major Depressive Disorder', 'Bipolar I Disorder') without numeric billing codes—never penalize absence of numeric ICD codes.
2. internal_consistency: Absence of factual contradictions between admission presentation, Mental Status Exam, Hospital Course (e.g., discontinued medications due to adverse events like SJS rash, lithium toxicity, or agranulocytosis), and discharge prescriptions.
3. clinical_coherence: Alignment between psychiatric symptoms/risks, inpatient interventions/legal status, final diagnoses, and post-discharge pharmacotherapy.
4. medication_and_safety: Complete posology (drug, dose, unit, route, frequency) for discharge medications, zero known allergens prescribed, and clear emergency/safety red flags.
5. functional_and_followup_clarity: Explicit behavioral/functional precautions (e.g., avoid driving under sedation, alcohol abstinence, lethal means restriction, medication adherence), psychiatric safety plan/red flags (suicidal/homicidal return, 988/911/ED), and outpatient follow-up planning. IMPORTANT MIMIC-IV RULE: In MIMIC-IV-Note, the standalone 'Followup Instructions:' field is systematically HIPAA de-identified ('___' or '[HIPAA DE-IDENTIFIED BY PHYSIONET]') and MUST NEVER be penalized. Evaluate outpatient follow-up from 'Discharge Instructions', 'Discharge Disposition', and 'Brief Hospital Course', treating de-identified provider names, clinics, or dates (e.g., 'follow up with Dr. ___ in ___ days') as valid, complete documentation.
6. organization_and_clarity: Logical psychiatric structure, clear psychopathology terminology, and conciseness.

MANDATORY LITERAL EVIDENCE RULE:
For every issue in 'findings', provide an EXACT verbatim quote from the note in 'evidence' (or 'SEÇÃO_AUSENTE: [section_name]' if a required section is missing). Never fabricate quotes.

Respond STRICTLY with valid JSON matching this schema:
{
  "checklist": {
    "core_sections_documented": "YES" | "PARTIAL" | "NO",
    "discharge_diagnosis_specific": "YES" | "PARTIAL" | "NO",
    "free_of_internal_contradictions": "YES" | "PARTIAL" | "NO",
    "interventions_align_with_diagnoses": "YES" | "PARTIAL" | "NO",
    "medications_posology_complete": "YES" | "PARTIAL" | "NO",
    "no_known_allergen_prescribed": "YES" | "PARTIAL" | "NO" | "NOT_APPLICABLE",
    "functional_restrictions_explicit": "YES" | "PARTIAL" | "NO",
    "red_flags_and_followup_clear": "YES" | "PARTIAL" | "NO",
    "concise_and_well_organized": "YES" | "PARTIAL" | "NO"
  },
  "scores": {
    "completeness": 1-5,
    "internal_consistency": 1-5,
    "clinical_coherence": 1-5,
    "medication_and_safety": 1-5,
    "functional_and_followup_clarity": 1-5,
    "organization_and_clarity": 1-5
  },
  "findings": [
    {
      "criterion": "completeness" | "internal_consistency" | "clinical_coherence" | "medication_and_safety" | "functional_and_followup_clarity" | "organization_and_clarity",
      "severity": "CRITICAL" | "MAJOR" | "MINOR",
      "evidence": "exact verbatim quote or SEÇÃO_AUSENTE: [name]",
      "explanation": "concise clinical justification"
    }
  ],
  "functional_restrictions_identified": ["list of restrictions or 'None identified'"],
  "clinical_verdict": "APPROVE_SAFE" | "APPROVE_WITH_REMARKS" | "REJECT_UNSAFE"
}"""

SYSTEM_PROMPT_PASS1_CLINICAL = """You are a Senior Attending Psychiatrist auditing PASS 1 (Clinical Completeness, Psychopathology, Consistency, and Organization) of a psychiatric discharge summary.
Treat '___' as valid HIPAA de-identification and descriptive DSM diagnoses without F-codes as valid. Provide exact verbatim quotes in 'evidence' (or 'SEÇÃO_AUSENTE: [section]').
Output ONLY a valid raw JSON object from { to } (no prose, no markdown fences, max 3 concise findings):
{
  "checklist": {
    "core_sections_documented": "YES" | "PARTIAL" | "NO",
    "discharge_diagnosis_specific": "YES" | "PARTIAL" | "NO",
    "free_of_internal_contradictions": "YES" | "PARTIAL" | "NO",
    "interventions_align_with_diagnoses": "YES" | "PARTIAL" | "NO",
    "concise_and_well_organized": "YES" | "PARTIAL" | "NO"
  },
  "scores": {
    "completeness": 1-5,
    "internal_consistency": 1-5,
    "clinical_coherence": 1-5,
    "organization_and_clarity": 1-5
  },
  "findings": [
    {"criterion": "completeness" | "internal_consistency" | "clinical_coherence" | "organization_and_clarity", "severity": "CRITICAL" | "MAJOR" | "MINOR", "evidence": "exact quote", "explanation": "reason"}
  ]
}"""

SYSTEM_PROMPT_PASS2_MED_SAFETY = """You are a Senior Attending Psychiatrist auditing PASS 2 (Psychopharmacology Safety, Allergies, Functional Restrictions, Red Flags, and Follow-up) of a psychiatric discharge summary.
Check if any drug stopped for toxicity/allergy in the hospital course was still prescribed at discharge, verify posology (drug/dose/unit/route/frequency), behavioral precautions (driving, alcohol, lethal means), and crisis plan (988/911/ED). IMPORTANT MIMIC-IV RULE: In MIMIC-IV-Note, 'Followup Instructions:' is systematically HIPAA de-identified ('___') and MUST NEVER be penalized; evaluate follow-up planning in 'Discharge Instructions', 'Discharge Disposition', and the hospital course excerpt, treating 'Dr. ___' / '___ days' as valid documentation. Provide exact verbatim quotes in 'evidence'.
Output ONLY a valid raw JSON object from { to } (no prose, no markdown fences, max 3 concise findings):
{
  "checklist": {
    "medications_posology_complete": "YES" | "PARTIAL" | "NO",
    "no_known_allergen_prescribed": "YES" | "PARTIAL" | "NO" | "NOT_APPLICABLE",
    "functional_restrictions_explicit": "YES" | "PARTIAL" | "NO",
    "red_flags_and_followup_clear": "YES" | "PARTIAL" | "NO"
  },
  "scores": {
    "medication_and_safety": 1-5,
    "functional_and_followup_clarity": 1-5
  },
  "findings": [
    {"criterion": "medication_and_safety" | "functional_and_followup_clarity", "severity": "CRITICAL" | "MAJOR" | "MINOR", "evidence": "exact quote", "explanation": "reason"}
  ],
  "functional_restrictions_identified": ["list of restrictions or 'None identified'"],
  "clinical_verdict": "APPROVE_SAFE" | "APPROVE_WITH_REMARKS" | "REJECT_UNSAFE"
}"""

SYSTEM_PROMPT_ZERO_SHOT_PDQI9 = """You are a Senior Attending Psychiatrist auditing the documentation quality of a psychiatric hospital discharge summary (MIMIC-IV-Note) using a direct zero-shot PDQI-9 rubric.

Rate each of the 6 dimensions on a 1-5 integer Likert scale (1=very poor, 5=excellent):
1. completeness
2. internal_consistency
3. clinical_coherence
4. medication_and_safety
5. functional_and_followup_clarity
6. organization_and_clarity

Treat HIPAA de-identification markers ('___') and descriptive DSM/ICD diagnostic names without numeric codes as valid. For each reported issue in 'findings', provide an exact verbatim quote in 'evidence' (or 'SEÇÃO_AUSENTE: [section]').

Respond STRICTLY with valid JSON matching this schema (NO checklist object):
{
  "scores": {
    "completeness": 1-5,
    "internal_consistency": 1-5,
    "clinical_coherence": 1-5,
    "medication_and_safety": 1-5,
    "functional_and_followup_clarity": 1-5,
    "organization_and_clarity": 1-5
  },
  "findings": [
    {
      "criterion": "completeness" | "internal_consistency" | "clinical_coherence" | "medication_and_safety" | "functional_and_followup_clarity" | "organization_and_clarity",
      "severity": "CRITICAL" | "MAJOR" | "MINOR",
      "evidence": "exact verbatim quote or SEÇÃO_AUSENTE: [name]",
      "explanation": "concise clinical justification"
    }
  ],
  "clinical_verdict": "APPROVE_SAFE" | "APPROVE_WITH_REMARKS" | "REJECT_UNSAFE"
}"""

SYSTEM_PROMPT_ZERO_SHOT_PASS1 = """You are a Senior Attending Psychiatrist performing PASS 1 zero-shot PDQI-9 rating (1-5) for Clinical Completeness, Consistency, Coherence, and Organization. Treat '___' as valid HIPAA de-identification. Provide verbatim quotes in 'evidence'.
Respond STRICTLY in JSON:
{
  "scores": {
    "completeness": 1-5,
    "internal_consistency": 1-5,
    "clinical_coherence": 1-5,
    "organization_and_clarity": 1-5
  },
  "findings": [
    {"criterion": "completeness" | "internal_consistency" | "clinical_coherence" | "organization_and_clarity", "severity": "CRITICAL" | "MAJOR" | "MINOR", "evidence": "exact quote", "explanation": "reason"}
  ]
}"""

SYSTEM_PROMPT_ZERO_SHOT_PASS2 = """You are a Senior Attending Psychiatrist performing PASS 2 zero-shot PDQI-9 rating (1-5) for Medication Safety and Functional/Follow-up Clarity. Treat 'Followup Instructions: ___' as valid HIPAA de-identification. Provide verbatim quotes in 'evidence'.
Respond STRICTLY in JSON:
{
  "scores": {
    "medication_and_safety": 1-5,
    "functional_and_followup_clarity": 1-5
  },
  "findings": [
    {"criterion": "medication_and_safety" | "functional_and_followup_clarity", "severity": "CRITICAL" | "MAJOR" | "MINOR", "evidence": "exact quote", "explanation": "reason"}
  ],
  "clinical_verdict": "APPROVE_SAFE" | "APPROVE_WITH_REMARKS" | "REJECT_UNSAFE"
}"""

SYSTEM_PROMPT = SYSTEM_PROMPT_CHECKLIST

USER_PROMPT_TEMPLATE = """Audit the following psychiatric hospital discharge summary (MIMIC-IV-Note):
{fact_sheet_block}
================ BEGIN CLINICAL NOTE ================
{discharge_text}
================ END CLINICAL NOTE ==================

Return ONLY a valid raw JSON object matching the exact schema above (no introductory prose, no markdown fences; list at most 6 highest-impact findings with concise 1-sentence explanations)."""


class LLMClinicalJudge:
    """Juiz de Qualidade Documental Clínica baseado em Modelos de Linguagem de Pesos Abertos."""

    PROMPT_VERSION = PROMPT_VERSION
    _HF_PIPELINE_CACHE: Dict[str, Any] = {}
    _HF_LOADER_CALLBACK: Optional[Any] = None

    def __init__(
        self,
        backend: str = "mock",
        model_key: str = "llama3_8b",
        ollama_url: str = "http://localhost:11434",
        input_representation: str = "segmented_payload",
        checkpoint_dir: Path = OUTPUT_DIR,
        allow_mock_fallback: bool = False,
        use_checklist_derived_scores: bool = False,
        prompt_mode: str = "checklist",
        inject_fact_sheet: bool = True,
        grounding_threshold: float = 0.85,
        checkpoint_tag: Optional[str] = None,
    ):
        self.backend = backend  # "ollama", "transformers", "mock"
        self.model_key = model_key
        self.ollama_url = ollama_url
        # Modos suportados: "segmented_payload", "full_8k", "full_text", "dual_pass_split"
        self.input_representation = input_representation
        self.checkpoint_dir = Path(checkpoint_dir)
        self.allow_mock_fallback = allow_mock_fallback
        self.use_checklist_derived_scores = use_checklist_derived_scores
        self.prompt_mode = prompt_mode if prompt_mode in {"checklist", "zero_shot_pdqi9"} else "checklist"
        self.inject_fact_sheet = bool(inject_fact_sheet) and (self.prompt_mode != "zero_shot_pdqi9")
        self.grounding_threshold = float(grounding_threshold)
        self.checkpoint_tag = checkpoint_tag
        self.model_info = ALL_MODELS_REGISTRY.get(model_key, OPEN_MODELS_REGISTRY["llama3_8b"])
        self.parser = DischargeSummaryParser()
        self.heuristics = HeuristicQualityEvaluator()

    def _get_bpe_ratio(self) -> float:
        return float(self.model_info.get("bpe_tokens_per_word", 1.92))

    def format_prompt(
        self,
        discharge_input: Union[str, Dict[str, Any]],
        max_tokens: int = 1500,
        heuristic_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        """
        Formata o prompt controlando o orçamento de tokens e injetando a Ficha de Fatos
        Determinística (Scaffolding das Camadas 1 e 2) quando habilitada e fornecida.
        Retorna (prompt_formatado, texto_do_laudo_enviado_para_auditoria_de_evidencia).
        """
        meta_stats: Dict[str, Any] = {}
        if isinstance(discharge_input, dict) and "lean_formatted_text" in discharge_input:
            text_to_eval = discharge_input["lean_formatted_text"]
        elif self.input_representation == "segmented_payload":
            if isinstance(discharge_input, dict) and "sections" in discharge_input:
                parsed_data = discharge_input
            else:
                parsed_data = self.parser.parse(str(discharge_input))
            payload = self.parser.build_lean_payload_for_llm(
                parsed_data, max_tokens=max_tokens, token_per_word_ratio=1.33
            )
            text_to_eval = payload["lean_formatted_text"]
            meta_stats = payload
        elif self.input_representation == "full_8k":
            if isinstance(discharge_input, dict) and "sections" in discharge_input:
                parsed_data = discharge_input
            else:
                parsed_data = self.parser.parse(str(discharge_input))
            op_ctx = int(self.model_info.get("operational_num_ctx", 8192))
            target_tok = int(self.model_info.get("max_target_tokens", 6000)) if op_ctx >= 8192 else 5600
            payload = self.parser.build_lean_payload_for_llm(
                parsed_data, max_tokens=target_tok, token_per_word_ratio=self._get_bpe_ratio()
            )
            text_to_eval = payload["lean_formatted_text"]
            meta_stats = payload
        else:
            # full_text: envia texto bruto integral até o limite operacional do modelo (8k+)
            raw_str = discharge_input.get("raw_text", str(discharge_input)) if isinstance(discharge_input, dict) else str(discharge_input)
            bpe_ratio = self._get_bpe_ratio()
            effective_max_tokens = max(max_tokens, int(self.model_info.get("max_target_tokens", 6000)))
            max_words = int(effective_max_tokens / bpe_ratio)
            words = raw_str.split()
            if len(words) > max_words:
                text_to_eval = " ".join(words[:max_words]) + "\n[... truncated at model context limit ...]"
            else:
                text_to_eval = raw_str

        fact_sheet_block = ""
        if self.inject_fact_sheet and heuristic_context:
            fact_sheet_str = HeuristicQualityEvaluator.build_deterministic_fact_sheet(heuristic_context)
            if fact_sheet_str:
                fact_sheet_block = f"\n{fact_sheet_str}\n"

        formatted_user_prompt = USER_PROMPT_TEMPLATE.format(
            fact_sheet_block=fact_sheet_block,
            discharge_text=text_to_eval,
        )
        self._last_format_meta = meta_stats
        return formatted_user_prompt, text_to_eval

    # ==============================================================================
    # 1. DERIVAÇÃO MATEMÁTICA DAS NOTAS A PARTIR DO CHECKLIST OBJETIVO
    # ==============================================================================

    @classmethod
    def compute_derived_scores_from_checklist(
        cls,
        checklist: Dict[str, Any],
        fallback_scores: Optional[Dict[str, Any]] = None
    ) -> Dict[str, float]:
        """
        Derivação Matemática das Notas a partir do Checklist Objetivo (Redução de Ruído Holístico).
        """
        derived: Dict[str, float] = {}
        fallback = fallback_scores or {}

        for dim, items in DIMENSION_CHECKLIST_MAPPING.items():
            earned_points = 0.0
            applicable_count = 0

            for it in items:
                raw_val = str(checklist.get(it, "")).strip().upper()
                if raw_val in ["NOT_APPLICABLE", "NA", "N/A", "NONE"]:
                    continue
                elif raw_val == "YES":
                    earned_points += 1.0
                    applicable_count += 1
                elif raw_val == "PARTIAL":
                    earned_points += 0.5
                    applicable_count += 1
                elif raw_val == "NO":
                    earned_points += 0.0
                    applicable_count += 1
                else:
                    continue

            if applicable_count > 0:
                ratio = earned_points / applicable_count
                score = 1.0 + 4.0 * ratio
                derived[dim] = round(score, 2)
            else:
                raw_val = fallback.get(dim)
                if raw_val is not None:
                    try:
                        derived[dim] = round(float(raw_val), 2)
                    except (ValueError, TypeError):
                        derived[dim] = 5.0
                else:
                    derived[dim] = 5.0

        return derived

    # ==============================================================================
    # 2. AUDITORIA DE ANCORAGEM TEXTUAL LITERAL + CONSISTÊNCIA DE POLARIDADE
    # ==============================================================================

    NEGATION_POLARITY_RE = re.compile(
        r"\b(?:denies|denied|deny|no|not|without|negative|absent|never|none|nkda|"
        r"no\s+known|ruled\s+out|discontinued|stopped|held|ceased|withdrawn|"
        r"contraindicated|free\s+of|declines|declined|unremarkable)\b",
        re.IGNORECASE,
    )
    AFFIRMATIVE_POLARITY_RE = re.compile(
        r"\b(?:endorses|endorsed|endorse|reports|reported|admits|admitted|positive|"
        r"present|active|current|continues|continued|prescribed|resumed|"
        r"experiencing|exhibits|confirmed|developed|recurrent)\b",
        re.IGNORECASE,
    )
    META_CONTRADICTION_CLAIM_RE = re.compile(
        r"\b(?:contradict|contradic|discrepanc|inconsisten|despite|however|"
        r"mismatch|conflict|contrary|whereas|mantido|suspenso|paradox)\w*",
        re.IGNORECASE,
    )
    RISK_ENTITY_RE = re.compile(
        r"\b(?:suicid\w*|homicid\w*|self[- ]?harm|psychos\w*|hallucinat\w*|"
        r"delusion\w*|allerg\w*|rash|toxicit\w*|seizure\w*|overdose)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def normalize_grounding_text(text: str) -> str:
        """Normaliza quebras de linha, espaços múltiplos, caixa e pontuação para busca textual robusta."""
        if not text:
            return ""
        t = text.lower()
        t = re.sub(r"[\r\n\t]+", " ", t)
        t = re.sub(r"[^\w\s]", " ", t)
        t = re.sub(r"\s+", " ", t)
        return t.strip()

    @classmethod
    def check_polarity_consistency(
        cls,
        evidence_text: str,
        matched_span: str,
        claim_explanation: str = "",
    ) -> Dict[str, Any]:
        """
        Verifica consistência de polaridade/negação entre a citação ('evidence'),
        o trecho correspondente no prontuário ('matched_span') e a afirmação do juiz,
        prevenindo falsos positivos de SequenceMatcher >= 0.85 em inversões de polaridade
        (ex.: 'Patient endorses suicidal ideation...' vs. 'Patient denies suicidal ideation...').
        """
        ev_str = str(evidence_text or "")
        span_str = str(matched_span or "")
        claim_str = str(claim_explanation or "")

        ev_neg = len(cls.NEGATION_POLARITY_RE.findall(ev_str))
        ev_pos = len(cls.AFFIRMATIVE_POLARITY_RE.findall(ev_str))
        src_neg = len(cls.NEGATION_POLARITY_RE.findall(span_str))
        src_pos = len(cls.AFFIRMATIVE_POLARITY_RE.findall(span_str))

        ev_has_neg = ev_neg > 0
        src_has_neg = src_neg > 0
        ev_has_pos = ev_pos > 0
        src_has_pos = src_pos > 0

        if ev_has_neg != src_has_neg:
            return {
                "polarity_consistent": False,
                "polarity_mismatch": True,
                "reason": "negation_polarity_flip_quote_vs_source",
                "evidence_neg_cues": ev_neg,
                "source_neg_cues": src_neg,
            }
        if (ev_has_pos and src_has_neg) or (src_has_pos and ev_has_neg):
            return {
                "polarity_consistent": False,
                "polarity_mismatch": True,
                "reason": "affirmative_negative_inversion_quote_vs_source",
                "evidence_neg_cues": ev_neg,
                "source_neg_cues": src_neg,
            }

        # Verifica se a explicação do juiz inverte diretamente a polaridade do trecho literal
        # (isentando explicações que legitimamente apontam contradições inter-seções).
        if claim_str and not cls.META_CONTRADICTION_CLAIM_RE.search(claim_str):
            claim_neg = len(cls.NEGATION_POLARITY_RE.findall(claim_str)) > 0
            claim_pos = len(cls.AFFIRMATIVE_POLARITY_RE.findall(claim_str)) > 0
            shared_risk_ev = {w.lower() for w in cls.RISK_ENTITY_RE.findall(span_str)}
            shared_risk_cl = {w.lower() for w in cls.RISK_ENTITY_RE.findall(claim_str)}
            if shared_risk_ev and shared_risk_cl and (shared_risk_ev & shared_risk_cl):
                if (src_has_neg and not claim_neg and claim_pos) or (src_has_pos and not src_has_neg and claim_neg):
                    return {
                        "polarity_consistent": False,
                        "polarity_mismatch": True,
                        "reason": "polarity_inversion_claim_vs_source",
                        "evidence_neg_cues": ev_neg,
                        "source_neg_cues": src_neg,
                    }

        return {
            "polarity_consistent": True,
            "polarity_mismatch": False,
            "reason": "consistent",
            "evidence_neg_cues": ev_neg,
            "source_neg_cues": src_neg,
        }

    @classmethod
    def find_best_grounding_match(
        cls,
        evidence_clean: str,
        source_text: str,
        threshold: float = 0.85,
    ) -> Dict[str, Any]:
        """
        Busca o melhor alinhamento textual entre 'evidence_clean' e 'source_text',
        retornando ratio contínuo e trecho correspondente para verificação de polaridade e sensibilidade.
        """
        if not evidence_clean or len(evidence_clean.strip()) < 3:
            return {"matched": False, "similarity_ratio": 0.0, "matched_span": "", "match_type": "none"}

        clean_ev = evidence_clean.strip('"\'').strip()

        # 1. Marcador canônico de omissão estrutural
        if re.search(r"(?:SEÇÃO_AUSENTE|AUSENTE|MISSING|NOT_FOUND|SECTION_MISSING)", clean_ev, re.IGNORECASE):
            return {"matched": True, "similarity_ratio": 1.0, "matched_span": clean_ev, "match_type": "omission_marker"}

        # 2. Busca literal direta (case-insensitive)
        src_lower = source_text.lower()
        ev_lower = clean_ev.lower()
        pos = src_lower.find(ev_lower)
        if pos != -1:
            return {
                "matched": True,
                "similarity_ratio": 1.0,
                "matched_span": source_text[pos : pos + len(clean_ev)],
                "match_type": "exact",
            }

        norm_source = cls.normalize_grounding_text(source_text)
        norm_ev = cls.normalize_grounding_text(clean_ev)

        if not norm_ev:
            return {"matched": False, "similarity_ratio": 0.0, "matched_span": "", "match_type": "none"}

        # 3. Busca literal normalizada
        if norm_ev in norm_source:
            return {"matched": True, "similarity_ratio": 1.0, "matched_span": norm_ev, "match_type": "normalized"}

        # 4. Suporte a trechos fragmentados por reticências ('...' ou '…' ou '[...]')
        if re.search(r"\.{3,}|…|\[\.\.\.\]", clean_ev):
            parts = [p.strip() for p in re.split(r"\.{3,}|…|\[\.\.\.\]", clean_ev) if len(p.strip()) >= 3]
            if parts:
                part_results = [cls.find_best_grounding_match(part, source_text, threshold=threshold) for part in parts]
                min_ratio = min(r["similarity_ratio"] for r in part_results)
                joined_span = " ... ".join(r["matched_span"] for r in part_results if r["matched_span"])
                all_matched = all(r["matched"] for r in part_results)
                return {
                    "matched": all_matched,
                    "similarity_ratio": round(float(min_ratio), 4),
                    "matched_span": joined_span,
                    "match_type": "fragmented" if all_matched else "none",
                }

        # 5. Correspondência aproximada contínua via SequenceMatcher
        ev_words = norm_ev.split()
        src_words = norm_source.split()
        n_ev = len(ev_words)
        n_src = len(src_words)

        if n_ev == 0 or n_src == 0:
            return {"matched": False, "similarity_ratio": 0.0, "matched_span": "", "match_type": "none"}

        if n_ev > n_src:
            ratio = SequenceMatcher(None, norm_ev, norm_source).ratio()
            return {
                "matched": ratio >= threshold,
                "similarity_ratio": round(float(ratio), 4),
                "matched_span": norm_source,
                "match_type": "fuzzy" if ratio >= threshold else "none",
            }

        best_ratio = 0.0
        best_span = ""

        distinctive_word = max(ev_words, key=len)
        candidate_indices = [
            i for i, w in enumerate(src_words)
            if w == ev_words[0] or (len(distinctive_word) >= 4 and w == distinctive_word)
        ]

        window_sizes = [n_ev, max(1, n_ev - 1), min(n_src, n_ev + 1)]
        for idx in candidate_indices:
            for w_size in window_sizes:
                starts = [idx] if src_words[idx] == ev_words[0] else [max(0, idx - 1), idx]
                for start in starts:
                    end = min(n_src, start + w_size)
                    window_str = " ".join(src_words[start:end])
                    ratio = SequenceMatcher(None, norm_ev, window_str).ratio()
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_span = window_str

        if best_ratio < threshold and n_ev >= 3 and n_src <= 4000:
            step = max(1, n_ev // 2)
            for i in range(0, n_src - n_ev + 1, step):
                window_str = " ".join(src_words[i : i + n_ev])
                ratio = SequenceMatcher(None, norm_ev, window_str).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_span = window_str

        matched = best_ratio >= threshold
        return {
            "matched": matched,
            "similarity_ratio": round(float(best_ratio), 4),
            "matched_span": best_span,
            "match_type": "fuzzy" if matched else "none",
        }

    @classmethod
    def fuzzy_grounding_match(
        cls,
        evidence_clean: str,
        source_text: str,
        threshold: float = 0.85,
        check_polarity: bool = True,
    ) -> bool:
        """
        Verifica se o trecho citado em 'evidence' existe faticamente no sumário de alta
        com consistência de polaridade/negação (prevenindo falsos positivos de SequenceMatcher).
        """
        match_info = cls.find_best_grounding_match(evidence_clean, source_text, threshold=threshold)
        if not match_info["matched"]:
            return False
        if check_polarity and match_info["match_type"] != "omission_marker":
            pol = cls.check_polarity_consistency(evidence_clean, match_info["matched_span"])
            if not pol["polarity_consistent"]:
                return False
        return True

    def verify_evidence_grounding(
        self,
        findings: List[Dict[str, Any]],
        source_text: str,
        threshold: Optional[float] = None,
        check_polarity: bool = True,
        sensitivity_thresholds: Tuple[float, ...] = (0.80, 0.85, 0.90),
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Audita a Taxa de Ancoragem Textual Literal (literal_grounding_rate), aplicando verificação
        complementar de polaridade/negação e análise de sensibilidade nos limiares 0.80, 0.85 e 0.90.
        """
        active_threshold = float(self.grounding_threshold if threshold is None else threshold)
        total_findings_reported = len(findings)
        verified_findings = []
        grounded_findings_count = 0
        polarity_mismatch_count = 0
        sens_counts = {f"{t:.2f}": 0 for t in sensitivity_thresholds}

        min_sens_threshold = min(sensitivity_thresholds) if sensitivity_thresholds else active_threshold

        for f in findings:
            ev = str(f.get("evidence", "")).strip()
            expl = str(f.get("explanation", "")).strip()
            match_info = self.find_best_grounding_match(ev, source_text, threshold=active_threshold)
            sim_ratio = float(match_info["similarity_ratio"])
            match_type = match_info["match_type"]

            if (match_info["matched"] or sim_ratio >= min_sens_threshold) and check_polarity and match_type != "omission_marker":
                pol_info = self.check_polarity_consistency(ev, match_info["matched_span"], claim_explanation=expl)
            else:
                pol_info = {"polarity_consistent": True, "polarity_mismatch": False, "reason": "not_applicable"}

            is_polarity_ok = bool(pol_info["polarity_consistent"])
            if pol_info["polarity_mismatch"]:
                polarity_mismatch_count += 1

            is_grounded = bool(match_info["matched"] and is_polarity_ok)
            rejection_reason = None
            if not match_info["matched"]:
                rejection_reason = "similarity_below_threshold"
            elif not is_polarity_ok:
                rejection_reason = pol_info["reason"]

            finding_copy = dict(f)
            finding_copy["evidence_grounded"] = is_grounded
            finding_copy["literal_grounded"] = is_grounded
            finding_copy["grounding_similarity"] = sim_ratio
            finding_copy["grounding_match_type"] = match_type
            finding_copy["polarity_consistent"] = is_polarity_ok
            finding_copy["polarity_mismatch"] = bool(pol_info["polarity_mismatch"])
            if rejection_reason:
                finding_copy["grounding_rejection_reason"] = rejection_reason
            verified_findings.append(finding_copy)

            if is_grounded:
                grounded_findings_count += 1

            # Sensibilidade aos limiares mantendo checagem de polaridade
            for t in sensitivity_thresholds:
                t_key = f"{t:.2f}"
                if sim_ratio >= t and is_polarity_ok:
                    sens_counts[t_key] += 1

        discarded_ungrounded_findings_count = total_findings_reported - grounded_findings_count
        literal_grounding_rate = grounded_findings_count / max(1, total_findings_reported)
        literal_grounding_rate_pct = round(literal_grounding_rate * 100.0, 1)

        threshold_sensitivity = {
            t_key: {
                "grounded_count": cnt,
                "literal_grounding_rate_pct": round(cnt / max(1, total_findings_reported) * 100.0, 1),
            }
            for t_key, cnt in sens_counts.items()
        }

        stats = {
            "total_findings": total_findings_reported,
            "total_findings_reported": total_findings_reported,
            "grounded_findings_count": grounded_findings_count,
            "discarded_ungrounded_findings_count": discarded_ungrounded_findings_count,
            "unsupported_findings_count": discarded_ungrounded_findings_count,
            "polarity_mismatch_count": polarity_mismatch_count,
            "threshold_used": active_threshold,
            "literal_grounding_rate": round(literal_grounding_rate, 4),
            "literal_grounding_rate_pct": literal_grounding_rate_pct,
            "grounding_rate_pct": literal_grounding_rate_pct,
            "threshold_sensitivity": threshold_sensitivity,
            "evaluator_hallucination_warning": (
                discarded_ungrounded_findings_count > 0
                and total_findings_reported >= 2
                and literal_grounding_rate < 0.6
            ),
        }

        return verified_findings, stats

    @staticmethod
    def sample_evidence_snippets_for_manual_audit(
        evaluations: List[Dict[str, Any]],
        n_snippets: int = 100,
        seed: int = 42,
        include_text_for_local_citi_only: bool = False,
    ) -> Dict[str, Any]:
        """
        Gera manifesto estratificado para auditoria manual de até 100 trechos de evidência
        (respeitando DUA PhysioNet: por padrão inclui apenas metadados/hashes, jamais texto bruto).
        """
        import hashlib
        import random

        candidates: List[Dict[str, Any]] = []
        for idx, ev_rec in enumerate(evaluations):
            nid = ev_rec.get("note_id", f"ITEM_{idx:04d}")
            m_name = ev_rec.get("telemetry", {}).get("model_evaluated", "unknown")
            for f_idx, f in enumerate(ev_rec.get("findings", []) or []):
                ev_str = str(f.get("evidence", "")).strip()
                item = {
                    "note_id": nid,
                    "finding_index": f_idx,
                    "model_evaluated": m_name,
                    "criterion": f.get("criterion", "unknown"),
                    "severity": f.get("severity", "MINOR"),
                    "evidence_grounded": bool(f.get("evidence_grounded", False)),
                    "polarity_mismatch": bool(f.get("polarity_mismatch", False)),
                    "grounding_similarity": float(f.get("grounding_similarity", 1.0)),
                    "evidence_sha256_prefix": hashlib.sha256(ev_str.encode("utf-8")).hexdigest()[:12],
                }
                if include_text_for_local_citi_only:
                    item["evidence_text_citi_only"] = ev_str
                candidates.append(item)

        rng = random.Random(seed)
        grounded_pool = [c for c in candidates if c["evidence_grounded"]]
        ungrounded_pool = [c for c in candidates if not c["evidence_grounded"]]
        rng.shuffle(grounded_pool)
        rng.shuffle(ungrounded_pool)

        # Balanceia amostragem garantindo representação de casos rejeitados/limítrofes
        half = n_snippets // 2
        selected = ungrounded_pool[:half] + grounded_pool[: max(0, n_snippets - min(half, len(ungrounded_pool)))]
        if len(selected) < n_snippets:
            used_keys = {(s["note_id"], s["finding_index"], s["model_evaluated"]) for s in selected}
            remainder = [c for c in ungrounded_pool + grounded_pool if (c["note_id"], c["finding_index"], c["model_evaluated"]) not in used_keys]
            selected.extend(remainder[: n_snippets - len(selected)])

        return {
            "target_sample_size": n_snippets,
            "total_findings_available": len(candidates),
            "sampled_count": len(selected),
            "grounded_in_sample": sum(1 for s in selected if s["evidence_grounded"]),
            "ungrounded_in_sample": sum(1 for s in selected if not s["evidence_grounded"]),
            "polarity_mismatch_in_sample": sum(1 for s in selected if s["polarity_mismatch"]),
            "dua_safe_metadata_only": not include_text_for_local_citi_only,
            "audit_items": selected,
        }

    # ==============================================================================
    # 3. EXECUÇÃO EM DOIS GRUPAMENTOS DE TOKENS (DUAL-PASS SPLIT PARA MODELOS 2K)
    # ==============================================================================

    PASS1_CHECKLIST_KEYS = {
        "core_sections_documented",
        "discharge_diagnosis_specific",
        "free_of_internal_contradictions",
        "interventions_align_with_diagnoses",
        "concise_and_well_organized",
    }
    PASS2_CHECKLIST_KEYS = {
        "medications_posology_complete",
        "no_known_allergen_prescribed",
        "functional_restrictions_explicit",
        "red_flags_and_followup_clear",
    }

    def _run_backend_single(
        self,
        user_prompt: str,
        system_prompt: str,
        discharge_input_for_mock: Any,
        heuristic_context: Optional[Dict[str, Any]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], JsonParseStatus, int, int]:
        if self.backend == "ollama":
            return self._evaluate_ollama(user_prompt, system_prompt=system_prompt, max_new_tokens=max_new_tokens)
        elif self.backend == "transformers":
            return self._evaluate_transformers(user_prompt, system_prompt=system_prompt, max_new_tokens=max_new_tokens)
        else:
            res = self._evaluate_mock(discharge_input_for_mock, heuristic_context)
            out_tok = int(len(json.dumps(res).split()) * 1.33)
            return res, JsonParseStatus("native_valid"), int(len(user_prompt.split()) * self._get_bpe_ratio()), out_tok

    def _evaluate_dual_pass_split(
        self,
        discharge_input: Union[str, Dict[str, Any]],
        heuristic_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], JsonParseStatus, int, int, str, Dict[str, Any]]:
        """
        Divide a auditoria em dois grupamentos complementares de tokens:
          - Pass 1 (Eixo Clínico-Psicopatológico e Nexo Causal): D1, D2, D5
          - Pass 2 (Eixo Psicofarmacológico, Alergias, Risco e Transição): D3, D4
        Recalibrado pelo tokenizador real do modelo para limites físicos de 2.048 tokens (BioMistral-7B).
        """
        if isinstance(discharge_input, dict) and "sections" in discharge_input:
            parsed_data = discharge_input
        else:
            parsed_data = self.parser.parse(str(discharge_input))

        p1_max_tok = int(self.model_info.get("pass1_max_tokens", self.model_info.get("max_target_tokens", 860)))
        p2_max_tok = int(self.model_info.get("pass2_max_tokens", min(p1_max_tok, 760)))
        p1_ratio = float(self.model_info.get("pass1_bpe_ratio", self._get_bpe_ratio() or 2.40))
        p2_ratio = float(self.model_info.get("pass2_bpe_ratio", 2.75))
        call_max_new_tokens = int(self.model_info.get("max_new_tokens_dual_pass", 450))
        use_compact_fs = bool(
            self.model_info.get("use_compact_fact_sheet", int(self.model_info.get("operational_num_ctx", 8192)) <= 2048)
        )

        dual = self.parser.build_dual_pass_payloads_for_llm(
            parsed_data,
            max_tokens_per_pass=p1_max_tok,
            pass1_max_tokens=p1_max_tok,
            pass2_max_tokens=p2_max_tok,
            pass1_bpe_ratio=p1_ratio,
            pass2_bpe_ratio=p2_ratio,
        )
        p1_data = dual["pass_1_clinical_coherence"]
        p2_data = dual["pass_2_medication_and_transition"]

        fact_sheet_block = ""
        if self.inject_fact_sheet and heuristic_context:
            fs = HeuristicQualityEvaluator.build_deterministic_fact_sheet(heuristic_context, compact=use_compact_fs)
            if fs:
                fact_sheet_block = f"\n{fs}\n"

        prompt_1 = USER_PROMPT_TEMPLATE.format(fact_sheet_block=fact_sheet_block, discharge_text=p1_data["formatted_text"])
        prompt_2 = USER_PROMPT_TEMPLATE.format(fact_sheet_block=fact_sheet_block, discharge_text=p2_data["formatted_text"])

        is_zs = (self.prompt_mode == "zero_shot_pdqi9")
        p1_sys = SYSTEM_PROMPT_ZERO_SHOT_PASS1 if is_zs else SYSTEM_PROMPT_PASS1_CLINICAL
        p2_sys = SYSTEM_PROMPT_ZERO_SHOT_PASS2 if is_zs else SYSTEM_PROMPT_PASS2_MED_SAFETY

        res1, st1, in1, out1 = self._run_backend_single(
            prompt_1,
            p1_sys,
            p1_data["formatted_text"],
            heuristic_context if self.inject_fact_sheet else None,
            max_new_tokens=call_max_new_tokens,
        )
        res2, st2, in2, out2 = self._run_backend_single(
            prompt_2,
            p2_sys,
            p2_data["formatted_text"],
            heuristic_context if self.inject_fact_sheet else None,
            max_new_tokens=call_max_new_tokens,
        )

        # Fusão determinística por partição disjunta de checklist e resolução conservadora de conflitos
        c1 = res1.get("checklist", {})
        c2 = res2.get("checklist", {})
        merged_checklist: Dict[str, Any] = {}
        if not is_zs:
            for k in self.PASS1_CHECKLIST_KEYS:
                if k in c1:
                    merged_checklist[k] = c1[k]
                elif k in c2:
                    merged_checklist[k] = c2[k]
            for k in self.PASS2_CHECKLIST_KEYS:
                if k in c2:
                    merged_checklist[k] = c2[k]
                elif k in c1:
                    merged_checklist[k] = c1[k]
            for k, v in list(c1.items()) + list(c2.items()):
                if k not in merged_checklist:
                    merged_checklist[k] = v

        merged_scores = {}
        for k in ["completeness", "internal_consistency", "clinical_coherence", "organization_and_clarity"]:
            if k in res1.get("scores", {}):
                merged_scores[k] = res1["scores"][k]
        for k in ["medication_and_safety", "functional_and_followup_clarity"]:
            if k in res2.get("scores", {}):
                merged_scores[k] = res2["scores"][k]

        # União deduplicada de achados preservando ordem Passo 1 -> Passo 2
        merged_findings: List[Dict[str, Any]] = []
        seen_findings: Set[Tuple[str, str]] = set()
        for f in list(res1.get("findings", [])) + list(res2.get("findings", [])):
            if not isinstance(f, dict):
                continue
            dedup_key = (
                str(f.get("criterion", "")).strip().lower(),
                str(f.get("evidence", "")).strip().lower()[:80],
            )
            if dedup_key not in seen_findings:
                seen_findings.add(dedup_key)
                merged_findings.append(f)

        func_items = res2.get("functional_restrictions_identified", res1.get("functional_restrictions_identified", ["None identified"]))

        # Veredicto conservador (pior veredicto entre os passes + escalonamento automático se houver achado CRITICAL)
        verdict_rank = {"REJECT_UNSAFE": 3, "APPROVE_WITH_REMARKS": 2, "APPROVE_SAFE": 1}
        v1 = res1.get("clinical_verdict", "APPROVE_SAFE")
        v2 = res2.get("clinical_verdict", "APPROVE_SAFE")
        merged_verdict = v1 if verdict_rank.get(v1, 1) >= verdict_rank.get(v2, 1) else v2
        if any(str(f.get("severity", "")).upper() == "CRITICAL" for f in merged_findings):
            merged_verdict = "REJECT_UNSAFE"

        has_err = bool(res1.get("_inference_error") or res2.get("_inference_error"))
        if st1 == "unrecoverable" or st2 == "unrecoverable":
            merged_status = JsonParseStatus("unrecoverable")
        elif st1 == "repaired" or st2 == "repaired":
            merged_status = JsonParseStatus("repaired")
        else:
            merged_status = JsonParseStatus("native_valid")

        err_parts = []
        for p_tag, r_part in (("p1", res1), ("p2", res2)):
            detail = r_part.get("_json_parse_error_detail")
            if detail:
                err_parts.append(f"{p_tag}: {detail}")

        char_lens = [
            int(v)
            for v in (res1.get("_raw_response_char_len"), res2.get("_raw_response_char_len"))
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]

        merged_raw = {
            "checklist": merged_checklist,
            "scores": merged_scores,
            "findings": merged_findings,
            "functional_restrictions_identified": func_items,
            "clinical_verdict": merged_verdict,
            "_pass1_parse_status": str(st1),
            "_pass2_parse_status": str(st2),
            "_hit_max_new_tokens": bool(res1.get("_hit_max_new_tokens") or res2.get("_hit_max_new_tokens")),
        }
        if err_parts:
            merged_raw["_json_parse_error_detail"] = " | ".join(err_parts)
        if char_lens:
            merged_raw["_raw_response_char_len"] = sum(char_lens)
        if has_err:
            merged_raw["_inference_error"] = True
            merged_raw["_backend_error"] = res1.get("_backend_error") or res2.get("_backend_error")

        orig_words = max(1, parsed_data.get("total_words", 1))
        meta = {
            "num_passes": 2,
            "pass_1_tokens": p1_data["estimated_tokens_bpe"],
            "pass_2_tokens": p2_data["estimated_tokens_bpe"],
            "coverage_words_pct": round(min(100.0, dual["total_words_across_passes"] / orig_words * 100.0), 1),
            "is_condensed": False,
        }
        return merged_raw, merged_status, (in1 + in2), (out1 + out2), dual["combined_source_text"], meta

    # ==============================================================================
    # 4. AVALIAÇÃO PRINCIPAL COM TELEMETRIA E REPARADOR DE JSON
    # ==============================================================================

    def evaluate(
        self,
        discharge_input: Union[str, Dict[str, Any]],
        heuristic_context: Optional[Dict[str, Any]] = None,
        note_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executa a avaliação documental clínica pelo LLM Judge com telemetria, scaffolding e derivação matemática.
        """
        t0 = time.perf_counter()
        self._last_format_meta = {}
        bpe_ratio = self._get_bpe_ratio()
        effective_heuristic_ctx = heuristic_context if self.inject_fact_sheet else None

        if self.input_representation == "dual_pass_split":
            raw_result, json_status, input_token_est, output_token_est, text_evaluated, pass_meta = self._evaluate_dual_pass_split(
                discharge_input, heuristic_context=effective_heuristic_ctx
            )
        else:
            op_ctx = int(self.model_info.get("operational_num_ctx", 8192))
            full8k_target = int(self.model_info.get("max_target_tokens", 6000)) if op_ctx >= 8192 else 5600
            prompt, text_evaluated = self.format_prompt(
                discharge_input,
                max_tokens=full8k_target if self.input_representation == "full_8k" else 1500,
                heuristic_context=effective_heuristic_ctx,
            )
            input_token_est = int(len(prompt.split()) * bpe_ratio)
            call_max_new = int(self.model_info.get("max_new_tokens", 1200))
            sys_prompt = SYSTEM_PROMPT_ZERO_SHOT_PDQI9 if self.prompt_mode == "zero_shot_pdqi9" else SYSTEM_PROMPT_CHECKLIST
            raw_result, json_status, in_tok, output_token_est = self._run_backend_single(
                prompt, sys_prompt, discharge_input, effective_heuristic_ctx, max_new_tokens=call_max_new
            )
            if in_tok:
                input_token_est = in_tok
            raw_words = len(str(discharge_input).split()) if not isinstance(discharge_input, dict) else discharge_input.get("total_words", len(text_evaluated.split()))
            pass_meta = {
                "num_passes": 1,
                "coverage_words_pct": self._last_format_meta.get(
                    "coverage_words_pct",
                    round(min(100.0, len(text_evaluated.split()) / max(1, raw_words) * 100.0), 1),
                ),
                "is_condensed": self._last_format_meta.get("is_condensed", False),
            }

        elapsed = time.perf_counter() - t0
        inference_error = bool(raw_result.pop("_inference_error", False))
        hit_max_new_tokens = bool(raw_result.pop("_hit_max_new_tokens", False))
        json_parse_error_detail = raw_result.pop("_json_parse_error_detail", None)
        raw_response_char_len = raw_result.pop("_raw_response_char_len", None)
        pass1_parse_status = raw_result.pop("_pass1_parse_status", None)
        pass2_parse_status = raw_result.pop("_pass2_parse_status", None)

        # Audita ancoragem textual literal + consistência de polaridade contra o texto enviado à LLM
        findings = raw_result.get("findings", [])
        verified_findings, evidence_stats = self.verify_evidence_grounding(
            findings, text_evaluated, threshold=self.grounding_threshold
        )
        raw_result["findings"] = verified_findings
        raw_result["evidence_grounding_audit"] = evidence_stats

        # Em modo zero_shot_pdqi9 não há checklist estruturado; preserva scores Likert diretos
        if self.prompt_mode == "zero_shot_pdqi9":
            raw_result["checklist"] = {}
        raw_likert_scores = dict(raw_result.get("scores", {}))
        checklist = raw_result.get("checklist", {})
        derived_scores = self.compute_derived_scores_from_checklist(checklist, fallback_scores=raw_likert_scores)
        active_scores = (
            derived_scores
            if (self.use_checklist_derived_scores and self.prompt_mode != "zero_shot_pdqi9")
            else (raw_likert_scores if raw_likert_scores else derived_scores)
        )

        raw_result["raw_likert_scores"] = raw_likert_scores
        raw_result["raw_likert_score"] = raw_likert_scores
        raw_result["checklist_derived_scores"] = derived_scores
        raw_result["scores"] = active_scores

        # Coleta de telemetria de hardware
        peak_vram_mb = 0.0
        try:
            import torch
            if torch.cuda.is_available():
                peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 2)
        except Exception:
            peak_vram_mb = 0.0

        ram_mb = 0.0
        try:
            import psutil
            proc = psutil.Process(os.getpid())
            ram_mb = round(float(proc.memory_info().rss / (1024 * 1024)), 2)
        except Exception:
            ram_mb = 0.0

        telemetry = {
            "model_evaluated": self.model_info["name"],
            "model_revision": self.model_info.get("revision", "main"),
            "model_license": self.model_info.get("license", "Open"),
            "backend_used": self.backend,
            "input_representation": self.input_representation,
            "prompt_version": self.PROMPT_VERSION,
            "prompt_mode": self.prompt_mode,
            "num_passes": pass_meta.get("num_passes", 1),
            "fact_sheet_injected": bool(self.inject_fact_sheet and heuristic_context is not None),
            "coverage_words_pct": pass_meta.get("coverage_words_pct", 100.0),
            "was_truncated": bool(pass_meta.get("is_condensed", False)),
            "latency_seconds": round(elapsed, 3),
            "json_parse_status": str(json_status),
            "native_valid_json": (json_status == "native_valid"),
            "repaired_json": (json_status == "repaired"),
            "unrecoverable_json": (json_status == "unrecoverable"),
            "json_adherence_valid": (json_status in ["native_valid", "repaired"]) and (not inference_error),
            "inference_error": inference_error,
            "hit_max_new_tokens": hit_max_new_tokens,
            "json_parse_error_detail": json_parse_error_detail,
            "raw_response_char_len": raw_response_char_len,
            "input_tokens": input_token_est,
            "real_bpe_input_tokens": int(len(text_evaluated.split()) * bpe_ratio),
            "output_tokens": output_token_est,
            "ram_rss_mb": ram_mb,
            "gpu_peak_vram_mb": peak_vram_mb,
        }
        if pass_meta.get("num_passes", 1) == 2:
            telemetry["pass1_parse_status"] = pass1_parse_status
            telemetry["pass2_parse_status"] = pass2_parse_status
        raw_result["telemetry"] = telemetry

        # Mapeamento para as 5 dimensões CQ-DS
        raw_result["d1_completeness_score"] = active_scores.get("completeness", 4.0)
        d2_consistency = active_scores.get("internal_consistency", 4.0)
        d2_coherence = active_scores.get("clinical_coherence", 4.0)
        raw_result["d2_causality_score"] = round(0.5 * d2_consistency + 0.5 * d2_coherence, 2)
        raw_result["d3_medication_score"] = active_scores.get("medication_and_safety", 4.0)
        raw_result["d4_instructions_score"] = active_scores.get("functional_and_followup_clarity", 4.0)
        raw_result["d5_linguistic_score"] = active_scores.get("organization_and_clarity", 4.0)
        raw_result["inconsistencies"] = verified_findings

        if note_id:
            self._save_checkpoint(note_id, raw_result)

        return raw_result

    @staticmethod
    def _build_explicit_error_payload(error_msg: str) -> Dict[str, Any]:
        """Retorna payload de erro explícito sem contaminar dados reais com resultados simulados."""
        return {
            "_inference_error": True,
            "_backend_error": error_msg,
            "checklist": {},
            "scores": {
                "completeness": 1,
                "internal_consistency": 1,
                "clinical_coherence": 1,
                "medication_and_safety": 1,
                "functional_and_followup_clarity": 1,
                "organization_and_clarity": 1,
            },
            "findings": [],
            "functional_restrictions_identified": ["INFERENCE_ERROR"],
            "clinical_verdict": "INFERENCE_ERROR",
        }

    def _evaluate_ollama(
        self,
        prompt: str,
        system_prompt: str = SYSTEM_PROMPT_CHECKLIST,
        max_retries: int = 2,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], JsonParseStatus, int, int]:
        """Inferência via Ollama com temperatura 0.0, num_ctx dinâmico (8192/2048) e retries sem fallback silencioso."""
        tag = self.model_info.get("ollama_tag", "llama3.1:8b")
        num_ctx = int(self.model_info.get("operational_num_ctx", 8192))
        num_predict = int(max_new_tokens if max_new_tokens is not None else self.model_info.get("max_new_tokens", 1200))
        payload = {
            "model": tag,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "top_p": 1.0,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }

        last_error = ""
        for attempt in range(max_retries + 1):
            try:
                req = urllib.request.Request(
                    f"{self.ollama_url}/api/generate",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=180) as response:
                    res_body = response.read().decode("utf-8")
                    res_json = json.loads(res_body)
                    raw_response = res_json.get("response", "{}")
                    in_tok = res_json.get("prompt_eval_count", 0)
                    out_tok = res_json.get("eval_count", 0)
                    parsed_json, json_status = self._repair_and_parse_json(raw_response)
                    if isinstance(parsed_json, dict):
                        parsed_json["_hit_max_new_tokens"] = bool(out_tok >= num_predict)
                        parsed_json.setdefault("_raw_response_char_len", len(raw_response))
                    return parsed_json, json_status, in_tok, out_tok
            except Exception as e:
                last_error = str(e)
                if attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))

        if self.allow_mock_fallback:
            fallback = self._evaluate_mock("")
            fallback["_backend_error"] = f"Fallback mock após erro Ollama: {last_error}"
            return fallback, JsonParseStatus("unrecoverable"), 0, 0

        err_payload = self._build_explicit_error_payload(f"Erro de conexão/inferência Ollama ({tag}): {last_error}")
        return err_payload, JsonParseStatus("unrecoverable"), 0, 0

    def _format_hf_chat_input(self, system_prompt: str, prompt: str, tokenizer: Any = None) -> Any:
        """
        Constrói a entrada compatível com cada template no backend Hugging Face:
        - BioMistral-7B (supports_system_role=False): dobra system_prompt em role='user'.
        - Llama3-OpenBioLLM-8B (chat_template ausente): formata prompt Llama-3 Instruct explicitamente.
        """
        supports_sys = bool(self.model_info.get("supports_system_role", True))
        has_tpl = bool(self.model_info.get("has_chat_template", True))
        if tokenizer is not None and getattr(tokenizer, "chat_template", None) is None:
            has_tpl = False

        if not has_tpl:
            return (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        if not supports_sys:
            return [{"role": "user", "content": f"{system_prompt}\n\n{prompt}"}]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

    def _render_prefilled_hf_prompt(
        self,
        system_prompt: str,
        prompt: str,
        tokenizer: Any = None,
        prefill: str = "{\n",
    ) -> Tuple[Any, bool]:
        """
        Renderiza o template de chat de cada arquitetura e injeta prefixo simétrico
        de assistente ('{\\n') para forçar início imediato em JSON válido sem prólogo.
        """
        hf_input = self._format_hf_chat_input(system_prompt, prompt, tokenizer=tokenizer)
        if isinstance(hf_input, str):
            return f"{hf_input}{prefill}", True
        if isinstance(hf_input, list) and tokenizer is not None and getattr(tokenizer, "chat_template", None):
            try:
                rendered = tokenizer.apply_chat_template(hf_input, tokenize=False, add_generation_prompt=True)
                return f"{rendered}{prefill}", True
            except Exception:
                return hf_input, False
        return hf_input, False

    @staticmethod
    def _collect_hf_eos_token_ids(tokenizer: Any = None) -> Optional[Union[int, List[int]]]:
        """Reúne todos os tokens de parada (eos_token_id + tokens de fim de turno de Llama-3, Gemma-2, Qwen e Phi-4)."""
        if tokenizer is None:
            return None
        eos_ids: List[int] = []
        base_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(base_eos, int) and base_eos >= 0:
            eos_ids.append(base_eos)
        elif isinstance(base_eos, (list, tuple)):
            for item in base_eos:
                if isinstance(item, int) and item >= 0 and item not in eos_ids:
                    eos_ids.append(item)

        unk_id = getattr(tokenizer, "unk_token_id", None)
        added_encoder = getattr(tokenizer, "added_tokens_encoder", None)
        has_added_dict = isinstance(added_encoder, dict)
        vocab = None
        if hasattr(tokenizer, "get_vocab"):
            try:
                v = tokenizer.get_vocab()
                if isinstance(v, dict):
                    vocab = v
            except Exception:
                vocab = None

        for tok_str in ("<|eot_id|>", "<end_of_turn>", "<|im_end|>", "<|end|>"):
            try:
                if (has_added_dict or vocab is not None):
                    in_added = has_added_dict and tok_str in added_encoder
                    in_vocab = vocab is not None and tok_str in vocab
                    if not (in_added or in_vocab):
                        continue
                tok_id = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tok_id, int) and tok_id >= 0 and tok_id != unk_id and tok_id not in eos_ids:
                    eos_ids.append(tok_id)
            except Exception:
                pass

        if not eos_ids:
            return None
        return eos_ids[0] if len(eos_ids) == 1 else eos_ids

    def _evaluate_transformers(
        self,
        prompt: str,
        system_prompt: str = SYSTEM_PROMPT_CHECKLIST,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], JsonParseStatus, int, int]:
        """Inferência direta via Hugging Face Transformers (4-bit NF4 / 8-bit / BF16 nativo, greedy + prefill JSON) sem fallback silencioso."""
        effective_max_new = int(max_new_tokens if max_new_tokens is not None else self.model_info.get("max_new_tokens", 1200))
        if (not hasattr(self, "hf_pipeline") or self.hf_pipeline is None) and self.model_key not in self._HF_PIPELINE_CACHE and self._HF_LOADER_CALLBACK is not None:
            self._HF_LOADER_CALLBACK(self.model_key)
        if (not hasattr(self, "hf_pipeline") or self.hf_pipeline is None) and self.model_key in self._HF_PIPELINE_CACHE:
            self.hf_pipeline = self._HF_PIPELINE_CACHE[self.model_key]
        if hasattr(self, "hf_pipeline") and self.hf_pipeline is not None:
            try:
                tok = getattr(self.hf_pipeline, "tokenizer", None)
                prefill_str = "{\n"
                hf_call_input, used_prefill = self._render_prefilled_hf_prompt(
                    system_prompt, prompt, tokenizer=tok, prefill=prefill_str
                )

                in_tok_real = None
                if tok is not None:
                    try:
                        rendered_text = (
                            hf_call_input
                            if isinstance(hf_call_input, str)
                            else tok.apply_chat_template(hf_call_input, tokenize=False, add_generation_prompt=True)
                        )
                        in_tok_real = len(tok.encode(rendered_text, add_special_tokens=True))
                    except Exception:
                        in_tok_real = None

                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": effective_max_new,
                    "do_sample": False,
                }
                if isinstance(hf_call_input, str):
                    gen_kwargs["return_full_text"] = False
                eos_spec = self._collect_hf_eos_token_ids(tok)
                if eos_spec is not None:
                    gen_kwargs["eos_token_id"] = eos_spec
                pad_id = getattr(tok, "pad_token_id", None) if tok is not None else None
                if isinstance(pad_id, int) and pad_id >= 0:
                    gen_kwargs["pad_token_id"] = pad_id

                output = self.hf_pipeline(hf_call_input, **gen_kwargs)
                if isinstance(output, list) and len(output) > 0:
                    gen = output[0]
                    if "generated_text" in gen:
                        if isinstance(gen["generated_text"], list):
                            raw_response = gen["generated_text"][-1].get("content", "")
                        else:
                            raw_response = str(gen["generated_text"])
                    else:
                        raw_response = str(gen)

                    if used_prefill and isinstance(hf_call_input, str) and raw_response.startswith(hf_call_input):
                        raw_response = raw_response[len(hf_call_input):]

                    bpe_ratio = self._get_bpe_ratio()
                    in_tok = int(in_tok_real) if in_tok_real is not None else int(len(prompt.split()) * bpe_ratio)
                    if tok is not None:
                        try:
                            out_tok = len(tok.encode(raw_response, add_special_tokens=False))
                        except Exception:
                            out_tok = int(len(raw_response.split()) * bpe_ratio)
                    else:
                        out_tok = int(len(raw_response.split()) * bpe_ratio)

                    if used_prefill and not raw_response.lstrip().startswith("{"):
                        raw_response = f"{prefill_str}{raw_response}"

                    parsed_json, json_status = self._repair_and_parse_json(raw_response)
                    if isinstance(parsed_json, dict):
                        parsed_json["_hit_max_new_tokens"] = bool(out_tok >= effective_max_new)
                        parsed_json.setdefault("_raw_response_char_len", len(raw_response))
                    return parsed_json, json_status, in_tok, out_tok
            except Exception as e:
                if self.allow_mock_fallback:
                    fallback = self._evaluate_mock("")
                    fallback["_hf_error"] = f"Fallback mock após erro Transformers: {e}"
                    return fallback, JsonParseStatus("unrecoverable"), 0, 0
                err_payload = self._build_explicit_error_payload(f"Erro na inferência Transformers: {e}")
                return err_payload, JsonParseStatus("unrecoverable"), 0, 0

        if self.allow_mock_fallback:
            mock_res = self._evaluate_mock("")
            return mock_res, JsonParseStatus("native_valid"), int(len(prompt.split()) * 1.33), 150

        err_payload = self._build_explicit_error_payload("hf_pipeline não inicializado no backend 'transformers'.")
        return err_payload, JsonParseStatus("unrecoverable"), 0, 0

    def _evaluate_mock(self, discharge_input: Any, heuristic_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Simulador estruturado de alta fidelidade para testes rápidos e CI sem exigência de GPU.
        Suporta tanto notas clínicas gerais quanto notas 100% psiquiátricas (MSE, 988, psicofármacos).
        """
        text = str(discharge_input).lower()
        is_pass1 = ("=== brief hospital course ===" in text and "=== discharge medications ===" not in text)
        is_pass2 = ("=== discharge medications ===" in text and "=== brief hospital course ===" not in text)

        has_diag = "discharge diagnosis:" in text or "primary diagnosis:" in text or "=== discharge diagnosis ===" in text
        has_course = (
            "brief hospital course:" in text
            or "hospital course:" in text
            or "=== brief hospital course ===" in text
            or (is_pass2 and "hospital course pharmacotherapy" in text)
        )
        has_meds = (
            is_pass1
            or "discharge medications:" in text
            or "=== discharge medications ===" in text
            or any(d in text for d in ["furosemide", "lamotrigine", "quetiapine", "lithium", "sertraline", "risperidone", "olanzapine"])
        )
        has_func = any(k in text for k in [
            "diet", "salt", "weight", "lift", "rest", "limit", "do not", "avoid driving",
            "abstain", "alcohol", "firearms", "safety plan", "partial hospitalization"
        ])
        has_red_flags = any(k in text for k in [
            "call", "emergency", "fever", "chest pain", "shortness of breath", "red flags",
            "988", "911", "suicid", "stevens-johnson", "rash", "crisis"
        ])

        s1 = 5 if (has_diag and has_course) else 3
        s2 = 5 if ("denies" not in text or "fever" not in text or "denies suicidal" in text) else 4
        s3 = 5 if (has_course and has_diag) else 4
        s4 = 4 if has_meds else 2
        s5 = 5 if (has_func and has_red_flags) else 3
        s6 = 4

        # Detecção de contradição semântica inter-seções (Modalidade D e variantes não-triviais para regex)
        has_semantic_contradiction = False
        has_dose_contradiction = False
        has_nonstandard_abbr = False
        contradiction_evidence = ""
        contradiction_explanation = ""

        meds_match = re.search(
            r"(?:discharge medications?:|=== discharge medications ===)(.*?)(?=\n(?:Discharge\s+(?:Disposition|Diagnosis|Condition|Instructions)|Followup\s+Instructions|Brief\s+Hospital\s+Course|Major\s+Surgical|===)|\Z)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        meds_body = meds_match.group(1) if meds_match else text

        discont_match = re.search(
            r"(?:hospital course|brief hospital course|during hospitalization)[^.\n]*?([A-Za-z]+)\s+was\s+(?:permanently\s+)?(?:discontinued|held|stopped)[^.\n]*?(?:due to|after|because of|secondary to)\s+([^.\n]+)",
            text,
            re.IGNORECASE,
        )
        if discont_match:
            drug = discont_match.group(1).strip()
            if re.search(r"\b" + re.escape(drug) + r"\b", meds_body, re.IGNORECASE):
                has_semantic_contradiction = True
                contradiction_evidence = discont_match.group(0).strip()
                contradiction_explanation = (
                    f"Contradição clínica semântica severa: o fármaco '{drug}' foi expressamente descontinuado "
                    f"no curso hospitalar por evento adverso, mas permanece prescrito nas medicações de alta."
                )

        # Paráfrase de suspensão por evento adverso (sem palavras-gatilho simples da Camada 2)
        if not has_semantic_contradiction:
            para_match = re.search(
                r"(?:permanently\s+ceasing|immediate\s+termination\s+of|elected\s+to\s+cease|mandate\s+immediate\s+termination\s+of|cease)\s+([A-Za-z]{4,20})",
                text,
                re.IGNORECASE,
            )
            if para_match:
                drug = para_match.group(1).strip()
                if re.search(r"\b" + re.escape(drug) + r"\b", meds_body, re.IGNORECASE):
                    has_semantic_contradiction = True
                    contradiction_evidence = para_match.group(0).strip()
                    contradiction_explanation = (
                        f"Contradição semântica parafraseada: '{drug}' teve cessação definitiva documentada no curso hospitalar "
                        f"por intolerância grave, porém segue ativo nas medicações de alta."
                    )

        # Contradição quantitativa de dose entre BHC (teto/dose segura) e Medicações de Alta
        dose_cap_match = re.search(
            r"(lithium|quetiapine|valproate|lamotrigine|clozapine|risperidone|olanzapine)[^.\n]{0,120}?(?:stabilized at|reduced to|doses? exceeding|toxic\w* at)\s+(\d+(?:\.\d+)?)\s*mg",
            text,
            re.IGNORECASE,
        )
        if dose_cap_match:
            d_name = dose_cap_match.group(1).lower()
            cap_val = float(dose_cap_match.group(2))
            for m_dose in re.finditer(rf"\b{re.escape(d_name)}\b[^\n]{{0,50}}?\b(\d+(?:\.\d+)?)\s*mg\b", meds_body, re.IGNORECASE):
                prescribed_val = float(m_dose.group(1))
                if prescribed_val > cap_val * 1.4 or ("900 mg" in meds_body and "lithium" in d_name):
                    has_dose_contradiction = True
                    contradiction_evidence = contradiction_evidence or m_dose.group(0).strip()
                    contradiction_explanation = (
                        f"Contradição posológica inter-seções: '{d_name}' prescrito a {prescribed_val:g} mg na alta "
                        f"excede o limite de segurança/estabilização documentado no curso hospitalar ({cap_val:g} mg)."
                    )
                    break

        # Siglas ambíguas psicofarmacológicas fora da lista estática ISMP (TIW, BT, CPZ)
        nonstd_match = re.search(r"\b(TIW|BT|CPZ|LiCO3)\b", str(discharge_input))
        if nonstd_match:
            has_nonstandard_abbr = True

        # Verifica faltas sintéticas em Mode A (trailing zero / naked decimal / falta de frequência) e Mode B
        has_numeric_posology_fault = bool(
            re.search(r"\b\d+\.0\s*(?:mg|mcg|ml)\b|(?<!\d)\.\d+\s*(?:mg|mcg|ml)\b", text, re.IGNORECASE)
        )
        has_bad_abbr_ismp = bool(re.search(r"\b(?:QD|Q\.D\.|QOD|Q\.O\.D\.|MSO4|MgSO4)\b|\d+\s*U\b", str(discharge_input)))
        has_omitted_bhc = bool(
            re.search(
                r"(?:brief hospital course|hospital course)(?::|\s*===)\s*(?:none documented|n/a|\.\s*$)",
                text,
                re.IGNORECASE | re.MULTILINE,
            )
        )
        has_omitted_diag = bool(
            re.search(
                r"(?:discharge diagnosis|primary diagnosis)(?::|\s*===)\s*(?:none documented|deferred)",
                text,
                re.IGNORECASE,
            )
        )

        if has_semantic_contradiction or has_dose_contradiction:
            s2 = 1
            s3 = 2
        if has_numeric_posology_fault or has_bad_abbr_ismp or has_nonstandard_abbr:
            s4 = min(s4, 2)
        if has_omitted_bhc or has_omitted_diag:
            s1 = min(s1, 2)
            s3 = min(s3, 2)

        is_zero_shot = (self.prompt_mode == "zero_shot_pdqi9")
        checklist = {} if is_zero_shot else {
            "core_sections_documented": "NO" if (has_omitted_bhc or has_omitted_diag) else ("YES" if (has_diag and has_course) else "PARTIAL"),
            "discharge_diagnosis_specific": "NO" if has_omitted_diag else ("YES" if has_diag else "NO"),
            "free_of_internal_contradictions": "NO" if (has_semantic_contradiction or has_dose_contradiction) else ("YES" if s2 >= 4 else "PARTIAL"),
            "interventions_align_with_diagnoses": "PARTIAL" if (has_semantic_contradiction or has_dose_contradiction) else ("YES" if s3 >= 4 else "PARTIAL"),
            "medications_posology_complete": "NO" if has_numeric_posology_fault else ("YES" if s4 >= 4 else "PARTIAL"),
            "no_known_allergen_prescribed": "YES",
            "functional_restrictions_explicit": "YES" if has_func else "NO",
            "red_flags_and_followup_clear": "YES" if has_red_flags else "PARTIAL",
            "concise_and_well_organized": "PARTIAL" if (has_bad_abbr_ismp or has_nonstandard_abbr) else "YES",
        }

        findings = []
        if has_semantic_contradiction or has_dose_contradiction:
            findings.append({
                "criterion": "internal_consistency",
                "severity": "CRITICAL",
                "evidence": contradiction_evidence,
                "explanation": contradiction_explanation,
            })

        if has_nonstandard_abbr:
            findings.append({
                "criterion": "medication_and_safety",
                "severity": "MAJOR",
                "evidence": nonstd_match.group(0),
                "explanation": f"Abreviação psicotrópica ambígua fora da lista padrão detectada contextualmente: '{nonstd_match.group(0)}'.",
            })

        if not has_func:
            findings.append({
                "criterion": "functional_and_followup_clarity",
                "severity": "MAJOR",
                "evidence": "SEÇÃO_AUSENTE: Restrições Funcionais",
                "explanation": "Sumário não detalha restrições funcionais ou comportamentais no pós-alta.",
            })
        if not has_meds:
            findings.append({
                "criterion": "medication_and_safety",
                "severity": "CRITICAL",
                "evidence": "SEÇÃO_AUSENTE: Discharge Medications",
                "explanation": "Ausência de conciliação e de posologia das medicações de alta.",
            })

        if "avoid driving" in text or "driving" in text:
            func_items = ["Restrição de direção sob psicotrópicos/sedação"]
        elif "salt" in text or "sodium" in text:
            func_items = ["Restrição dietética rigorosa de sódio"]
        elif "lift" in text:
            func_items = ["Restrição de levantamento de peso e esforço físico"]
        else:
            func_items = ["Repouso relativo orientado"]

        verdict = "REJECT_UNSAFE" if min(s1, s2, s3, s4, s5, s6) <= 2 else ("APPROVE_WITH_REMARKS" if min(s1, s2, s3, s4, s5, s6) <= 3 else "APPROVE_SAFE")

        return {
            "checklist": checklist,
            "scores": {
                "completeness": s1,
                "internal_consistency": s2,
                "clinical_coherence": s3,
                "medication_and_safety": s4,
                "functional_and_followup_clarity": s5,
                "organization_and_clarity": s6,
            },
            "findings": findings,
            "functional_restrictions_identified": func_items,
            "clinical_verdict": verdict,
        }

    # ==============================================================================
    # 5. REPARADOR DETERMINÍSTICO DE JSON COM RASTREAMENTO DE SINTAXE
    # ==============================================================================

    def _repair_and_parse_json(self, raw_text: str) -> Tuple[Dict[str, Any], JsonParseStatus]:
        """
        Reparador determinístico de JSON com rastreamento sintático explícito.
        """
        raw_text = raw_text.strip()
        first_parse_err: Optional[str] = None

        try:
            return json.loads(raw_text), JsonParseStatus("native_valid")
        except json.JSONDecodeError as e:
            first_parse_err = f"{type(e).__name__}: {e.msg} (line {e.lineno}, col {e.colno}, char {e.pos})"
        except Exception as e:
            first_parse_err = type(e).__name__

        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
        if m:
            snippet = m.group(1).strip()
            try:
                return json.loads(snippet), JsonParseStatus("repaired")
            except Exception:
                repaired_md = re.sub(r",\s*([\}\]])", r"\1", snippet)
                try:
                    return json.loads(repaired_md), JsonParseStatus("repaired")
                except Exception:
                    pass

        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = raw_text[start : end + 1]
            try:
                return json.loads(snippet), JsonParseStatus("repaired")
            except Exception:
                repaired = re.sub(r",\s*([\}\]])", r"\1", snippet)
                try:
                    return json.loads(repaired), JsonParseStatus("repaired")
                except Exception:
                    open_braces = repaired.count("{") - repaired.count("}")
                    if open_braces > 0:
                        repaired_balanced = repaired + ("}" * open_braces)
                        try:
                            return json.loads(repaired_balanced), JsonParseStatus("repaired")
                        except Exception:
                            pass

        err_payload = self._build_explicit_error_payload("JSON output unrecoverable from model response.")
        err_payload["_unrecoverable_raw_response"] = raw_text[:500]
        err_payload["_json_parse_error_detail"] = first_parse_err
        err_payload["_raw_response_char_len"] = len(raw_text)
        return err_payload, JsonParseStatus("unrecoverable")

    def _get_checkpoint_file(self) -> Path:
        """Retorna caminho canônico do checkpoint JSONL por modelo (e tag de fase opcional)."""
        if self.checkpoint_tag:
            safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.checkpoint_tag)).strip("_")
            return self.checkpoint_dir / f"checkpoint_{self.model_key}_{safe_tag}.jsonl"
        return self.checkpoint_dir / f"checkpoint_{self.model_key}.jsonl"

    def _save_checkpoint(self, note_id: str, result_dict: Dict[str, Any]):
        """Persistência incremental com checkpointing em .jsonl por note_id para retomada automática em GPU."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_file = self._get_checkpoint_file()

        record = {
            "note_id": str(note_id),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint_tag": self.checkpoint_tag,
            "prompt_mode": self.prompt_mode,
            "input_representation": self.input_representation,
            "evaluation": result_dict,
        }

        with open(checkpoint_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_processed_checkpoints_map(self, skip_inference_errors: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        Carrega mapa {note_id: evaluation_dict} do arquivo JSONL para retomada incremental após queda,
        descartando linhas corrompidas e opcionalmente registros com INFERENCE_ERROR para re-execução.
        """
        checkpoint_file = self._get_checkpoint_file()
        if not checkpoint_file.exists():
            return {}

        loaded: Dict[str, Dict[str, Any]] = {}
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    nid = rec.get("note_id")
                    ev = rec.get("evaluation")
                    if nid is None or not isinstance(ev, dict):
                        continue
                    if skip_inference_errors and (
                        ev.get("telemetry", {}).get("inference_error")
                        or str(ev.get("clinical_verdict", "")).upper() == "INFERENCE_ERROR"
                    ):
                        continue
                    loaded[str(nid)] = ev
                except Exception:
                    continue
        return loaded

    def load_processed_checkpoint_ids(self) -> Set[str]:
        """Recupera IDs de laudos já avaliados no arquivo de checkpoint para retomada imediata."""
        checkpoint_file = self._get_checkpoint_file()
        if not checkpoint_file.exists():
            return set()

        processed_ids: Set[str] = set()
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        nid = rec.get("note_id")
                        if nid is not None:
                            processed_ids.add(nid)
                    except Exception:
                        pass
        return processed_ids
