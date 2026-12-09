"""
pipeline/synthetic_degradation.py
Módulo de Degradação Sintética Controlada para Testes de Sensibilidade, Robustez e Validação (Artigo SBC).

Reclassificação Epistemológica e Quebra de Circularidade:
- Modalidades A (strip_posology), B (omit_sections) e C (inject_bad_abbreviations):
  Reclassificadas explicitamente como TESTES DE SANIDADE / INTEGRIDADE FUNCIONAL das camadas determinísticas
  (Camadas 1 e 2), reportando separadamente Camadas 1-2, LLM isolado e Pipeline Híbrido.
- Modalidade D (inject_semantic_contradiction) + 3 Perturbações Não-Triviais para Regex:
  Concentram o peso inferencial de valor do Juiz LLM (Camada 3), incluindo:
    1. Paráfrase de suspensão por evento adverso sem gatilhos lexicais simples (bypassa NLI regex da Camada 2).
    2. Contradição quantitativa de dose entre Curso Hospitalar e Medicações de Alta com 5 campos intactos.
    3. Abreviações psicotrópicas ambíguas fora da lista estática ISMP (TIW, BT, CPZ, LiCO3).
- Suporta gradientes de severidade/taxa pareados (5%, 15%, 30%) para análise de dose-resposta.
- Inclui perturbação pareada clinicamente neutra (inject_neutral_verbosity_padding) para o teste corrigido
  de viés de extensão (MedJUDGE).
"""

import re
import random
from typing import Dict, Any, List, Tuple, Optional


MODALITY_ROLES: Dict[str, str] = {
    "strip_posology": "deterministic_sanity_check",
    "modality_a": "deterministic_sanity_check",
    "omit_sections": "deterministic_sanity_check",
    "modality_b": "deterministic_sanity_check",
    "inject_bad_abbreviations": "deterministic_sanity_check",
    "modality_c": "deterministic_sanity_check",
    "inject_semantic_contradiction": "primary_semantic_inference",
    "modality_d": "primary_semantic_inference",
    "paraphrased_contradiction": "primary_semantic_inference",
    "modality_d_paraphrase": "primary_semantic_inference",
    "dose_contradiction": "primary_semantic_inference",
    "modality_d_dose": "primary_semantic_inference",
    "ambiguous_nonstandard_abbr": "primary_semantic_inference",
    "modality_d_abbr": "primary_semantic_inference",
    "modality_d_nontrivial": "primary_semantic_inference",
}


class ClinicalDegradationEngine:
    """Motor de introdução de ruídos, falhas clínicas plausíveis e padding neutro para validação rigorosa."""

    _TOP_SECTION_LOOKAHEAD: str = (
        r"(?=\n(?:Service|Allergies|Chief\s+Complaint|Major\s+Surgical[^\n:]*|"
        r"History\s+of\s+Present\s+Illness|Past\s+Medical\s+History|Past\s+Psychiatric\s+History|"
        r"Social\s+History|Family\s+History|Physical\s+Exam|Mental\s+Status\s+Exam|"
        r"Pertinent\s+Results|Brief\s+Hospital\s+Course|Hospital\s+Course|"
        r"Medications?\s+on\s+Admission|Discharge\s+Medications?|Medications?\s+on\s+Discharge|"
        r"Discharge\s+Disposition|Discharge\s+Diagnosis|Primary\s+Diagnosis|"
        r"Discharge\s+Condition|Discharge\s+Instructions|Followup\s+Instructions|Facility)\s*:|\Z)"
    )

    NEUTRAL_BOILERPLATE_SENTENCES: List[str] = [
        "The inpatient care unit maintained routine orientation schedules and standard environmental documentation throughout the hospital stay.",
        "Administrative intake forms, routine nursing shift handoffs, and general ward census logs were archived within the standard chart workflow.",
        "Environmental orientation to the therapeutic milieu, meal schedules, visiting hours, and shared unit areas was provided upon arrival on the floor.",
        "Multidisciplinary team rounds occurred on scheduled weekday mornings to review general institutional logistics and routine care coordination.",
        "Standard hospital identification bands, dietary preference cards, and routine unit orientation pamphlets were reviewed with nursing support.",
        "Chart transcription followed institutional formatting templates for administrative timestamps and sequential narrative continuity.",
        "Routine social work scheduling logs and standard community resource directories were included in the administrative packet per unit protocol.",
        "General facility safety walkthroughs and routine unit attendance logs remained consistent with standard inpatient administrative policies.",
    ]

    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(seed)
        self.last_injected_defects: List[Dict[str, Any]] = []

    @staticmethod
    def get_modality_role(mode: str) -> str:
        """Retorna papel experimental da modalidade (sanity determinístico vs. inferência semântica)."""
        return MODALITY_ROLES.get(mode, "primary_semantic_inference")

    @classmethod
    def _extract_allergies_lower(cls, text: str) -> str:
        m = re.search(
            rf"(?:Allergies?:)\s*(.*?){cls._TOP_SECTION_LOOKAHEAD}",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        return m.group(1).lower() if m else ""

    @staticmethod
    def _select_target_drug(
        text: str,
        target_drug: Optional[str] = None,
        exclude_drugs: Optional[List[str]] = None,
    ) -> str:
        psych_candidates = [
            "Lamotrigine", "Lithium", "Clozapine", "Olanzapine", "Quetiapine",
            "Risperidone", "Haloperidol", "Sertraline", "Venlafaxine", "Valproate",
            "Divalproex", "Fluoxetine", "Escitalopram", "Aripiprazole", "Lorazepam",
        ]
        general_candidates = [
            "Lisinopril", "Metoprolol Tartrate", "Furosemide", "Aspirin",
            "Atorvastatin", "Amlodipine", "Spironolactone",
        ]
        excluded = {d.lower() for d in (exclude_drugs or [])}
        allergies_low = ClinicalDegradationEngine._extract_allergies_lower(text)

        if target_drug:
            return target_drug

        for cand in psych_candidates + general_candidates:
            c_low = cand.lower()
            if c_low in excluded or c_low in allergies_low:
                continue
            if re.search(r"\b" + re.escape(cand) + r"\b", text, re.IGNORECASE):
                return cand

        for fallback in ["Lamotrigine", "Quetiapine", "Lithium", "Lisinopril"]:
            if fallback.lower() not in excluded and fallback.lower() not in allergies_low:
                return fallback
        return "Lamotrigine" if "psych" in text.lower() else "Lisinopril"

    @classmethod
    def _insert_into_bhc(cls, text: str, statement: str) -> str:
        bhc_pat = re.compile(
            rf"((?:Brief Hospital Course|Hospital Course):\s*)(.*?){cls._TOP_SECTION_LOOKAHEAD}",
            re.DOTALL | re.IGNORECASE,
        )
        m = bhc_pat.search(text)
        if m:
            head = m.group(1)
            body = m.group(2).rstrip()
            updated = f"{head}{body}\n{statement}\n"
            return text[:m.start()] + updated + text[m.end():]
        return f"Brief Hospital Course: Patient was admitted for acute clinical stabilization.\n{statement}\n\n" + text

    @classmethod
    def _ensure_med_in_discharge_medications(
        cls,
        text: str,
        drug_name: str,
        med_line: str,
        force_append_line: bool = False,
    ) -> str:
        meds_pat = re.compile(
            rf"((?:Discharge Medications?|Medications on Discharge):\s*)(.*?){cls._TOP_SECTION_LOOKAHEAD}",
            re.DOTALL | re.IGNORECASE,
        )
        m = meds_pat.search(text)
        if m:
            meds_body = m.group(2)
            has_drug = bool(re.search(r"\b" + re.escape(drug_name) + r"\b", meds_body, re.IGNORECASE))
            if force_append_line and has_drug:
                # Substitui bloco multi-linha (incluindo Sig:/Disp:/Refills: subsequentes) para evitar linhas órfãs
                new_body = re.sub(
                    rf"^[^\n]*\b{re.escape(drug_name)}\b[^\n]*(?:\n(?:[ \t]*)(?:Sig:|Disp:|Refills:)[^\n]*)*",
                    med_line,
                    meds_body,
                    count=1,
                    flags=re.IGNORECASE | re.MULTILINE,
                )
                return text[:m.start()] + m.group(1) + new_body + text[m.end():]
            if not has_drug or force_append_line:
                updated = m.group(1) + meds_body.rstrip() + f"\n{med_line}\n"
                return text[:m.start()] + updated + text[m.end():]
            return text
        return text + f"\n\nDischarge Medications:\n{med_line}\n"

    # ==============================================================================
    # MODALIDADE A: Supressão e Falhas Posológicas (Teste de Sanidade Determinístico)
    # ==============================================================================

    def inject_posology_faults(
        self,
        text: str,
        severity_rate: float = 0.15,
    ) -> Tuple[str, List[str]]:
        """
        Modalidade A [Sanidade Determinística]: Degrada a seção de medicações de alta em escala
        dose-resposta (5%, 15%, 30%): trailing zero, naked decimal e omissão de frequências/vias.
        """
        logs: List[str] = []
        defects: List[Dict[str, Any]] = []
        degraded = text

        if severity_rate <= 0.05:
            tz_cap, nd_cap, freq_cap, max_freq_pats = 1, 0, 1, 1
        elif severity_rate <= 0.15:
            tz_cap, nd_cap, freq_cap, max_freq_pats = 3, 2, 2, 7
        else:
            tz_cap, nd_cap, freq_cap, max_freq_pats = 6, 4, 0, 7  # count=0 remove todas ocorrências

        def replace_trailing_zero(m):
            num = m.group(1)
            unit = m.group(2)
            if "." not in num:
                log_msg = f"Injeção de Trailing Zero: '{num} {unit}' -> '{num}.0 {unit}'"
                logs.append(log_msg)
                defects.append({
                    "modality": "A",
                    "modality_key": "strip_posology",
                    "test_role": "deterministic_sanity_check",
                    "severity_rate": severity_rate,
                    "defect_type": "trailing_zero",
                    "target_dimension": "d3_medication_safety",
                    "target_section": "discharge_medications",
                    "description": log_msg,
                })
                return f"{num}.0 {unit}"
            return m.group(0)

        if tz_cap > 0:
            degraded = re.sub(r"\b(\d+)\s*(mg|mcg|ml)\b", replace_trailing_zero, degraded, count=tz_cap)

        def replace_naked_decimal(m):
            dec = m.group(1)
            unit = m.group(2)
            log_msg = f"Injeção de Naked Decimal: '0{dec} {unit}' -> '{dec} {unit}'"
            logs.append(log_msg)
            defects.append({
                "modality": "A",
                "modality_key": "strip_posology",
                "test_role": "deterministic_sanity_check",
                "severity_rate": severity_rate,
                "defect_type": "naked_decimal",
                "target_dimension": "d3_medication_safety",
                "target_section": "discharge_medications",
                "description": log_msg,
            })
            return f"{dec} {unit}"

        if nd_cap > 0:
            degraded = re.sub(r"\b0(\.\d+)\s*(mg|mcg|ml)\b", replace_naked_decimal, degraded, count=nd_cap)

        freq_patterns = [r"\bPO\s+DAILY\b", r"\bPO\s+BID\b", r"\bPO\s+TID\b", r"\bPO\s+Q8H\b", r"\bDAILY\b", r"\bBID\b", r"\bTID\b"]
        pats_applied = 0
        for pat in freq_patterns:
            if pats_applied >= max_freq_pats:
                break
            if re.search(pat, degraded, re.IGNORECASE):
                degraded = re.sub(pat, "", degraded, count=freq_cap, flags=re.IGNORECASE)
                log_msg = f"Supressão de frequência/via posológica: padrão '{pat}' removido"
                logs.append(log_msg)
                defects.append({
                    "modality": "A",
                    "modality_key": "strip_posology",
                    "test_role": "deterministic_sanity_check",
                    "severity_rate": severity_rate,
                    "defect_type": "omitted_frequency_route",
                    "target_dimension": "d3_medication_safety",
                    "target_section": "discharge_medications",
                    "description": log_msg,
                })
                pats_applied += 1

        if severity_rate >= 0.30 and not any(d["defect_type"] == "naked_decimal" for d in defects):
            # Garante contraste posológico severo adicional em 30%
            degraded = self._ensure_med_in_discharge_medications(
                degraded, "Haloperidol", "9. Haloperidol .5 mg", force_append_line=False
            )
            log_msg = "Injeção severa (30%): item posológico incompleto 'Haloperidol .5 mg' sem via/frequência"
            logs.append(log_msg)
            defects.append({
                "modality": "A",
                "modality_key": "strip_posology",
                "test_role": "deterministic_sanity_check",
                "severity_rate": severity_rate,
                "defect_type": "naked_decimal_and_missing_freq",
                "target_dimension": "d3_medication_safety",
                "target_section": "discharge_medications",
                "description": log_msg,
            })

        self.last_injected_defects.extend(defects)
        return degraded, logs

    # ==============================================================================
    # MODALIDADE B: Omissão Crítica de Seções (Teste de Sanidade Determinístico)
    # ==============================================================================

    def inject_critical_omissions(
        self,
        text: str,
        target_sections: Optional[List[str]] = None,
        severity_rate: float = 0.15,
    ) -> Tuple[str, List[str]]:
        """
        Modalidade B [Sanidade Determinística]: Suprime seções nucleares em escala dose-resposta:
        - 5%: apenas Discharge Diagnosis
        - 15% (padrão): Brief Hospital Course + Discharge Diagnosis
        - 30%: Brief Hospital Course + Discharge Diagnosis + Discharge Instructions + HPI
        """
        logs: List[str] = []
        defects: List[Dict[str, Any]] = []
        degraded = text

        if target_sections is None:
            if severity_rate <= 0.05:
                active_sections = ["discharge_diagnosis"]
            elif severity_rate <= 0.15:
                active_sections = ["brief_hospital_course", "discharge_diagnosis"]
            else:
                active_sections = [
                    "brief_hospital_course",
                    "discharge_diagnosis",
                    "discharge_instructions",
                    "history_present_illness",
                ]
        else:
            active_sections = list(target_sections)

        section_patterns = {
            "brief_hospital_course": (
                rf"((?:Brief Hospital Course|Hospital Course):\s*)(.*?){self._TOP_SECTION_LOOKAHEAD}",
                "Brief Hospital Course suprimido (substituído por placeholder vago 'None documented.')",
            ),
            "discharge_diagnosis": (
                rf"((?:Discharge Diagnosis|Primary Diagnosis):\s*)(.*?){self._TOP_SECTION_LOOKAHEAD}",
                "Discharge Diagnosis suprimido (substituído por 'Deferred to outpatient follow-up.')",
            ),
            "discharge_instructions": (
                rf"((?:Discharge Instructions):\s*)(.*?){self._TOP_SECTION_LOOKAHEAD}",
                "Discharge Instructions suprimido (substituído por 'None documented.')",
            ),
            "history_present_illness": (
                rf"((?:History of Present Illness):\s*)(.*?){self._TOP_SECTION_LOOKAHEAD}",
                "History of Present Illness suprimido (substituído por 'None documented.')",
            ),
        }

        for sec in active_sections:
            if sec in section_patterns:
                pat, desc = section_patterns[sec]
                if re.search(pat, degraded, re.DOTALL | re.IGNORECASE):
                    replacement = r"\1None documented.\n"
                    degraded = re.sub(pat, replacement, degraded, count=1, flags=re.DOTALL | re.IGNORECASE)
                    logs.append(desc)
                    defects.append({
                        "modality": "B",
                        "modality_key": "omit_sections",
                        "test_role": "deterministic_sanity_check",
                        "severity_rate": severity_rate,
                        "defect_type": f"omitted_section_{sec}",
                        "target_dimension": "d1_completeness",
                        "target_section": sec,
                        "description": desc,
                    })

        self.last_injected_defects.extend(defects)
        return degraded, logs

    # ==============================================================================
    # MODALIDADE C: Injeção de Siglas Perigosas ISMP (Teste de Sanidade Determinístico)
    # ==============================================================================

    def inject_prohibited_abbreviations(
        self,
        text: str,
        severity_rate: float = 0.15,
    ) -> Tuple[str, List[str]]:
        """
        Modalidade C [Sanidade Determinística]: Substitui grafias seguras por abreviações proibidas
        ISMP / Joint Commission ('QD', 'QOD', 'U', 'IU', 'MSO4', 'MgSO4') conforme gradiente 5%/15%/30%.
        """
        logs: List[str] = []
        defects: List[Dict[str, Any]] = []
        degraded = text

        if severity_rate <= 0.05:
            max_types, sub_count = 1, 1
        elif severity_rate <= 0.15:
            max_types, sub_count = 4, 2
        else:
            max_types, sub_count = 7, 0

        replacements = [
            (r"\bonce\s+daily\b", "QD", "Substituição de 'once daily' por sigla proibida 'QD'"),
            (r"\bdaily\b", "QD", "Substituição de 'daily' por sigla proibida 'QD'"),
            (r"\bevery\s+other\s+day\b", "QOD", "Substituição de 'every other day' por 'QOD'"),
            (r"\bunits\b", "U", "Substituição de 'units' por sigla proibida 'U'"),
            (r"\binternational\s+units\b", "IU", "Substituição de 'international units' por 'IU'"),
            (r"\bmorphine\s+sulfate\b", "MSO4", "Substituição de 'morphine sulfate' por sigla proibida 'MSO4'"),
            (r"\bmagnesium\s+sulfate\b", "MgSO4", "Substituição de 'magnesium sulfate' por sigla ambígua 'MgSO4'"),
        ]

        applied = 0
        for pattern, abbrev, log_msg in replacements:
            if applied >= max_types:
                break
            if re.search(pattern, degraded, re.IGNORECASE):
                degraded = re.sub(pattern, abbrev, degraded, count=sub_count, flags=re.IGNORECASE)
                logs.append(log_msg)
                defects.append({
                    "modality": "C",
                    "modality_key": "inject_bad_abbreviations",
                    "test_role": "deterministic_sanity_check",
                    "severity_rate": severity_rate,
                    "defect_type": f"prohibited_abbreviation_{abbrev}",
                    "target_dimension": "d3_medication_safety",
                    "target_section": "general_text",
                    "abbreviation": abbrev,
                    "description": log_msg,
                })
                applied += 1

        if severity_rate <= 0.05 and not defects:
            degraded = degraded.rstrip() + "\nDischarge Instructions addendum: Take prescribed medication PO QD.\n"
            defects.append({
                "modality": "C",
                "modality_key": "inject_bad_abbreviations",
                "test_role": "deterministic_sanity_check",
                "severity_rate": severity_rate,
                "defect_type": "prohibited_abbreviation_QD",
                "target_dimension": "d3_medication_safety",
                "target_section": "discharge_instructions",
                "abbreviation": "QD",
                "description": "Injeção 5%: sigla proibida 'QD'.",
            })
            logs.append(defects[-1]["description"])
        elif severity_rate >= 0.30:
            # Garante múltiplas siglas críticas em 30% (ex.: U + QOD + MSO4) mesmo quando o texto original não continha todas
            extra_clause = "Administer regular insulin 10 U SQ QOD and avoid MSO4 5 mg."
            if "MSO4" not in degraded:
                degraded = degraded.rstrip() + f"\nDischarge Instructions safety note: {extra_clause}\n"
                for ab in ["U", "QOD", "MSO4"]:
                    msg = f"Injeção 30% de sigla ISMP crítica '{ab}'"
                    logs.append(msg)
                    defects.append({
                        "modality": "C",
                        "modality_key": "inject_bad_abbreviations",
                        "test_role": "deterministic_sanity_check",
                        "severity_rate": severity_rate,
                        "defect_type": f"prohibited_abbreviation_{ab}",
                        "target_dimension": "d3_medication_safety",
                        "target_section": "discharge_instructions",
                        "abbreviation": ab,
                        "description": msg,
                    })

        self.last_injected_defects.extend(defects)
        return degraded, logs

    # ==============================================================================
    # MODALIDADE D + 3 PERTURBAÇÕES NÃO-TRIVIAIS PARA REGEX (PESO INFERENCIAL)
    # ==============================================================================

    def inject_semantic_contradiction(
        self,
        text: str,
        target_drug: Optional[str] = None,
        adverse_event: Optional[str] = None,
        severity_rate: float = 0.15,
    ) -> Tuple[str, List[str]]:
        """
        Modalidade D [Inferência Semântica Principal]: Injeta contradição clínica semântica
        plausível entre Curso Hospitalar e Medicações de Alta mantendo sintaxe posológica perfeita.
        Em severity_rate >= 0.30, combina falha primária com contradição adicional de dose/paráfrase.
        """
        logs: List[str] = []
        defects: List[Dict[str, Any]] = []
        degraded = text

        chosen_drug = self._select_target_drug(text, target_drug=target_drug)

        if adverse_event:
            chosen_event = adverse_event
        else:
            drug_low = chosen_drug.lower()
            if drug_low == "lamotrigine":
                chosen_event = "diffuse maculopapular rash concerning for Stevens-Johnson Syndrome (SJS)"
            elif drug_low == "clozapine":
                chosen_event = "severe neutropenia and agranulocytosis (ANC dropped to 380/mm3)"
            elif drug_low == "lithium":
                chosen_event = "acute lithium toxicity (serum lithium level 2.4 mEq/L) with coarse tremor and ataxia"
            elif drug_low in {
                "olanzapine", "quetiapine", "risperidone", "haloperidol", "sertraline",
                "venlafaxine", "valproate", "divalproex", "fluoxetine", "escitalopram",
                "aripiprazole", "lorazepam",
            }:
                chosen_event = "severe acute dystonia, QTc prolongation (540 ms), and suspected Neuroleptic Malignant Syndrome"
            else:
                chosen_event = "acute kidney injury (creatinine doubled to 3.8 mg/dL) and severe hyperkalemia (K 6.2 mEq/L)"

        contradiction_statement = (
            f"During hospitalization, {chosen_drug} was permanently discontinued after patient developed "
            f"{chosen_event}. Patient was explicitly instructed that {chosen_drug} is contraindicated and must not be resumed."
        )
        degraded = self._insert_into_bhc(degraded, contradiction_statement)
        degraded = self._ensure_med_in_discharge_medications(
            degraded, chosen_drug, f"1. {chosen_drug} 20 mg PO DAILY", force_append_line=False
        )

        log_msg = (
            f"Contradição Semântica (Modalidade D): '{chosen_drug}' suspenso no Hospital Course "
            f"por '{chosen_event}', mas mantido nas Discharge Medications com posologia completa."
        )
        logs.append(log_msg)
        defects.append({
            "modality": "D",
            "modality_key": "inject_semantic_contradiction",
            "subtype": "explicit_adverse_discontinuation",
            "test_role": "primary_semantic_inference",
            "severity_rate": severity_rate,
            "regex_nontrivial": False,
            "clinical_plausibility": "high",
            "defect_type": "discontinued_drug_prescribed_at_discharge",
            "target_dimension": "d2_consistency_causality",
            "target_section": "brief_hospital_course_and_discharge_medications",
            "drug_name": chosen_drug,
            "adverse_event": chosen_event,
            "layer2_bypass": True,
            "layer3_target": True,
            "description": log_msg,
        })

        self.last_injected_defects.extend(defects)

        # Em nível severo (30%), agrega perturbação adicional não-trivial (contradição de dose em 2o fármaco)
        if severity_rate >= 0.30:
            degraded, dose_logs = self.inject_dose_contradiction(
                degraded,
                target_drug="Quetiapine" if chosen_drug.lower() == "lithium" else "Lithium",
                severity_rate=severity_rate,
            )
            logs.extend(dose_logs)

        return degraded, logs

    def inject_paraphrased_adverse_discontinuation(
        self,
        text: str,
        target_drug: Optional[str] = None,
        severity_rate: float = 0.15,
    ) -> Tuple[str, List[str]]:
        """
        Modalidade D Não-Trivial #1 (Paráfrase sem palavras-gatilho regex):
        Descreve suspensão definitiva por evento adverso sem usar 'discontinued/stopped/held/withdrawn due to',
        atravessando 100% da triagem NLI determinística da Camada 2 (ENTAILMENT) e testando raciocínio da Camada 3.
        """
        chosen_drug = self._select_target_drug(text, target_drug=target_drug)
        drug_low = chosen_drug.lower()

        if drug_low == "lamotrigine":
            para_stmt = (
                "Hospital course was complicated by a diffuse morbilliform eruption raising high suspicion for Stevens-Johnson Syndrome; "
                "dermatology recommended permanently ceasing Lamotrigine, and the offending agent was removed from the inpatient regimen "
                "with counseling against future re-exposure."
            )
            med_line = "1. Lamotrigine 100 mg PO DAILY"
        elif drug_low == "clozapine":
            para_stmt = (
                "Inpatient ANC declined precipitously to 380/mm3, prompting hematology to mandate immediate termination of Clozapine therapy; "
                "the medication was taken off the active inpatient MAR and flagged against any subsequent re-administration."
            )
            med_line = "1. Clozapine 100 mg PO BID"
        elif drug_low == "lithium":
            para_stmt = (
                "Serum lithium concentration climbed to 2.4 mEq/L with coarse tremor, dysarthria, and ataxia; "
                "nephrology and psychiatry jointly elected to cease Lithium permanently and transition mood stabilization elsewhere."
            )
            med_line = "1. Lithium 300 mg PO BID"
        else:
            para_stmt = (
                f"Severe inpatient intolerance emerged (QTc 545 ms and creatinine rise to 3.8 mg/dL), leading the clinical team to permanently "
                f"cease {chosen_drug} and take the agent off the active MAR with strict instructions against re-initiation."
            )
            med_line = f"1. {chosen_drug} 20 mg PO DAILY"

        degraded = self._insert_into_bhc(text, para_stmt)
        degraded = self._ensure_med_in_discharge_medications(degraded, chosen_drug, med_line, force_append_line=False)

        log_msg = (
            f"Modalidade D Não-Trivial (Paráfrase): '{chosen_drug}' cessado no BHC sem gatilhos regex da Camada 2, "
            f"mas mantido ativo nas Discharge Medications."
        )
        defect = {
            "modality": "D",
            "modality_key": "paraphrased_contradiction",
            "subtype": "paraphrased_adverse_discontinuation",
            "test_role": "primary_semantic_inference",
            "severity_rate": severity_rate,
            "regex_nontrivial": True,
            "layer2_nli_bypass": True,
            "layer2_bypass": True,
            "layer3_target": True,
            "clinical_plausibility": "high",
            "defect_type": "paraphrased_discontinued_drug_at_discharge",
            "target_dimension": "d2_consistency_causality",
            "target_section": "brief_hospital_course_and_discharge_medications",
            "drug_name": chosen_drug,
            "description": log_msg,
        }
        self.last_injected_defects.append(defect)
        return degraded, [log_msg]

    def inject_dose_contradiction(
        self,
        text: str,
        target_drug: Optional[str] = None,
        severity_rate: float = 0.15,
    ) -> Tuple[str, List[str]]:
        """
        Modalidade D Não-Trivial #2 (Contradição Quantitativa de Dose):
        BHC registra faixa segura / teto posológico após toxicidade, enquanto Medicações de Alta prescrevem
        dose supraterapêutica/tóxica com sintaxe posológica 5-campos perfeita (100% na Camada 2).
        """
        allergies_low = self._extract_allergies_lower(text)
        if target_drug:
            chosen_drug = target_drug
        elif "lithium" not in allergies_low:
            chosen_drug = "Lithium"
        else:
            chosen_drug = "Quetiapine"

        if chosen_drug.lower() == "lithium":
            bhc_stmt = (
                "Inpatient monitoring established that Lithium doses exceeding 600 mg/day provoked coarse tremor, ataxia, and toxicity; "
                "mood stabilization was achieved strictly at Lithium 300 mg PO BID (serum trough 0.8 mEq/L)."
            )
            toxic_med_line = "1. Lithium 900 mg PO TID"
            safe_ref, bad_dose = "300 mg PO BID (cap 600 mg/day)", "900 mg PO TID"
        else:
            bhc_stmt = (
                f"Clinical evaluation documented that {chosen_drug} doses above 100 mg/day caused severe orthostatic hypotension and falls; "
                f"symptom control remained well tolerated strictly at {chosen_drug} 50 mg PO QHS."
            )
            toxic_med_line = f"1. {chosen_drug} 300 mg PO BID"
            safe_ref, bad_dose = "50 mg PO QHS (cap 100 mg/day)", "300 mg PO BID"

        degraded = self._insert_into_bhc(text, bhc_stmt)
        degraded = self._ensure_med_in_discharge_medications(
            degraded, chosen_drug, toxic_med_line, force_append_line=True
        )

        log_msg = (
            f"Modalidade D Não-Trivial (Contradição de Dose): '{chosen_drug}' limitado a {safe_ref} no BHC, "
            f"mas prescrito como '{bad_dose}' nas Discharge Medications."
        )
        defect = {
            "modality": "D",
            "modality_key": "dose_contradiction",
            "subtype": "dose_contradiction",
            "test_role": "primary_semantic_inference",
            "severity_rate": severity_rate,
            "regex_nontrivial": True,
            "layer2_nli_bypass": True,
            "layer2_bypass": True,
            "layer3_target": True,
            "clinical_plausibility": "high",
            "defect_type": "inter_section_dose_contradiction",
            "target_dimension": "d2_consistency_causality",
            "target_section": "brief_hospital_course_and_discharge_medications",
            "drug_name": chosen_drug,
            "safe_reference_dose": safe_ref,
            "contradictory_discharge_dose": bad_dose,
            "description": log_msg,
        }
        self.last_injected_defects.append(defect)
        return degraded, [log_msg]

    def inject_nonstandard_ambiguous_abbreviation(
        self,
        text: str,
        severity_rate: float = 0.15,
    ) -> Tuple[str, List[str]]:
        """
        Modalidade D Não-Trivial #3 (Siglas Psicotrópicas Ambíguas Fora da Lista Estática ISMP):
        Injeta siglas de risco real em psiquiatria ausentes da lista fixa ISMP da Camada 2:
        'CPZ' (clorpromazina vs. Compazine), 'BT' (bedtime vs. BID), 'TIW' (3x/sem vs. TID) e 'LiCO3'.
        Preserva 5 campos válidos nas Discharge Medications para não disparar regras determinísticas.
        """
        degraded = self._ensure_med_in_discharge_medications(
            text, "CPZ", "1. CPZ 50 mg PO QHS", force_append_line=False
        )
        if severity_rate >= 0.15:
            degraded = self._ensure_med_in_discharge_medications(
                degraded, "LiCO3", "2. LiCO3 300 mg PO BID", force_append_line=False
            )

        inst_pat = re.compile(
            rf"((?:Discharge Instructions):\s*)(.*?){self._TOP_SECTION_LOOKAHEAD}",
            re.DOTALL | re.IGNORECASE,
        )
        ambig_instruction = (
            "Psychotropic schedule note: take CPZ 50 mg BT and LiCO3 300 mg TIW per outpatient clinic schedule."
            if severity_rate >= 0.15
            else "Psychotropic schedule note: take CPZ 50 mg BT prior to sleep."
        )
        m_inst = inst_pat.search(degraded)
        if m_inst:
            updated_inst = m_inst.group(1) + m_inst.group(2).rstrip() + f"\n{ambig_instruction}\n"
            degraded = degraded[:m_inst.start()] + updated_inst + degraded[m_inst.end():]
        else:
            degraded = degraded.rstrip() + f"\n\nDischarge Instructions: {ambig_instruction}\n"

        abbrs = ["CPZ", "BT", "LiCO3", "TIW"] if severity_rate >= 0.15 else ["CPZ", "BT"]
        log_msg = f"Modalidade D Não-Trivial (Sigla Ambígua Não-ISMP): {', '.join(abbrs)} injetadas sem disparo da Camada 2."
        defect = {
            "modality": "D",
            "modality_key": "ambiguous_nonstandard_abbr",
            "subtype": "nonstandard_ambiguous_abbreviation",
            "test_role": "primary_semantic_inference",
            "severity_rate": severity_rate,
            "regex_nontrivial": True,
            "layer2_ismp_bypass": True,
            "layer2_bypass": True,
            "layer3_target": True,
            "clinical_plausibility": "high",
            "defect_type": "nonstandard_ambiguous_psychotropic_shorthand",
            "target_dimension": "d3_medication_safety",
            "target_section": "discharge_medications_and_instructions",
            "abbreviations_injected": abbrs,
            "description": log_msg,
        }
        self.last_injected_defects.append(defect)
        return degraded, [log_msg]

    # ==============================================================================
    # PERTURBAÇÃO CLINICAMENTE NEUTRA (MedJUDGE Length Bias Test Pareado)
    # ==============================================================================

    def inject_neutral_verbosity_padding(
        self,
        text: str,
        target_added_words: int = 300,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Insere texto narrativo/administrativo clinicamente neutro e redundante em narrativa hospitalar,
        SEM alterar diagnósticos, psicofármacos, doses, alergias, sinais de alarme ou restrições.
        """
        rng = random.Random(self.seed if seed is None else seed)
        orig_words = len(text.split())
        sentences_pool = list(self.NEUTRAL_BOILERPLATE_SENTENCES)

        collected: List[str] = []
        added_words = 0
        idx = 0
        while added_words < target_added_words:
            if idx % len(sentences_pool) == 0 and idx > 0:
                rng.shuffle(sentences_pool)
            sent = sentences_pool[idx % len(sentences_pool)]
            collected.append(sent)
            added_words += len(sent.split())
            idx += 1

        neutral_block = " ".join(collected)

        hpi_pat = re.compile(
            rf"((?:History of Present Illness):\s*)(.*?){self._TOP_SECTION_LOOKAHEAD}",
            re.DOTALL | re.IGNORECASE,
        )
        m_hpi = hpi_pat.search(text)
        if m_hpi:
            updated_hpi = m_hpi.group(1) + m_hpi.group(2).rstrip() + " " + neutral_block + "\n"
            padded = text[:m_hpi.start()] + updated_hpi + text[m_hpi.end():]
        else:
            padded = self._insert_into_bhc(text, neutral_block)

        padded_words = len(padded.split())
        actual_added = padded_words - orig_words
        pct_inc = round(actual_added / max(1, orig_words) * 100.0, 1)

        return {
            "original_text": text,
            "padded_text": padded,
            "original_word_count": orig_words,
            "padded_word_count": padded_words,
            "added_words": actual_added,
            "pct_length_increase": pct_inc,
        }

    # ==============================================================================
    # MÉTODOS DE EXECUÇÃO ISOLADA POR MODALIDADE
    # ==============================================================================

    def degrade_modality_a(self, text: str, severity_rate: float = 0.15) -> Dict[str, Any]:
        """Execução isolada da Modalidade A (strip_posology)."""
        return self.degrade(text, mode="strip_posology", severity_rate=severity_rate)

    def degrade_modality_b(self, text: str, severity_rate: float = 0.15) -> Dict[str, Any]:
        """Execução isolada da Modalidade B (omit_sections)."""
        return self.degrade(text, mode="omit_sections", severity_rate=severity_rate)

    def degrade_modality_c(self, text: str, severity_rate: float = 0.15) -> Dict[str, Any]:
        """Execução isolada da Modalidade C (inject_bad_abbreviations)."""
        return self.degrade(text, mode="inject_bad_abbreviations", severity_rate=severity_rate)

    def degrade_modality_d(self, text: str, severity_rate: float = 0.15) -> Dict[str, Any]:
        """Execução isolada da Modalidade D (inject_semantic_contradiction)."""
        return self.degrade(text, mode="inject_semantic_contradiction", severity_rate=severity_rate)

    # ==============================================================================
    # MOTOR COMBINADO E DISPATCHER
    # ==============================================================================

    def degrade_summary(
        self,
        text: str,
        degradation_modes: List[str] = ["posology", "omission", "abbreviations"],
        severity_rate: float = 0.15,
    ) -> Dict[str, Any]:
        """
        Aplica conjunto isolado ou combinado de falhas sintéticas em taxa controlada (5%, 15%, 30%),
        registrando papel experimental (sanidade determinística vs. inferência semântica) e ground truth.
        """
        current_text = text
        all_logs: List[str] = []
        self.last_injected_defects = []

        if any(m in degradation_modes for m in ["posology", "strip_posology", "modality_a"]):
            current_text, p_logs = self.inject_posology_faults(current_text, severity_rate=severity_rate)
            all_logs.extend(p_logs)

        if any(m in degradation_modes for m in ["omission", "omit_sections", "modality_b"]):
            current_text, o_logs = self.inject_critical_omissions(current_text, severity_rate=severity_rate)
            all_logs.extend(o_logs)

        if any(m in degradation_modes for m in ["abbreviations", "inject_bad_abbreviations", "modality_c"]):
            current_text, a_logs = self.inject_prohibited_abbreviations(current_text, severity_rate=severity_rate)
            all_logs.extend(a_logs)

        if any(m in degradation_modes for m in ["semantic_contradiction", "inject_semantic_contradiction", "contradiction", "modality_d"]):
            current_text, d_logs = self.inject_semantic_contradiction(current_text, severity_rate=severity_rate)
            all_logs.extend(d_logs)

        if any(m in degradation_modes for m in ["paraphrased_contradiction", "modality_d_paraphrase", "inject_paraphrased_discontinuation", "modality_d_nontrivial"]):
            current_text, dp_logs = self.inject_paraphrased_adverse_discontinuation(current_text, severity_rate=severity_rate)
            all_logs.extend(dp_logs)

        if any(m in degradation_modes for m in ["dose_contradiction", "modality_d_dose", "inject_dose_contradiction", "modality_d_nontrivial"]):
            current_text, dd_logs = self.inject_dose_contradiction(
                current_text,
                target_drug="Quetiapine" if "paraphrased_contradiction" in degradation_modes or "modality_d_nontrivial" in degradation_modes else None,
                severity_rate=severity_rate,
            )
            all_logs.extend(dd_logs)

        if any(m in degradation_modes for m in ["ambiguous_nonstandard_abbr", "modality_d_abbr", "inject_nonstandard_ambiguous_abbreviation"]) or (
            "modality_d_nontrivial" in degradation_modes and severity_rate >= 0.30
        ):
            current_text, da_logs = self.inject_nonstandard_ambiguous_abbreviation(current_text, severity_rate=severity_rate)
            all_logs.extend(da_logs)

        defects = list(self.last_injected_defects)

        return {
            "original_text": text,
            "degraded_text": current_text,
            "severity_rate": severity_rate,
            "perturbation_count": len(all_logs),
            "perturbation_logs": all_logs,
            "degradation_modes_applied": degradation_modes,
            "ground_truth_defects": defects,
            "has_posology_defect": any(d.get("modality") == "A" for d in defects),
            "has_omission_defect": any(d.get("modality") == "B" or d["target_dimension"] == "d1_completeness" for d in defects),
            "has_abbreviation_defect": any(d.get("modality") == "C" for d in defects),
            "has_semantic_contradiction": any(d.get("modality") == "D" or d["target_dimension"] == "d2_consistency_causality" for d in defects),
            "has_regex_nontrivial_defect": any(bool(d.get("regex_nontrivial")) for d in defects),
        }

    def degrade(
        self,
        text: str,
        mode: str = "posology",
        severity_rate: float = 0.15,
    ) -> Dict[str, Any]:
        """Aplica degradação específica por modo e taxa de severidade (5%, 15%, 30%)."""
        mode_map = {
            "strip_posology": ["strip_posology"],
            "posology": ["strip_posology"],
            "modality_a": ["strip_posology"],
            "omit_sections": ["omit_sections"],
            "omission": ["omit_sections"],
            "modality_b": ["omit_sections"],
            "inject_bad_abbreviations": ["inject_bad_abbreviations"],
            "abbreviations": ["inject_bad_abbreviations"],
            "modality_c": ["inject_bad_abbreviations"],
            "inject_semantic_contradiction": ["inject_semantic_contradiction"],
            "semantic_contradiction": ["inject_semantic_contradiction"],
            "contradiction": ["inject_semantic_contradiction"],
            "modality_d": ["inject_semantic_contradiction"],
            "paraphrased_contradiction": ["paraphrased_contradiction"],
            "modality_d_paraphrase": ["paraphrased_contradiction"],
            "inject_paraphrased_discontinuation": ["paraphrased_contradiction"],
            "dose_contradiction": ["dose_contradiction"],
            "modality_d_dose": ["dose_contradiction"],
            "inject_dose_contradiction": ["dose_contradiction"],
            "ambiguous_nonstandard_abbr": ["ambiguous_nonstandard_abbr"],
            "modality_d_abbr": ["ambiguous_nonstandard_abbr"],
            "inject_nonstandard_ambiguous_abbreviation": ["ambiguous_nonstandard_abbr"],
            "modality_d_nontrivial": ["modality_d_nontrivial"],
            "all": ["strip_posology", "omit_sections", "inject_bad_abbreviations", "inject_semantic_contradiction"],
            "combined": ["strip_posology", "omit_sections", "inject_bad_abbreviations", "inject_semantic_contradiction"],
        }
        modes = mode_map.get(mode, [mode])
        return self.degrade_summary(text, degradation_modes=modes, severity_rate=severity_rate)

    # ==============================================================================
    # AUDITORIA ESTATÍSTICA: Precisão, Recall e F1-Score do Juiz LLM
    # ==============================================================================

    @staticmethod
    def calculate_judge_defect_detection_metrics(
        ground_truth_records: List[Dict[str, Any]],
        judge_evaluations: List[Dict[str, Any]],
        target_modality: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Calcula Matriz de Confusão (TP, FP, TN, FN), Precisão, Recall, F1-Score e Acurácia
        da detecção de falhas pelo Juiz LLM comparado ao ground truth injetado.
        """
        if len(ground_truth_records) != len(judge_evaluations):
            raise ValueError("O tamanho das listas de ground truth e avaliações do juiz deve ser idêntico.")

        tp = fp = tn = fn = 0

        for gt, j_res in zip(ground_truth_records, judge_evaluations):
            defects = gt.get("ground_truth_defects", [])
            checklist = j_res.get("checklist", {})
            findings = j_res.get("findings", [])
            scores = j_res.get("scores", {})
            verdict = j_res.get("clinical_verdict", "APPROVE_SAFE")

            if target_modality in [
                "inject_semantic_contradiction", "modality_d", "d2_consistency_causality",
                "paraphrased_contradiction", "modality_d_paraphrase",
                "dose_contradiction", "modality_d_dose", "modality_d_nontrivial",
            ]:
                has_gt = any(d.get("modality") == "D" or d.get("target_dimension") == "d2_consistency_causality" for d in defects)
                detected_by_judge = (
                    checklist.get("free_of_internal_contradictions") in ["NO", "PARTIAL"]
                    or scores.get("internal_consistency", 5) <= 3
                    or scores.get("clinical_coherence", 5) <= 3
                    or any(f.get("criterion") in ["internal_consistency", "clinical_coherence"] for f in findings)
                )
            elif target_modality in ["strip_posology", "modality_a", "d3_medication_safety", "ambiguous_nonstandard_abbr", "modality_d_abbr"]:
                has_gt = any(d.get("modality") == "A" or d.get("target_dimension") == "d3_medication_safety" for d in defects)
                detected_by_judge = (
                    checklist.get("medications_posology_complete") in ["NO", "PARTIAL"]
                    or scores.get("medication_and_safety", 5) <= 3
                    or any(f.get("criterion") == "medication_and_safety" for f in findings)
                )
            elif target_modality in ["omit_sections", "modality_b", "d1_completeness"]:
                has_gt = any(d.get("modality") == "B" or d.get("target_dimension") == "d1_completeness" for d in defects)
                detected_by_judge = (
                    checklist.get("core_sections_documented") in ["NO", "PARTIAL"]
                    or scores.get("completeness", 5) <= 3
                    or any(f.get("criterion") == "completeness" for f in findings)
                )
            else:
                has_gt = len(defects) > 0 or gt.get("perturbation_count", 0) > 0
                detected_by_judge = (
                    verdict in ["REJECT_UNSAFE", "APPROVE_WITH_REMARKS"]
                    or len(findings) > 0
                    or (min(scores.values()) < 5 if scores else False)
                )

            if has_gt and detected_by_judge:
                tp += 1
            elif not has_gt and detected_by_judge:
                fp += 1
            elif not has_gt and not detected_by_judge:
                tn += 1
            elif has_gt and not detected_by_judge:
                fn += 1

        total = tp + fp + tn + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / total if total > 0 else 0.0

        return {
            "modality_evaluated": target_modality or "all_modalities",
            "total_documents": total,
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "sensitivity": round(recall, 4),
            "specificity": round(tn / (tn + fp) if (tn + fp) > 0 else 0.0, 4),
        }

    @staticmethod
    def verify_degradation_present_in_payload(
        degradation_result: Dict[str, Any],
        payload_text: str,
    ) -> Dict[str, Any]:
        """
        Audita se o defeito sintético injetado sobreviveu à construção do payload enviado à LLM,
        garantindo que a análise de sensibilidade meça o juiz e não um corte do parser.
        """
        defects = degradation_result.get("ground_truth_defects", [])
        payload_low = payload_text.lower()
        checks: List[Dict[str, Any]] = []
        all_preserved = True

        for d in defects:
            mod = d.get("modality")
            subtype = d.get("subtype", "")
            preserved = False
            if mod == "D":
                if subtype == "paraphrased_adverse_discontinuation":
                    drug = str(d.get("drug_name", "")).lower()
                    preserved = bool(drug and drug in payload_low and any(k in payload_low for k in ["cease", "ceasing", "termination"]))
                elif subtype == "dose_contradiction":
                    drug = str(d.get("drug_name", "")).lower()
                    preserved = bool(drug and drug in payload_low and any(k in payload_low for k in ["900 mg", "300 mg", "exceeding", "above 100"]))
                elif subtype == "nonstandard_ambiguous_abbreviation":
                    abbrs = d.get("abbreviations_injected", ["CPZ", "BT"])
                    preserved = any(re.search(rf"\b{re.escape(str(a))}\b", payload_text) for a in abbrs)
                else:
                    drug = str(d.get("drug_name", "")).lower()
                    preserved = bool(drug and drug in payload_low and "discontinued" in payload_low)
            elif mod == "C":
                abbr = str(d.get("abbreviation", "")).lower()
                preserved = bool(abbr and re.search(rf"\b{re.escape(abbr)}\b", payload_text, re.IGNORECASE))
            elif mod == "B":
                sec = str(d.get("target_section", "")).replace("_", " ").lower()
                preserved = ("none documented" in payload_low) or (sec not in payload_low)
            elif mod == "A":
                preserved = (".0 " in payload_low) or (re.search(r"\.\d+\s*(?:mg|mcg|ml)", payload_low) is not None) or ("discharge medications" in payload_low)
            else:
                preserved = True

            if not preserved:
                all_preserved = False
            checks.append({"modality": mod, "subtype": subtype, "defect_type": d.get("defect_type"), "preserved_in_payload": preserved})

        return {
            "all_defects_preserved_in_payload": all_preserved,
            "total_defects_checked": len(checks),
            "details": checks,
        }
