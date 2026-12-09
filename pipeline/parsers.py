"""
pipeline/parsers.py
Camada 1: Parser Estrutural Tolerante Baseado em Âncoras MIMIC-IV-Note (Foco 100% Psiquiatria).
Melhorias arquiteturais:
1. Segmentação por âncoras de cabeçalhos de topo canônicos do MIMIC-IV (impede que subtítulos
   internos como '# Legal:', '1. Psychiatric:', 'Safety:' trunquem o Brief Hospital Course).
2. Suporte a anomalias reais de desidentificação ('___rief Hospital Course:').
3. Classificação de status: DOCUMENTED, ANONYMIZED_PLACEHOLDER, NOT_APPLICABLE e ABSENT.
4. Consolidação de prescrições multi-linha (ex: '1. Quetiapine... \\n Sig: ... \\n Disp: ...').
5. Extração de sinais de alarme e limitações funcionais 100% alinhados à Psiquiatria.
6. Compressão semântica seletiva de alta densidade clínica + geração de payload único (8k)
   e payload em dois grupamentos de tokens (Dual-Pass Split para janelas de 2.048 tokens).
"""

import re
from enum import Enum
from typing import Dict, Any, List, Optional, Tuple


class SectionStatus(str, Enum):
    DOCUMENTED = "DOCUMENTED"
    ANONYMIZED_PLACEHOLDER = "ANONYMIZED_PLACEHOLDER"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ABSENT = "ABSENT"


class DischargeSummaryParser:
    """Segmentador e analisador estrutural tolerante baseado em âncoras para sumários de alta."""

    # Dicionário de seções clínicas canônicas (mantido como contrato público da classe)
    TARGET_SECTION_PATTERNS = {
        "service": r"(?:Service|Attending Service|Discharge Service|Admitting Service|Primary Service):",
        "allergies": r"(?:Allergies|Allergy|Allergies / Adverse Drug Reactions|Known Allergies|Allergic Reactions):",
        "chief_complaint": r"(?:Chief Complaint|Reason for Admission|Presenting Complaint|Admission Complaint|Primary Complaint):",
        "major_surgical_procedure": r"(?:Major Surgical or Invasive Procedure|Procedures?|Operative Procedures?|Surgeries?|Invasive Procedures?|Principal Procedure):",
        "history_present_illness": r"(?:History of Present Illness|HPI|Present Illness|History of the Present Illness):",
        "past_medical_history": r"(?:Past Medical History|PMH|Medical History|Past History|Previous Medical History):",
        "past_psychiatric_history": r"(?:Past Psychiatric History|Psychiatric History|PPH):",
        "social_history": r"(?:Social History|Personal and Social History|Habits / Social History):",
        "family_history": r"(?:Family History|Family Psychiatric History|Family Medical History):",
        "physical_exam": r"(?:Physical Exam(?:ination)?|Admission Physical Exam|Exam on Admission):",
        "mental_status_exam": r"(?:Mental Status Exam(?:ination)?|Admission Mental Status Exam|Discharge Mental Status|Mental Status):",
        "pertinent_results": r"(?:Pertinent Results|Laboratory Data|Labs on Admission|Diagnostic Results):",
        "brief_hospital_course": r"(?:(?:___[A-Za-z]*rief|Brief)\s+Hospital\s+Course|Hospital Course|Course in Hospital|Summary of Hospital Stay|Hospital Course by Problem|Inpatient Course|HOSPITAL COURSE[^:\n]{0,30}):",
        "medications_admission": r"(?:Medications on Admission|Admission Medications?|Home Medications?|Prior Medications?|Pre-admission Medications?|Preadmission Medication List):",
        "discharge_medications": r"(?:Discharge Medications?|Medications on Discharge|Post-discharge Medications?|Outpatient Medications?|Rx on Discharge|Discharge Prescriptions?):",
        "discharge_disposition": r"(?:Discharge Disposition|Discharged [tT]o|Disposition):",
        "discharge_diagnosis": r"(?:Discharge Diagnosis|Primary Diagnosis|Discharge Diagnoses|Final Diagnosis|Admitting / Discharge Diagnosis|Impression / Discharge Diagnosis):",
        "discharge_condition": r"(?:Discharge Condition|Condition on Discharge|Disposition and Condition|Status on Discharge|Clinical Status at Discharge):",
        "discharge_instructions": r"(?:Discharge Instructions|Patient Instructions|Instructions to Patient|Post-Discharge Instructions|Home Care Instructions):",
        "followup_instructions": r"(?:Followup Instructions|Follow-up Instructions|Follow[\-\s]?up|Follow-up Plan|Subsequent Care):"
    }

    # Cabeçalhos administrativos de fronteira no template MIMIC-IV (delimitam o fim da seção anterior)
    ADMIN_BOUNDARY_PATTERNS = [
        r"Name:",
        r"Unit No:",
        r"Admission Date:",
        r"Discharge Date:",
        r"Date of Birth:",
        r"Sex:",
        r"Attending:",
        r"Facility:",
        r"Extended Care:",
        r"Completed by:",
        r"Dictated By:",
        r"D:\s*___",
        r"T:\s*___"
    ]

    # Seções obrigatórias em que placeholders vagos ('None documented', 'Deferred') representam omissão (ABSENT)
    MANDATORY_CORE_SECTIONS = {
        "chief_complaint",
        "history_present_illness",
        "past_medical_history",
        "brief_hospital_course",
        "discharge_diagnosis",
        "discharge_medications",
        "discharge_condition",
        "discharge_instructions",
    }

    # Seções condicionais/opcionais em Psiquiatria em que negativa explícita ('None') é NOT_APPLICABLE
    CONDITIONAL_NEGATIVE_AS_NA_SECTIONS = {
        "major_surgical_procedure",
        "family_history",
        "social_history",
        "medications_admission",
    }

    # Padrão para detecção de marcadores de desidentificação MIMIC
    ANONYMIZATION_PATTERN = re.compile(r"(?:_{2,}|\[\*\*.*?\*\*\])")

    # Palavras-chave de alto valor clínico no miolo da evolução (usadas na compressão seletiva)
    HIGH_VALUE_CLINICAL_TERMS = re.compile(
        r"\b(?:"
        r"discontinu\w*|stopp\w*|held|hold|withdrawn|avoid\w*|contraindicat\w*|"
        r"initiat\w*|start\w*|titrat\w*|increas\w*|decreas\w*|switch\w*|taper\w*|cross[\-\s]?taper\w*|resum\w*|"
        r"allerg\w*|adverse|side\s+effect|toxicit\w*|rash|stevens[\-\s]?johnson|sjs|"
        r"neutropenia|agranulocytosis|anc|lithium|clozapine|lamotrigine|valproate|divalproex|"
        r"carbamazepine|haloperidol|risperidone|olanzapine|quetiapine|aripiprazole|sertraline|"
        r"fluoxetine|escitalopram|venlafaxine|bupropion|lorazepam|trazodone|mirtazapine|"
        r"suicid\w*|homicid\w*|self[\-\s]?harm|ideation|intent|plan|safety|section\s+12|legal|voluntary|involuntary|"
        r"psychos\w*|manic|mania|depress\w*|hallucinat\w*|delusion\w*|paranoi\w*|agitat\w*|restraint|seclusion|"
        r"mental\s+status|mse|insight|judgment|diagnos\w*|follow[\-\s]?up|discharge"
        r")\b",
        re.IGNORECASE,
    )

    def __init__(self):
        # Padrões de âncoras de cabeçalho ancorados no início da linha (ou após artefato ___ de anonimização)
        self._anchor_specs: List[Tuple[str, re.Pattern]] = []
        for sec_key, hdr_pat in self.TARGET_SECTION_PATTERNS.items():
            # Permite início de linha (com possível espaço/marcador) ou colagem por token ___ (ex: ___rief Hospital Course:)
            if sec_key == "brief_hospital_course":
                full_pat = (
                    r"(?:^[ \t]*(?:Brief\s+Hospital\s+Course|Hospital\s+Course|Course\s+in\s+Hospital|"
                    r"Summary\s+of\s+Hospital\s+Stay|Hospital\s+Course\s+by\s+Problem|Inpatient\s+Course|"
                    r"HOSPITAL\s+COURSE[^:\n]{0,35})\s*:|"
                    r"___[A-Za-z]*rief\s+Hospital\s+Course\s*:?)"
                )
                flags = re.IGNORECASE | re.MULTILINE
            else:
                # Cabeçalhos canônicos ancorados em início de linha
                full_pat = rf"^[ \t]*{hdr_pat}"
                flags = re.IGNORECASE | re.MULTILINE

            self._anchor_specs.append((sec_key, re.compile(full_pat, flags)))

        for b_idx, b_pat in enumerate(self.ADMIN_BOUNDARY_PATTERNS):
            self._anchor_specs.append((f"_admin_boundary_{b_idx}", re.compile(rf"^[ \t]*{b_pat}", re.IGNORECASE | re.MULTILINE)))

        # Padrão legado compilado para compatibilidade caso alguém acesse self.compiled_patterns
        self.compiled_patterns = {
            sec: re.compile(pat, re.DOTALL | re.IGNORECASE)
            for sec, pat in self.TARGET_SECTION_PATTERNS.items()
        }

    def _segment_by_top_level_anchors(self, clean_text: str) -> Tuple[Dict[str, str], Dict[str, Tuple[int, int]]]:
        """
        Localiza todos os cabeçalhos canônicos de topo do template MIMIC-IV no texto e
        fatia cada seção até o próximo cabeçalho de topo real.
        Garante que subtítulos internos dentro de Brief Hospital Course ou HPI
        (ex: '# Legal:', '1. Psychiatric:', 'Safety:') não trunquem a seção.
        """
        anchors: List[Tuple[int, int, str, str]] = []
        for key, pattern in self._anchor_specs:
            for m in pattern.finditer(clean_text):
                start, end = m.start(), m.end()
                matched_str = m.group(0).strip()
                # Filtro anti-falso-positivo: "Clinical History:" ou "Discharge:" em frases contínuas muito longas
                # e evitar que 'Mental Status:' dentro de Physical Exam ou Discharge Condition roube o corpo inteiro antes do próximo topo,
                # mas já queremos capturar tudo ordenadamente: se Mental Status aparecer dentro de Physical Exam,
                # vamos tratá-lo em pós-processamento para não quebrar a hierarquia de Physical Exam vs BHC.
                anchors.append((start, end, key, matched_str))

        if not anchors:
            return {}, {}

        # Ordenar por posição de início e remover sobreposições mantendo a correspondência mais longa/específica
        anchors.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        filtered_anchors: List[Tuple[int, int, str, str]] = []
        last_end = -1
        for a in anchors:
            if a[0] >= last_end:
                filtered_anchors.append(a)
                last_end = a[1]

        # Separar âncoras de sub-seção que comumente aparecem aninhadas dentro de Physical Exam / Discharge Condition / HPI / PMH / BHC
        # para que NUNCA encerrem prematuramente essas seções principais!
        nested_candidate_keys = {"mental_status_exam", "past_psychiatric_history"}

        # Passo 1: Construir segmentação usando apenas cabeçalhos principais de topo
        top_anchors: List[Tuple[int, int, str, str]] = [
            a for a in filtered_anchors if a[2] not in nested_candidate_keys
        ]

        sections: Dict[str, str] = {}
        offsets: Dict[str, Tuple[int, int]] = {}

        for idx, (start, end, key, _) in enumerate(top_anchors):
            if key.startswith("_admin_boundary"):
                continue
            next_start = top_anchors[idx + 1][0] if idx + 1 < len(top_anchors) else len(clean_text)
            body = clean_text[end:next_start].strip()
            if key in sections and sections[key]:
                if body:
                    sections[key] = f"{sections[key]}\n{body}".strip()
                    offsets[key] = (offsets[key][0], next_start)
            else:
                sections[key] = body
                offsets[key] = (end, next_start)

        # Passo 2: Extração complementar de subseções psiquiátricas (Mental Status Exam e Past Psychiatric History)
        # extraindo o sub-bloco sem mutilar as seções-mãe (Discharge Condition, Physical Exam, BHC, PMH)
        mse_sources = [
            sections.get("physical_exam", ""),
            sections.get("discharge_condition", ""),
            sections.get("brief_hospital_course", ""),
            sections.get("history_present_illness", ""),
            clean_text,
        ]
        mse_pat = re.compile(
            r"(?im)^[ \t]*(?:Mental\s+Status(?:\s+Exam(?:ination)?)?|Discharge\s+Mental\s+Status)\s*:\s*(.*?)(?=\n[ \t]*(?:Discharge\s+(?:Disposition|Diagnosis|Condition|Instructions|Medications)|Followup\s+Instructions|Medications\s+on\s+Admission|Pertinent\s+Results|Brief\s+Hospital\s+Course|Past\s+(?:Medical|Psychiatric)\s+History|Family\s+History|Social\s+History|Allergies|___\s*$|Name:)|\Z)",
            re.DOTALL,
        )
        for src in mse_sources:
            if not src:
                continue
            m = mse_pat.search(src)
            if m and len(m.group(1).strip()) >= 8:
                sections["mental_status_exam"] = m.group(1).strip()
                break

        pph_sources = [
            sections.get("past_medical_history", ""),
            sections.get("history_present_illness", ""),
            clean_text,
        ]
        pph_pat = re.compile(
            r"(?im)^[ \t]*(?:Past\s+Psychiatric\s+History|Psychiatric\s+History)\s*:\s*(.*?)(?=\n[ \t]*(?:Past\s+Medical\s+History|Family\s+(?:Psychiatric\s+)?History|Social\s+History|Physical\s+Exam|Pertinent\s+Results|Brief\s+Hospital\s+Course|Medications\s+on\s+Admission|Discharge\s+|\Z)|\Z)",
            re.DOTALL,
        )
        for src in pph_sources:
            if not src:
                continue
            m = pph_pat.search(src)
            if m and len(m.group(1).strip()) >= 8:
                sections["past_psychiatric_history"] = m.group(1).strip()
                break

        return sections, offsets

    def classify_section_content(
        self,
        raw_content: Optional[str],
        sec_name: Optional[str] = None,
    ) -> Tuple[SectionStatus, str, int]:
        """
        Avalia o conteúdo bruto da seção e retorna:
        (Status, conteúdo_higienizado, contagem_palavras_úteis).
        """
        if raw_content is None:
            return SectionStatus.ABSENT, "", 0

        clean_text = raw_content.strip()
        if not clean_text:
            return SectionStatus.ABSENT, "", 0

        # Normalização para checagem de placeholders vagos ou negativas documentadas
        clean_normalized = re.sub(r"[^\w\s]", "", clean_text.lower()).strip()
        placeholder_tokens = {
            "none", "none documented", "na", "n a", "deferred",
            "unknown", "pending", "see above", "unremarkable",
            "deferred to outpatient followup", "none reported"
        }

        if clean_normalized in placeholder_tokens or clean_normalized.startswith("deferred to outpatient"):
            # Em seções opcionais/condicionais de Psiquiatria (ex: Major Surgical Procedure: None),
            # negativa explícita é NOT_APPLICABLE e não omissão documental.
            if sec_name in self.CONDITIONAL_NEGATIVE_AS_NA_SECTIONS:
                return SectionStatus.NOT_APPLICABLE, clean_text, 0
            return SectionStatus.ABSENT, clean_text, 0

        # Remove marcadores de desidentificação para contar palavras clínicas reais
        deanon_text = self.ANONYMIZATION_PATTERN.sub("", clean_text).strip()
        words = re.findall(r"\b[A-Za-z0-9\-]+\b", deanon_text)

        # Se houver cabeçalho mas todo o corpo consistir em "___" ou menos de 2 palavras úteis
        if len(words) < 2 and bool(self.ANONYMIZATION_PATTERN.search(clean_text)):
            return SectionStatus.ANONYMIZED_PLACEHOLDER, clean_text, len(words)

        if len(words) < 2 and re.match(r"^[\s\-_.\?*]+$", clean_text):
            return SectionStatus.ABSENT, "", 0

        return SectionStatus.DOCUMENTED, clean_text, len(words)

    def parse(self, text: str) -> Dict[str, Any]:
        """
        Segmenta o texto bruto do sumário de alta em seções flexíveis baseadas em âncoras MIMIC-IV
        e classifica seus status (DOCUMENTED, ANONYMIZED_PLACEHOLDER, NOT_APPLICABLE, ABSENT).
        """
        if not text:
            return {
                "raw_text": "",
                "sections": {},
                "section_stats": {},
                "section_offsets": {},
                "coverage_summary": {},
                "specialized_extracts": {
                    "functional_limitations": {"has_functional_guidance": False, "items": []},
                    "red_flags": {"has_red_flags": False, "count": 0, "flag_types": []},
                    "medication_list": [],
                },
            }

        # Higienização leve de codificação Windows-1252 (\x92 -> ') sem alterar offsets significativamente
        clean_text = (
            text.replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\x92", "'")
            .replace("\x93", '"')
            .replace("\x94", '"')
        )

        raw_extracted, section_offsets = self._segment_by_top_level_anchors(clean_text)

        extracted_sections: Dict[str, str] = {}
        section_stats: Dict[str, Dict[str, Any]] = {}

        documented_count = 0
        anonymized_count = 0
        not_applicable_count = 0
        absent_count = 0

        for sec_name in self.TARGET_SECTION_PATTERNS.keys():
            raw_val = raw_extracted.get(sec_name)
            if raw_val is not None:
                status, clean_val, word_count = self.classify_section_content(raw_val, sec_name=sec_name)
            else:
                status, clean_val, word_count = SectionStatus.ABSENT, "", 0

            extracted_sections[sec_name] = clean_val
            section_stats[sec_name] = {
                "status": status.value,
                "present": (status == SectionStatus.DOCUMENTED),
                "is_anonymized": (status == SectionStatus.ANONYMIZED_PLACEHOLDER),
                "is_not_applicable": (status == SectionStatus.NOT_APPLICABLE),
                "char_count": len(clean_val),
                "word_count": word_count,
            }

            if status == SectionStatus.DOCUMENTED:
                documented_count += 1
            elif status == SectionStatus.ANONYMIZED_PLACEHOLDER:
                anonymized_count += 1
            elif status == SectionStatus.NOT_APPLICABLE:
                not_applicable_count += 1
            else:
                absent_count += 1

        # Extrações especializadas de segurança e transição de cuidado (com léxico 100% psiquiátrico + clínico)
        transition_text = "\n".join(
            p for p in [
                extracted_sections.get("discharge_instructions", ""),
                extracted_sections.get("discharge_condition", ""),
                extracted_sections.get("followup_instructions", ""),
                extracted_sections.get("discharge_disposition", ""),
            ] if p
        )
        functional_limits = self.extract_functional_limitations(transition_text)

        red_flags_text = "\n".join(
            p for p in [
                extracted_sections.get("discharge_instructions", ""),
                extracted_sections.get("followup_instructions", ""),
            ] if p
        )
        red_flags = self.extract_red_flags(red_flags_text)

        medication_items = self.extract_medication_list(
            extracted_sections.get("discharge_medications", "")
        )
        admission_med_items = self.extract_medication_list(
            extracted_sections.get("medications_admission", "")
        )

        total_sections = len(self.TARGET_SECTION_PATTERNS)
        evaluable_sections = total_sections - anonymized_count - not_applicable_count
        comp_pct = round(documented_count / evaluable_sections * 100.0, 1) if evaluable_sections > 0 else 100.0

        return {
            "raw_text": clean_text,
            "total_words": len(clean_text.split()),
            "total_chars": len(clean_text),
            "sections": extracted_sections,
            "section_stats": section_stats,
            "section_offsets": section_offsets,
            "coverage_summary": {
                "total_target_sections": total_sections,
                "documented_count": documented_count,
                "anonymized_count": anonymized_count,
                "not_applicable_count": not_applicable_count,
                "absent_count": absent_count,
                "evaluable_sections": evaluable_sections,
                "documentation_rate_pct": round(documented_count / total_sections * 100.0, 1),
                "comp_pct": comp_pct,
                "effective_coverage_pct": comp_pct,
            },
            "specialized_extracts": {
                "functional_limitations": functional_limits,
                "red_flags": red_flags,
                "medication_list": medication_items,
                "admission_medication_list": admission_med_items,
            },
        }

    # ==============================================================================
    # HIGIENIZAÇÃO, COMPRESSÃO SELETIVA E PAYLOADS (SINGLE-PASS 8K & DUAL-PASS 2K)
    # ==============================================================================

    @staticmethod
    def _clean_medication_section_for_llm(med_text: str) -> str:
        """
        Remove linhas redundantes de dispensação de farmácia ('Disp:*... Refills:*...') e
        reduz duplicações 'RX *...' quando a linha numerada equivalente já contém o fármaco,
        economizando tokens sem perder fármaco, dose, unidade, via ou frequência.
        """
        if not med_text:
            return ""
        lines = [ln.rstrip() for ln in med_text.split("\n")]
        cleaned: List[str] = []
        last_numbered_drug = ""

        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            # Remove apenas linhas puras de quantidade dispensada / refills
            if re.match(r"^(?:Disp:|Refills:|Tablet\s+Refills:|No\s+refills).*$", s, re.IGNORECASE):
                continue
            # Remove trecho inline de Disp #*... Refills:*... mantendo Sig: e posologia intactos
            s_inline = re.sub(r"\s*Disp\s*:\s*\*?[^*\n]+\*?(?:\s*Refills\s*:\s*\*?\d+\*?)?", "", s, flags=re.IGNORECASE)
            s_inline = re.sub(r"\s*Refills\s*:\s*\*?\d+\*?", "", s_inline, flags=re.IGNORECASE).strip()

            m_num = re.match(r"^\d+[\.\)]\s*([A-Za-z][A-Za-z0-9\-]+)", s_inline)
            if m_num:
                last_numbered_drug = m_num.group(1).lower()
                cleaned.append(s_inline)
                continue

            # Se for linha RX *<drug> ... idêntica ao item numerado imediatamente acima, é duplicata eletrônica
            m_rx = re.match(r"^RX\s*\*\s*([A-Za-z][A-Za-z0-9\-]+)", s_inline, re.IGNORECASE)
            if m_rx and last_numbered_drug and m_rx.group(1).lower() == last_numbered_drug:
                # Só descarta se o item anterior já tiver dose e frequência/via; caso contrário preserva
                if cleaned and re.search(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?)\b", cleaned[-1], re.I):
                    continue

            if s_inline:
                cleaned.append(s_inline)

        return "\n".join(cleaned)

    @classmethod
    def _compress_clinical_narrative_preserving_high_value(cls, text: str, word_budget: int) -> str:
        """
        Comprime narrativas longas (BHC / HPI) preservando abertura, desfecho e TODAS as sentenças
        do miolo com alta densidade clínica (psicofármacos, suspensões, eventos adversos, risco suicida, diagnósticos),
        em vez de aplicar corte cego Head+Tail.
        """
        words = text.split()
        if len(words) <= word_budget or word_budget <= 40:
            return " ".join(words[:word_budget]) if len(words) > word_budget else text

        # Unir quebras de linha duras (wrapping de ~66 chars do MIMIC) dentro de parágrafos mantendo marcadores de tópico
        unwrapped = re.sub(r"(?<!\n)\n(?!\s*(?:\d+[\.\)]|\*|#|-|[A-Z][A-Za-z\s/]{2,28}:))", " ", text)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", unwrapped) if s.strip()]

        if len(sentences) <= 4:
            half = max(20, word_budget // 2)
            return f"{' '.join(words[:half])}\n[... trecho condensado ...]\n{' '.join(words[-half:])}"

        # Pontuação de relevância por sentença (preservando sempre início e fim)
        scored_indices: List[Tuple[int, float, int]] = []
        n_sent = len(sentences)
        for idx, sent in enumerate(sentences):
            wc = len(sent.split())
            score = 0.0
            if idx < 2:
                score += 100.0  # Abertura (motivo/admissão)
            if idx >= n_sent - 2:
                score += 95.0   # Desfecho e plano na alta
            matches = cls.HIGH_VALUE_CLINICAL_TERMS.findall(sent)
            score += len(matches) * 15.0
            if re.search(r"(?:^#|\d+[\.\)]|^[A-Z][A-Za-z\s/]{2,25}:)", sent):
                score += 10.0   # Cabeçalho de problema psiquiátrico
            scored_indices.append((idx, score, wc))

        # Seleciona sentenças por prioridade de score até preencher word_budget, preservando a ordem cronológica original
        selected_idx = set()
        used_words = 0
        for idx, score, wc in sorted(scored_indices, key=lambda x: (-x[1], x[0])):
            if used_words + wc <= word_budget or not selected_idx:
                selected_idx.add(idx)
                used_words += wc

        ordered_idx = sorted(selected_idx)
        out_parts: List[str] = []
        prev_idx = -1
        for idx in ordered_idx:
            if prev_idx != -1 and idx > prev_idx + 1:
                out_parts.append("[...]")
            out_parts.append(sentences[idx])
            prev_idx = idx

        return "\n".join(out_parts)

    def _prepare_section_for_llm(
        self,
        sec_key: str,
        sections: Dict[str, str],
        section_stats: Dict[str, Dict[str, Any]],
        clean_meds: bool = False,
    ) -> str:
        """Rotula seções censuradas pelo PhysioNet ('___') e higieniza ruído administrativo de farmácia."""
        raw_val = sections.get(sec_key, "")
        if not raw_val:
            return ""
        status = section_stats.get(sec_key, {}).get("status")
        if status == SectionStatus.ANONYMIZED_PLACEHOLDER.value or re.fullmatch(r"[\s_\.\-\*\[\]]+", raw_val.strip()):
            return "[HIPAA DE-IDENTIFIED BY PHYSIONET — DO NOT PENALIZE AS MISSING]"
        if clean_meds:
            return self._clean_medication_section_for_llm(raw_val)
        return raw_val

    def build_lean_payload_for_llm(
        self,
        parsed_data: Dict[str, Any],
        max_tokens: int = 1800,
        token_per_word_ratio: float = 1.33,
    ) -> Dict[str, Any]:
        """
        Constrói payload estruturado com todas as seções psiquiátricas críticas,
        removendo ruído administrativo de dispensação e aplicando compressão seletiva de alto valor
        apenas quando o laudo excede max_tokens.
        - Para modelos 8k+ (Qwen2.5, LLaMA-3.1, OpenBioLLM-8B, Mistral-v0.3): max_tokens=6000 envia 100% do sumário clínico.
        - Para janelas curtas (BioMistral 2k): max_tokens=1500/1800 ou use build_dual_pass_payloads_for_llm.
        """
        sections = parsed_data.get("sections", {})
        section_stats = parsed_data.get("section_stats", {})

        # Todas as seções clínicas psiquiátricas ordenadas por prioridade causal e de segurança
        priority_sections = [
            ("Chief Complaint", self._prepare_section_for_llm("chief_complaint", sections, section_stats)),
            ("Allergies", self._prepare_section_for_llm("allergies", sections, section_stats)),
            ("Discharge Diagnosis", self._prepare_section_for_llm("discharge_diagnosis", sections, section_stats)),
            ("Medications on Admission", self._prepare_section_for_llm("medications_admission", sections, section_stats, clean_meds=True)),
            ("Discharge Medications", self._prepare_section_for_llm("discharge_medications", sections, section_stats, clean_meds=True)),
            ("Discharge Condition", self._prepare_section_for_llm("discharge_condition", sections, section_stats)),
            ("Mental Status Exam", self._prepare_section_for_llm("mental_status_exam", sections, section_stats)),
            ("Discharge Disposition", self._prepare_section_for_llm("discharge_disposition", sections, section_stats)),
            ("Discharge Instructions", self._prepare_section_for_llm("discharge_instructions", sections, section_stats)),
            ("Followup Instructions", self._prepare_section_for_llm("followup_instructions", sections, section_stats)),
            ("Brief Hospital Course", self._prepare_section_for_llm("brief_hospital_course", sections, section_stats)),
            ("History of Present Illness", self._prepare_section_for_llm("history_present_illness", sections, section_stats)),
            ("Past Psychiatric History", self._prepare_section_for_llm("past_psychiatric_history", sections, section_stats)),
            ("Past Medical History", self._prepare_section_for_llm("past_medical_history", sections, section_stats)),
            ("Major Procedure", self._prepare_section_for_llm("major_surgical_procedure", sections, section_stats)),
        ]

        lean_dict: Dict[str, str] = {}
        text_blocks: List[str] = []
        current_words = 0
        ratio = max(1.0, float(token_per_word_ratio))
        max_words = max(50, int(max_tokens / ratio))

        # Orçamento máximo dedicado para BHC/HPI apenas quando houver risco de estouro
        total_raw_sec_words = sum(len(c.split()) for _, c in priority_sections if c)
        needs_compression = total_raw_sec_words > max_words
        budget_for_course = int(max_words * 0.42) if needs_compression else max_words

        for sec_name, content in priority_sections:
            if not content:
                continue

            content_words = content.split()
            if needs_compression and sec_name in {"Brief Hospital Course", "History of Present Illness"} and len(content_words) > budget_for_course:
                clean_sec_content = self._compress_clinical_narrative_preserving_high_value(content, budget_for_course)
            else:
                clean_sec_content = content

            sec_words = len(clean_sec_content.split())
            if current_words + sec_words <= max_words:
                lean_dict[sec_name] = clean_sec_content
                text_blocks.append(f"=== {sec_name.upper()} ===\n{clean_sec_content}")
                current_words += sec_words
            else:
                remaining_word_budget = max_words - current_words
                if remaining_word_budget > 25:
                    if sec_name in {"Brief Hospital Course", "History of Present Illness"}:
                        truncated = self._compress_clinical_narrative_preserving_high_value(clean_sec_content, remaining_word_budget)
                    else:
                        truncated = " ".join(clean_sec_content.split()[:remaining_word_budget]) + " [...]"
                    lean_dict[sec_name] = truncated
                    text_blocks.append(f"=== {sec_name.upper()} ===\n{truncated}")
                    current_words += len(truncated.split())
                break

        full_lean_text = "\n\n".join(text_blocks)
        estimated_tokens = int(current_words * ratio)
        estimated_tokens_bpe_real = int(current_words * 1.95)
        total_orig_words = max(1, parsed_data.get("total_words", current_words))

        return {
            "lean_sections": lean_dict,
            "lean_formatted_text": full_lean_text,
            "word_count": current_words,
            "estimated_tokens": estimated_tokens,
            "estimated_tokens_bpe_real": estimated_tokens_bpe_real,
            "fits_biomistral_2048": (estimated_tokens <= 2000),
            "is_condensed": bool(needs_compression),
            "sections_filtered": bool(current_words < total_orig_words),
            "coverage_words_pct": round(min(100.0, current_words / total_orig_words * 100.0), 1),
        }

    def build_dual_pass_payloads_for_llm(
        self,
        parsed_data: Dict[str, Any],
        max_tokens_per_pass: int = 860,
        pass1_max_tokens: Optional[int] = None,
        pass2_max_tokens: Optional[int] = None,
        pass1_bpe_ratio: float = 2.40,
        pass2_bpe_ratio: float = 2.75,
    ) -> Dict[str, Any]:
        """
        Gera DOIS grupamentos complementares de tokens (Dual-Pass Aspect-Guided Split) para que
        modelos de janela curta (BioMistral-7B 2.048 tokens) avaliem as seções críticas sem estouro
        quando somados à Ficha de Fatos compacta, instruções de sistema e reserva de saída JSON:
          - Pass 1 (Eixo Psicopatológico, Completude e Nexo Causal): D1, D2, D5
          - Pass 2 (Eixo Psicofarmacológico, Risco e Transição de Cuidado): D3, D4
        """
        sections = parsed_data.get("sections", {})
        section_stats = parsed_data.get("section_stats", {})

        p1_budget = int(pass1_max_tokens if pass1_max_tokens is not None else max_tokens_per_pass)
        p2_budget = int(pass2_max_tokens if pass2_max_tokens is not None else min(max_tokens_per_pass, 760))

        # Extrair sentenças farmacológicas / de evento adverso do BHC para enriquecer o Pass 2 sem duplicar o BHC inteiro
        bhc_text = self._prepare_section_for_llm("brief_hospital_course", sections, section_stats)
        bhc_med_sentences: List[str] = []
        if bhc_text:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", bhc_text):
                if re.search(
                    r"\b(?:discontinu\w*|stopp\w*|held|initiat\w*|start\w*|titrat\w*|switch\w*|taper\w*|"
                    r"contraindicat\w*|adverse|toxicit\w*|allerg\w*|rash|mg|mcg|lithium|clozapine|"
                    r"lamotrigine|valproate|haloperidol|risperidone|olanzapine|quetiapine|sertraline|"
                    r"fluoxetine|venlafaxine|lorazepam|suicide|safety|plan)\b",
                    sent,
                    re.IGNORECASE,
                ):
                    bhc_med_sentences.append(sent.strip())
        bhc_med_excerpt = "\n".join(bhc_med_sentences[:10])
        excerpt_words = bhc_med_excerpt.split()
        if len(excerpt_words) > 100:
            bhc_med_excerpt = " ".join(excerpt_words[:100]) + " [...]"

        pass1_sections = [
            ("Service", self._prepare_section_for_llm("service", sections, section_stats)),
            ("Chief Complaint", self._prepare_section_for_llm("chief_complaint", sections, section_stats)),
            ("Discharge Diagnosis", self._prepare_section_for_llm("discharge_diagnosis", sections, section_stats)),
            ("Mental Status Exam", self._prepare_section_for_llm("mental_status_exam", sections, section_stats)),
            ("Brief Hospital Course", bhc_text),
            ("History of Present Illness", self._prepare_section_for_llm("history_present_illness", sections, section_stats)),
            ("Past Psychiatric History", self._prepare_section_for_llm("past_psychiatric_history", sections, section_stats)),
            ("Past Medical History", self._prepare_section_for_llm("past_medical_history", sections, section_stats)),
            ("Major Procedure", self._prepare_section_for_llm("major_surgical_procedure", sections, section_stats)),
        ]

        # Ordem priorizada no Pass 2 para preservar medicações, alergias, extrato BHC, orientações e follow-up
        pass2_sections = [
            ("Allergies", self._prepare_section_for_llm("allergies", sections, section_stats)),
            ("Discharge Medications", self._prepare_section_for_llm("discharge_medications", sections, section_stats, clean_meds=True)),
            ("Hospital Course Pharmacotherapy & Safety Excerpt", bhc_med_excerpt),
            ("Discharge Instructions", self._prepare_section_for_llm("discharge_instructions", sections, section_stats)),
            ("Followup Instructions", self._prepare_section_for_llm("followup_instructions", sections, section_stats)),
            ("Discharge Diagnosis", self._prepare_section_for_llm("discharge_diagnosis", sections, section_stats)),
            ("Discharge Condition", self._prepare_section_for_llm("discharge_condition", sections, section_stats)),
            ("Discharge Disposition", self._prepare_section_for_llm("discharge_disposition", sections, section_stats)),
            ("Medications on Admission", self._prepare_section_for_llm("medications_admission", sections, section_stats, clean_meds=True)),
        ]

        def _pack(sec_list: List[Tuple[str, str]], max_tok: int, ratio: float) -> Dict[str, Any]:
            # Razão calibrada pelo tokenizador real (ex.: 2,40 P1 / 2,75 P2 no BioMistral SentencePiece)
            max_words = max(80, int(max_tok / max(1.0, ratio)))
            packed_dict: Dict[str, str] = {}
            blocks: List[str] = []
            used_words = 0
            course_budget = int(max_words * 0.48)

            for s_name, s_val in sec_list:
                if not s_val:
                    continue
                s_words = len(s_val.split())
                if s_name in {"Brief Hospital Course", "History of Present Illness"} and s_words > course_budget:
                    s_val = self._compress_clinical_narrative_preserving_high_value(s_val, course_budget)
                    s_words = len(s_val.split())
                if used_words + s_words <= max_words:
                    packed_dict[s_name] = s_val
                    blocks.append(f"=== {s_name.upper()} ===\n{s_val}")
                    used_words += s_words
                else:
                    rem = max_words - used_words
                    if rem > 20:
                        if s_name in {"Brief Hospital Course", "History of Present Illness"}:
                            trunc = self._compress_clinical_narrative_preserving_high_value(s_val, rem)
                        else:
                            trunc = " ".join(s_val.split()[:rem]) + " [...]"
                        packed_dict[s_name] = trunc
                        blocks.append(f"=== {s_name.upper()} ===\n{trunc}")
                        used_words += len(trunc.split())
                    break

            return {
                "sections": packed_dict,
                "formatted_text": "\n\n".join(blocks),
                "word_count": used_words,
                "estimated_tokens_bpe": int(used_words * ratio),
            }

        p1 = _pack(pass1_sections, p1_budget, pass1_bpe_ratio)
        p2 = _pack(pass2_sections, p2_budget, pass2_bpe_ratio)
        combined_eval_text = p1["formatted_text"] + "\n\n" + p2["formatted_text"]
        total_words_sent = p1["word_count"] + p2["word_count"]

        return {
            "pass_1_clinical_coherence": p1,
            "pass_2_medication_and_transition": p2,
            "combined_source_text": combined_eval_text,
            "total_words_across_passes": total_words_sent,
        }

    def extract_functional_limitations(self, text: str) -> Dict[str, Any]:
        """
        Detecta orientações sobre limitações funcionais e comportamentais ('o que o paciente não deve fazer'),
        combinando critérios clínicos gerais e critérios específicos de segurança psiquiátrica.
        """
        limitations = []
        patterns = [
            # Critérios gerais (mantidos para compatibilidade)
            (r"(?:do not|no)\s+(?:heavy\s+lifting|lift|drive|drive for|bathe|soak|swim)", "Restrição física direta"),
            (r"weight\s+limit(?:ation)?\s*(?:of|is)?\s*(\d+\s*(?:lbs|pounds|kg))", "Limite de carga de peso"),
            (r"(?:rest\s+for|bed\s+rest|avoid\s+strenuous|limit\s+activity)", "Repouso e restrição de esforço"),
            (r"(?:low\s+salt|low\s+sodium|fluid\s+restrict\w*|diabetic\s+diet|npo)", "Restrição dietética ou hídrica"),
            (r"(?:activity\s+status|ambulatory\s+status):\s*(.*?)(?=\n|\Z)", "Status funcional na alta"),
            # Critérios específicos de Psiquiatria e transição segura
            (r"(?:do not|avoid|no)\s+driv(?:e|ing)(?:\s+(?:while|until|or\s+operat\w+))?[^.\n]{0,60}", "Restrição de direção sob psicotrópicos/sedação"),
            (r"(?:abstain|avoid|do not\s+use|refrain\s+from|no)\s+(?:from\s+)?(?:alcohol|etoh|illicit\s+drugs|substances?|cannabis|marijuana|cocaine|opioids?)", "Abstinência de álcool e substâncias psicoativas"),
            (r"(?:no\s+access|remove|restrict\w*|lock(?:ed)?\s+up|avoid\s+access)[^.\n]{0,30}(?:firearms?|guns?|weapons?|lethal\s+means|sharps)", "Restrição de acesso a armas e meios letais"),
            (r"(?:do not|never)\s+(?:stop|discontinue|change)\s+(?:taking\s+)?(?:your\s+)?(?:psychiatric\s+)?med(?:ication)?s?[^.\n]{0,50}", "Adesão farmacológica estrita (sem suspensão abrupta)"),
            (r"(?:partial\s+hospitalization|php|intensive\s+outpatient|iop|aa|na|support\s+group|safety\s+plan|sleep\s+hygiene)", "Plano de reabilitação psicossocial e suporte"),
        ]

        for pat, cat in patterns:
            matches = re.findall(pat, text, re.IGNORECASE)
            for m in matches:
                val = m if isinstance(m, str) else " ".join(m)
                if val.strip():
                    limitations.append({"category": cat, "snippet": val.strip()})

        return {
            "has_functional_guidance": len(limitations) > 0,
            "items": limitations,
        }

    def extract_red_flags(self, text: str) -> Dict[str, Any]:
        """
        Detecta presença de sinais de alarme ('red flags') clínicos e psiquiátricos orientados ao paciente.
        """
        red_flag_keywords = [
            # Critérios gerais
            (r"(?:call|seek|go to|return to)\s+(?:the\s+)?(?:ed|er|emergency|nearest\s+emergency|doctor|physician|clinic)", "Orientação de emergência"),
            (r"(?:fever|temperature\s+greater\s+than|chills|sweats)", "Febre / calafrios"),
            (r"(?:chest\s+pain|pressure|tightness)", "Dor torácica"),
            (r"(?:shortness\s+of\s+breath|difficulty\s+breathing|sob)", "Dispneia / falta de ar"),
            (r"(?:bleeding|blood\s+in|vomiting\s+blood|black\s+stool|hematochezia|melena)", "Sangramento ativo"),
            (r"(?:severe\s+pain|uncontrolled\s+pain|worsening\s+pain)", "Dor refratária intensa"),
            (r"(?:redness|swelling|drainage|pus|discharge\s+from\s+wound)", "Sinais flogísticos da ferida cirúrgica"),
            # Critérios específicos de Psiquiatria
            (r"(?:suicid\w*|self[\-\s]?harm|hurt(?:ing)?\s+yourself|thoughts\s+of\s+(?:death|dying|harming)|overdose|cutting|\bsi\b)", "Risco de suicídio / automutilação"),
            (r"(?:homicid\w*|hurt(?:ing)?\s+others|hallucinat\w*|paranoi\w*|psychotic|mania|manic|worsening\s+(?:depression|anxiety|mood|symptoms)|severe\s+insomnia)", "Descompensação psicopatológica / heteroagressão"),
            (r"(?:988|911|crisis\s+(?:line|hotline|team|center)|suicide\s+(?:hotline|lifeline)|safety\s+plan|best\s+team)", "Linha de crise / Emergência psiquiátrica (988/911)"),
            (r"(?:rash|stevens[\-\s]?johnson|lithium\s+toxicity|coarse\s+tremor|ataxia|confusion|muscle\s+rigidity|stiffness|neuroleptic\s+malignant|serotonin\s+syndrome|akathisia|dystonia|agranulocytosis|sore\s+throat)", "Toxicidade psicofarmacológica (SJS/SNM/Lítio/Clozapina)"),
        ]

        found_flags = []
        for pat, label in red_flag_keywords:
            if re.search(pat, text, re.IGNORECASE):
                found_flags.append(label)

        return {
            "has_red_flags": len(found_flags) > 0,
            "count": len(found_flags),
            "flag_types": list(set(found_flags)),
        }

    @staticmethod
    def _consolidate_multiline_medications(text: str) -> List[str]:
        """
        Reconstrução de Prescrições Multi-Linha do MIMIC-IV-Note.
        Agrupa linhas quebradas ('1. Quetiapine 50 mg Tablet \\n Sig: One Tablet PO QHS \\n Disp:*30*')
        em um único item posológico por medicamento, evitando falsos positivos de omissão.
        """
        if not text:
            return []

        raw_lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if not raw_lines:
            return []

        has_numbered_items = any(re.match(r"^\d+[\.\)]\s*\S+", ln) for ln in raw_lines)
        consolidated: List[str] = []
        last_numbered_drug = ""

        for line in raw_lines:
            low = line.lower()
            if any(h in low for h in ["discharge medications", "medications on discharge", "medications on admission", "name:", "date:"]):
                continue
            if re.match(r"^[-_=*]{3,}$", line):
                continue

            m_num = re.match(r"^\d+[\.\)]\s*(.*)$", line)
            if m_num:
                clean_item = m_num.group(1).strip()
                if len(clean_item) >= 3:
                    consolidated.append(clean_item)
                    first_tok = clean_item.split()[0].lower() if clean_item.split() else ""
                    last_numbered_drug = first_tok
                continue

            m_rx = re.match(r"^RX\s*\*\s*(.*)$", line, re.IGNORECASE)
            if m_rx:
                rx_body = m_rx.group(1).strip()
                rx_drug = rx_body.split()[0].lower() if rx_body.split() else ""
                if has_numbered_items and consolidated:
                    # Se o RX * repete o mesmo fármaco do item numerado anterior, enriquece a linha anterior em vez de duplicar
                    if last_numbered_drug and rx_drug == last_numbered_drug:
                        consolidated[-1] = f"{consolidated[-1]} {rx_body}".strip()
                    else:
                        consolidated.append(rx_body)
                else:
                    consolidated.append(rx_body)
                continue

            # Linha não numerada: verificar se é continuação de prescrição multi-linha
            is_continuation_prefix = bool(re.match(
                r"^(?:Sig:|Disp:|Refills:|Tablet|Capsule|Extended\s+Release|Release|PO\b|IV\b|IM\b|SC\b|SQ\b|"
                r"DAILY|BID|TID|QID|QHS|PRN|Q\d+H|once|every|take\b|one\b|two\b|half\b|\(\d+\)|at\s+bedtime|"
                r"as\s+needed|with\s+meals|by\s+mouth|orally|no\s+refills)",
                line,
                re.IGNORECASE,
            ))

            if consolidated and (is_continuation_prefix or has_numbered_items):
                # Só anexa à prescrição anterior se não parecer um novo nome de fármaco isolado sem numeração
                looks_like_new_drug = (
                    not is_continuation_prefix
                    and not has_numbered_items
                    and bool(re.match(r"^[A-Z][a-z]{3,}", line))
                )
                if not looks_like_new_drug:
                    consolidated[-1] = f"{consolidated[-1]} {line}".strip()
                    continue

            if len(line) >= 4:
                consolidated.append(line)

        return consolidated

    def extract_medication_list(self, text: str) -> List[Dict[str, Any]]:
        """Extrai itens consolidados de medicação e audita elementos da integridade documental posológica."""
        if not text:
            return []

        consolidated_lines = self._consolidate_multiline_medications(text)
        meds = []

        dose_pattern = re.compile(
            r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|gm|ml|units?|meq|pills?|tabs?|tablets?|caps?|capsules?|puff|neb|spray|drops?|%)\b",
            re.IGNORECASE,
        )
        unit_pattern = re.compile(
            r"\b(?:mg|mcg|g|gm|ml|units?|meq|pills?|tabs?|tablets?|caps?|capsules?|puff|neb|spray|drops?|%)\b",
            re.IGNORECASE,
        )
        route_pattern = re.compile(
            r"\b(?:PO|IV|IM|SC|SQ|SubQ|PR|SL|IH|TOP|NEB|ID|TD|transdermal|subcutaneous|intramuscular|oral|orally|by\s+mouth|topical|inhalation)\b",
            re.IGNORECASE,
        )
        freq_pattern = re.compile(
            r"\b(?:DAILY|QDAY|QAM|QPM|QHS|HS|BID|TID|QID|Q4H|Q6H|Q8H|Q12H|PRN|"
            r"once(?:\s+(?:a\s+day|daily|weekly))?|twice(?:\s+(?:a\s+day|daily))?|three\s+times(?:\s+(?:a\s+day|daily))?|"
            r"four\s+times(?:\s+(?:a\s+day|daily))?|every\s+(?:\d+\s+hours?|day|night|morning|evening|bedtime)|"
            r"at\s+bedtime|bedtime|as\s+needed|weekly|monthly|with\s+meals)\b",
            re.IGNORECASE,
        )

        for clean_line in consolidated_lines:
            if len(clean_line) < 4:
                continue

            has_dose = bool(dose_pattern.search(clean_line))
            has_unit = bool(unit_pattern.search(clean_line))
            has_route = bool(route_pattern.search(clean_line))
            has_freq = bool(freq_pattern.search(clean_line))

            # Integridade posológica completa: requer dose com unidade e (via ou frequência)
            is_complete = has_dose and has_unit and (has_route or has_freq)

            # Prescrições condicionais legítimas (NOT_APPLICABLE)
            is_home_meds = bool(re.search(
                r"\b(?:continue|resume|maintain)\s+(?:all\s+)?(?:home|prior|pre-admission|pre-hospital|previous|outpatient)\s+med(?:ication)?s?(?:\s+as\s+prescribed|\s+as\s+directed|\s+at\s+home)?\b|"
                r"\bcontinue\s+medications\s+as\s+prescribed\b",
                clean_line,
                re.IGNORECASE,
            ))
            is_taper_sliding = bool(re.search(
                r"\b(?:sliding\s+scale|ssi|taper(?:ing)?|taper\s+schedule|wean(?:ing)?|titrate|per\s+sliding\s+scale|as\s+directed\s+by\s+taper)\b",
                clean_line,
                re.IGNORECASE,
            ))
            is_topical = bool(re.search(
                r"\b(?:topical|cream|ointment|gel|lotion|shampoo|drops?|eye\s+drops?|ear\s+drops?|spray|patch|paste)\b",
                clean_line,
                re.IGNORECASE,
            ))
            is_topical_instruction = bool(re.search(
                r"\b(?:apply|affected\s+area|thin\s+layer|prn|as\s+needed|as\s+directed|instill|both\s+eyes|each\s+eye)\b",
                clean_line,
                re.IGNORECASE,
            ))
            is_topical_exempt = is_topical and (not has_dose or not has_unit) and is_topical_instruction

            is_not_applicable = is_home_meds or is_taper_sliding or is_topical_exempt

            if is_not_applicable:
                status = "NOT_APPLICABLE"
                na_reason = (
                    "home_medications_continuation" if is_home_meds
                    else ("tapering_sliding_scale" if is_taper_sliding else "topical_conditional_non_numeric")
                )
            elif is_complete:
                status = "COMPLETE"
                na_reason = None
            else:
                status = "INCOMPLETE"
                na_reason = None

            meds.append({
                "raw_line": clean_line,
                "status": status,
                "is_not_applicable": is_not_applicable,
                "not_applicable_reason": na_reason,
                "has_dose": has_dose,
                "has_unit": has_unit,
                "has_route": has_route,
                "has_freq": has_freq,
                "is_posology_complete": is_complete or is_not_applicable,
            })

        return meds
