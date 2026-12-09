"""
pipeline/heuristics.py
Camada 2 da Pipeline: Métricas Determinísticas e Heurísticas Calibradas.
Implementa:
1. Normalização de desidentificação ('___') e calibração de legibilidade Flesch/FKGL
   (avaliada separadamente para narrativa clínica e instruções ao paciente).
2. Integridade Documental Posológica (presença estrutural dos 5 elementos de prescrição).
3. Auditoria Contextual de Siglas Proibidas (ISMP / Joint Commission).
4. Coletor de Telemetria Computacional (ms/laudo, doc/s e consumo de memória RAM via psutil).
"""

import re
import time
import os
from typing import Dict, Any, List, Optional, Tuple
import psutil

from .config import MANDATORY_SECTIONS, SECTION_DISPLAY_NAMES
from .parsers import DischargeSummaryParser, SectionStatus
from .abbreviations_checker import ClinicalAbbreviationsAuditor
from .academic_metrics import AcademicMetricsEvaluator

class HeuristicQualityEvaluator:
    """Avaliador determinístico calibrado de qualidade documental para sumários de alta."""

    def __init__(self):
        self.parser = DischargeSummaryParser()
        self.abbr_auditor = ClinicalAbbreviationsAuditor()
        self.academic_evaluator = AcademicMetricsEvaluator()
        self._process = psutil.Process(os.getpid())

    # ==============================================================================
    # 1. PRÉ-PROCESSAMENTO E CALIBRAÇÃO DE LEGIBILIDADE (Flesch / FKGL)
    # ==============================================================================

    def clean_text_for_readability(self, text: str) -> str:
        """
        Pré-processamento rigoroso para cálculo de legibilidade:
        1. Substitui marcadores de desidentificação ('___', '[**...**]') por substantivo neutro ('patient')
           para preservar o fluxo sintático e contagem silábica realista.
        2. Remove blocos puramente tabulares de exames laboratoriais (ex: 'WBC-10.2 Hgb-12.0 Plt-250')
           que distorceriam o comprimento médio das sentenças.
        """
        if not text:
            return ""

        # Substituição de tokens de desidentificação por substantivo neutro padrão
        clean_text = re.sub(r"_{2,}", "patient", text)
        clean_text = re.sub(r"\[\*\*.*?\*\*\]", "hospital", clean_text)

        # Remoção de blocos tabulares de exames laboratoriais
        # Remove linhas com múltiplos pares de nome_exame-valor ou grades numéricas
        lines = clean_text.split("\n")
        filtered_lines = []
        lab_pattern = re.compile(r"(?:WBC|RBC|Hgb|Hct|Plt|Na|K|Cl|HCO3|BUN|Cr|Glu|PT|INR|PTT|MCV|MCH)\b\s*[-:=]?\s*\d+\.?\d*", re.IGNORECASE)

        for line in lines:
            # Se a linha contiver mais de 2 medidas laboratoriais em sequência, descarta como dado tabular
            lab_matches = lab_pattern.findall(line)
            if len(lab_matches) >= 2:
                continue
            # Remove linhas de traços separadores ou cabeçalhos tabulares repetitivos
            if re.match(r"^[\s\-_:=|*#]{4,}$", line):
                continue
            filtered_lines.append(line)

        return "\n".join(filtered_lines)

    def count_syllables_english(self, word: str) -> int:
        """Heurística precisa para contagem de sílabas em palavras na língua inglesa."""
        word = word.lower().strip()
        if len(word) <= 3:
            return 1
        word = re.sub(r"(?:[^laeiouy]|ed|es|e)$", "", word)
        word = re.sub(r"^y", "", word)
        syllables = len(re.findall(r"[aeiouy]{1,2}", word))
        return max(1, syllables)

    def calculate_readability(self, text: str, context_label: str = "general") -> Dict[str, Any]:
        """
        Calcula Flesch Reading Ease e Flesch-Kincaid Grade Level (FKGL).
        Nota Metodológica: O Flesch é tratado estritamente como um indicador exploratório
        de complexidade textual e legibilidade leiga, e não como medida de correção médica.
        """
        preprocessed = self.clean_text_for_readability(text)
        if not preprocessed or len(preprocessed.strip()) < 20:
            return {
                "context": context_label,
                "flesch_reading_ease": 0.0,
                "fkgl_grade_level": 0.0,
                "reading_level": "Indeterminado / Seção Ausente",
                "sentence_count": 0,
                "word_count": 0,
                "methodological_note": "Indicador exploratório de complexidade textual, não de correção médica."
            }

        sentences = [s.strip() for s in re.split(r"[.!?]+", preprocessed) if len(s.strip()) > 3]
        words = [w.strip() for w in re.findall(r"\b[A-Za-z\-]+\b", preprocessed)]
        
        num_sentences = max(1, len(sentences))
        num_words = max(1, len(words))

        if num_words < 5:
            return {
                "context": context_label,
                "flesch_reading_ease": 0.0,
                "fkgl_grade_level": 0.0,
                "reading_level": "Insuficiente após higienização",
                "sentence_count": num_sentences,
                "word_count": num_words,
                "methodological_note": "Indicador exploratório de complexidade textual, não de correção médica."
            }

        total_syllables = sum(self.count_syllables_english(w) for w in words)

        # Flesch Reading Ease Formula
        fre = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (total_syllables / num_words)
        fre = max(0.0, min(100.0, fre))

        # Flesch-Kincaid Grade Level Formula
        fkgl = 0.39 * (num_words / num_sentences) + 11.8 * (total_syllables / num_words) - 15.59
        fkgl = max(1.0, min(20.0, fkgl))

        if fkgl <= 8.0:
            level = "Acessível (Ensino Fundamental / 6º-8º ano)"
        elif fkgl <= 12.0:
            level = "Moderado (Ensino Médio)"
        else:
            level = "Complexo (Linguagem Técnica Hospitalar)"

        return {
            "context": context_label,
            "flesch_reading_ease": round(fre, 1),
            "fkgl_grade_level": round(fkgl, 1),
            "reading_level": level,
            "sentence_count": num_sentences,
            "word_count": num_words,
            "methodological_note": "Indicador exploratório de complexidade textual, não de correção médica."
        }

    # ==============================================================================
    # 2. INTEGRIDADE DOCUMENTAL POSOLÓGICA (Discharge Medications)
    # ==============================================================================

    def evaluate_medication_documental_integrity(self, parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Avalia a Integridade Documental Posológica das medicações de alta.
        Verifica para cada item a presença estrutural dos 5 elementos fundamentais:
        (1) Nome do fármaco, (2) Dose numérica, (3) Unidade de medida, (4) Via de administração e (5) Frequência.
        Retorna a proporção de prescrições completas (0.0 a 1.0) e a contagem exata de omissões por tipo.
        """
        raw_meds_text = parsed_data.get("sections", {}).get("discharge_medications", "")
        allergies_text = parsed_data.get("sections", {}).get("allergies", "").lower()

        if not raw_meds_text or len(raw_meds_text.strip()) < 5:
            return {
                "total_prescriptions": 0,
                "complete_prescriptions_count": 0,
                "documental_integrity_ratio": 0.0,
                "documental_integrity_percentage": 0.0,
                "posology_score": 50.0,
                "omissions_by_type": {
                    "missing_drug_name": 0,
                    "missing_dose_amount": 0,
                    "missing_dose_unit": 0,
                    "missing_route": 0,
                    "missing_frequency": 0
                },
                "allergy_warnings": [],
                "detailed_items": []
            }

        consolidated_lines = self.parser._consolidate_multiline_medications(raw_meds_text)

        # Regexes para captura dos 5 elementos posológicos (alinhados ao parser multi-linha e prescrições MIMIC-IV)
        dose_amount_pattern = re.compile(r"\b\d+(?:\.\d+)?\b")
        dose_unit_pattern = re.compile(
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

        detailed_items = []
        omissions_counts = {
            "missing_drug_name": 0,
            "missing_dose_amount": 0,
            "missing_dose_unit": 0,
            "missing_route": 0,
            "missing_frequency": 0
        }

        # Padrões para detecção de prescrições condicionais legítimas (NOT_APPLICABLE)
        home_meds_pattern = re.compile(
            r"\b(?:continue|resume|maintain)\s+(?:all\s+)?(?:home|prior|pre-admission|pre-hospital|previous|outpatient)\s+med(?:ication)?s?(?:\s+as\s+prescribed|\s+as\s+directed|\s+at\s+home)?\b|"
            r"\bcontinue\s+medications\s+as\s+prescribed\b",
            re.IGNORECASE
        )
        taper_sliding_pattern = re.compile(
            r"\b(?:sliding\s+scale|ssi|taper(?:ing)?|taper\s+schedule|wean(?:ing)?|titrate|per\s+sliding\s+scale|as\s+directed\s+by\s+taper)\b",
            re.IGNORECASE
        )
        topical_form_pattern = re.compile(
            r"\b(?:topical|cream|ointment|gel|lotion|shampoo|drops?|eye\s+drops?|ear\s+drops?|spray|patch|paste)\b",
            re.IGNORECASE
        )
        topical_instruction_pattern = re.compile(
            r"\b(?:apply|affected\s+area|thin\s+layer|prn|as\s+needed|as\s+directed|instill|both\s+eyes|each\s+eye)\b",
            re.IGNORECASE
        )

        for clean_line in consolidated_lines:
            if len(clean_line) < 3:
                continue

            # 1. Nome do Fármaco (primeiro bloco léxico da linha)
            first_words = clean_line.split()
            has_drug = len(first_words) > 0 and len(first_words[0]) >= 2
            drug_name = first_words[0] if has_drug else ""

            # 2. Dose Numérica
            has_dose_amount = bool(dose_amount_pattern.search(clean_line))
            # 3. Unidade de Medida
            has_dose_unit = bool(dose_unit_pattern.search(clean_line))
            # 4. Via de Administração
            has_route = bool(route_pattern.search(clean_line))
            # 5. Frequência / Posologia
            has_freq = bool(freq_pattern.search(clean_line))

            # Checagem de prescrições condicionais legítimas (NOT_APPLICABLE)
            # Evita penalizar falsos positivos em uso tópico, esquemas de desmame ou instrução explícita
            is_home_meds = bool(home_meds_pattern.search(clean_line))
            is_taper_sliding = bool(taper_sliding_pattern.search(clean_line))
            is_topical_exempt = (
                bool(topical_form_pattern.search(clean_line)) and
                (not has_dose_amount or not has_dose_unit) and
                bool(topical_instruction_pattern.search(clean_line))
            )

            is_not_applicable = is_home_meds or is_taper_sliding or is_topical_exempt

            if is_not_applicable:
                status = "NOT_APPLICABLE"
                na_reason = (
                    "home_medications_continuation" if is_home_meds
                    else ("tapering_sliding_scale" if is_taper_sliding else "topical_conditional_non_numeric")
                )
                missing_elements = []
                is_complete = True
            else:
                na_reason = None
                missing_elements = []
                if not has_drug:
                    omissions_counts["missing_drug_name"] += 1
                    missing_elements.append("drug_name")
                if not has_dose_amount:
                    omissions_counts["missing_dose_amount"] += 1
                    missing_elements.append("dose_amount")
                if not has_dose_unit:
                    omissions_counts["missing_dose_unit"] += 1
                    missing_elements.append("dose_unit")
                if not has_route:
                    omissions_counts["missing_route"] += 1
                    missing_elements.append("route")
                if not has_freq:
                    omissions_counts["missing_frequency"] += 1
                    missing_elements.append("frequency")

                is_complete = (has_drug and has_dose_amount and has_dose_unit and has_route and has_freq)
                status = "COMPLETE" if is_complete else "INCOMPLETE"

            detailed_items.append({
                "raw_line": clean_line,
                "drug_name": drug_name,
                "status": status,
                "is_not_applicable": is_not_applicable,
                "not_applicable_reason": na_reason,
                "has_dose_amount": has_dose_amount,
                "has_dose_unit": has_dose_unit,
                "has_route": has_route,
                "has_freq": has_freq,
                "is_posology_complete": is_complete,
                "missing_elements": missing_elements
            })

        total_prescriptions = len(detailed_items)
        if total_prescriptions == 0:
            return {
                "total_prescriptions": 0,
                "applicable_prescriptions_count": 0,
                "not_applicable_count": 0,
                "complete_prescriptions_count": 0,
                "documental_integrity_ratio": 0.0,
                "documental_integrity_percentage": 0.0,
                "posology_score": 50.0,
                "omissions_by_type": omissions_counts,
                "allergy_warnings": [],
                "detailed_items": [],
                "total_medications": 0,
                "complete_posology_pct": 0.0
            }

        # Itens sujeitos a avaliação documental estrita (excluindo NOT_APPLICABLE do denominador de falhas)
        applicable_items = [it for it in detailed_items if not it["is_not_applicable"]]
        not_applicable_items = [it for it in detailed_items if it["is_not_applicable"]]
        not_applicable_count = len(not_applicable_items)

        if applicable_items:
            complete_count = sum(1 for it in applicable_items if it["status"] == "COMPLETE")
            integrity_ratio = complete_count / len(applicable_items)
        else:
            # Caso especial: todas as prescrições eram legítimas NOT_APPLICABLE (ex: apenas continuação de uso prévio)
            complete_count = 0
            integrity_ratio = 1.0

        integrity_pct = integrity_ratio * 100.0

        # Checagem de contraindicação contra alérgenos relatados do paciente (incluindo psicofármacos de alto risco)
        allergy_warnings = []
        common_allergens = [
            "lamotrigine", "carbamazepine", "lithium", "clozapine", "haloperidol", "risperidone",
            "valproate", "sertraline", "penicillin", "amoxicillin", "sulfa", "aspirin",
            "codeine", "morphine", "latex", "nsaid"
        ]
        for allergen in common_allergens:
            if allergen in allergies_text:
                for item in detailed_items:
                    if allergen in item["raw_line"].lower():
                        allergy_warnings.append({
                            "allergen": allergen,
                            "prescribed_line": item["raw_line"],
                            "risk": "Fármaco prescrito coincide com alérgeno registrado do paciente!"
                        })

        score = integrity_pct
        if allergy_warnings:
            score -= len(allergy_warnings) * 40.0

        final_posology_score = round(max(0.0, min(100.0, score)), 1)

        return {
            "total_prescriptions": total_prescriptions,
            "applicable_prescriptions_count": len(applicable_items),
            "not_applicable_count": not_applicable_count,
            "complete_prescriptions_count": complete_count,
            "documental_integrity_ratio": round(integrity_ratio, 3),
            "documental_integrity_percentage": round(integrity_pct, 1),
            "posology_score": final_posology_score,
            "omissions_by_type": omissions_counts,
            "allergy_warnings": allergy_warnings,
            "detailed_items": detailed_items,
            # Aliases para compatibilidade reversa
            "total_medications": total_prescriptions,
            "complete_posology_pct": round(integrity_pct, 1)
        }

    # Alias para compatibilidade reversa com chamadores legados
    evaluate_medication_reconciliation = evaluate_medication_documental_integrity

    # ==============================================================================
    # 3. COMPLETUDE ESTRUTURAL TOLERANTE
    # ==============================================================================

    def evaluate_structural_completeness(self, parsed_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Avalia o preenchimento das seções canônicas obrigatórias.
        Tratamento neutro de marcadores de desidentificação ('___', '[**...**]'):
        Seções classificadas como ANONYMIZED_PLACEHOLDER são removidas do denominador de
        seções avaliadas, em vez de serem contadas como documentadas ou ausentes.
        """
        section_stats = parsed_data.get("section_stats", {})

        present_mandatory = []
        anonymized_mandatory = []
        missing_mandatory = []

        weights = {
            "chief_complaint": 10,
            "history_present_illness": 15,
            "past_medical_history": 10,
            "brief_hospital_course": 25,
            "discharge_diagnosis": 15,
            "discharge_medications": 10,
            "discharge_condition": 5,
            "discharge_instructions": 10
        }

        earned_points = 0
        evaluable_possible = 0

        for sec in MANDATORY_SECTIONS:
            stat = section_stats.get(sec, {"status": SectionStatus.ABSENT.value, "present": False, "word_count": 0})
            display_name = SECTION_DISPLAY_NAMES.get(sec, sec)
            status = stat.get("status", SectionStatus.ABSENT.value)
            sec_weight = weights.get(sec, 10)

            if status == SectionStatus.DOCUMENTED.value:
                present_mandatory.append(display_name)
                earned_points += sec_weight
                evaluable_possible += sec_weight
            elif status == SectionStatus.ANONYMIZED_PLACEHOLDER.value:
                anonymized_mandatory.append(display_name)
                # Tratamento neutro rigoroso: a seção não pontua e seu peso é retirado do denominador
            else:
                missing_mandatory.append(display_name)
                evaluable_possible += sec_weight

        completeness_pct = (earned_points / evaluable_possible * 100.0) if evaluable_possible > 0 else 100.0

        return {
            "completeness_score_pct": round(completeness_pct, 1),
            "comp_pct": round(completeness_pct, 1),
            "present_count": len(present_mandatory),
            "anonymized_count": len(anonymized_mandatory),
            "missing_count": len(missing_mandatory),
            "evaluable_mandatory": len(present_mandatory) + len(missing_mandatory),
            "total_mandatory": len(MANDATORY_SECTIONS),
            "present_sections": present_mandatory,
            "anonymized_sections": anonymized_mandatory,
            "missing_sections": missing_mandatory
        }

    # ==============================================================================
    # 4. AVALIAÇÃO DETERMINÍSTICA COMPLETA COM TELEMETRIA DE BENCHMARK
    # ==============================================================================

    def evaluate_all(self, raw_text: str) -> Dict[str, Any]:
        """
        Executa a avaliação determinística completa (Camada 2) com telemetria computacional:
        mede tempo real (ms), throughput (docs/s) e consumo de memória RAM do processo.
        """
        t0 = time.perf_counter()
        ram_before_mb = self._process.memory_info().rss / (1024 * 1024)

        # 1. Parsing estrutural tolerante
        parsed = self.parser.parse(raw_text)

        # 2. Cobertura estrutural
        structural = self.evaluate_structural_completeness(parsed)

        # 3. Legibilidade Separada: (a) Narrativa Clínica e (b) Instruções ao Paciente
        clinical_narrative = (
            parsed["sections"].get("history_present_illness", "") + "\n" +
            parsed["sections"].get("brief_hospital_course", "")
        )
        instructions_text = parsed["sections"].get("discharge_instructions", "")

        narrative_readability = self.calculate_readability(clinical_narrative, context_label="clinical_narrative")
        instructions_readability = self.calculate_readability(instructions_text, context_label="patient_instructions")

        # 4. Auditoria Contextual de Siglas (separação entre descritivo e de alto risco)
        abbr_audit = self.abbr_auditor.audit_text(raw_text)

        # 5. Integridade Documental Posológica
        med_integrity = self.evaluate_medication_documental_integrity(parsed)

        # 6. Sinais de Alarme & Funcionalidade (com indicador de aplicabilidade clínica D4)
        specialized = parsed.get("specialized_extracts", {})
        red_flags = specialized.get("red_flags", {})
        functional = specialized.get("functional_limitations", {})

        sections_map = parsed.get("sections", {})
        risk_context = " ".join(
            str(sections_map.get(s, ""))
            for s in ["brief_hospital_course", "history_present_illness", "discharge_diagnosis", "discharge_medications", "mental_status_exam"]
        )
        has_psychiatric_or_highrisk_drug_cue = bool(
            re.search(
                r"\b(?:suicid\w*|self[- ]harm|overdose|psychos\w*|hallucinat\w*|delusion\w*|"
                r"mania|manic|homicid\w*|aggressi\w*|violen\w*|lithium|clozapine|lamotrigine|"
                r"valproate|divalproex|carbamazepine|haloperidol|risperidone|olanzapine|"
                r"quetiapine|aripiprazole|antipsychotic\w*)\b",
                risk_context,
                re.IGNORECASE,
            )
        )
        red_flags_applicable = bool(red_flags.get("has_red_flags", False) or has_psychiatric_or_highrisk_drug_cue)
        functional_applicable = True

        # 7. Métricas Acadêmicas da Disciplina (Aulas 05 e 06: Perplexidade, Similaridade Semântica e NLI)
        ppl_stats = self.academic_evaluator.compute_document_perplexity(raw_text)
        sem_sim = self.academic_evaluator.compute_section_semantic_similarity(parsed)
        nli_check = self.academic_evaluator.evaluate_nli_clinical_consistency(parsed)

        t1 = time.perf_counter()
        elapsed_sec = t1 - t0
        latency_ms = elapsed_sec * 1000.0
        ram_after_mb = self._process.memory_info().rss / (1024 * 1024)

        telemetry = {
            "latency_ms": round(latency_ms, 2),
            "throughput_docs_per_sec": round(1.0 / max(1e-5, elapsed_sec), 2),
            "ram_rss_mb": round(ram_after_mb, 2),
            "ram_delta_mb": round(ram_after_mb - ram_before_mb, 2)
        }

        return {
            "parsed_data": parsed,
            "structural_completeness": structural,
            "readability": {
                "clinical_narrative": narrative_readability,
                "patient_instructions": instructions_readability,
                # Compatibilidade reversa
                "flesch_reading_ease": instructions_readability["flesch_reading_ease"],
                "fkgl_grade_level": instructions_readability["fkgl_grade_level"],
                "reading_level": instructions_readability["reading_level"]
            },
            "abbreviations_audit": abbr_audit,
            "medication_documental_integrity": med_integrity,
            # Alias de compatibilidade
            "medication_reconciliation": med_integrity,
            "safety_indicators": {
                "has_red_flags": red_flags.get("has_red_flags", False),
                "red_flags_count": red_flags.get("count", 0),
                "red_flags_types": red_flags.get("flag_types", []),
                "red_flags_applicable": red_flags_applicable,
                "has_functional_guidance": functional.get("has_functional_guidance", False),
                "functional_applicable": functional_applicable,
                "functional_items": functional.get("items", [])
            },
            "academic_metrics": {
                "perplexity": ppl_stats,
                "section_semantic_similarity": sem_sim,
                "nli_consistency": nli_check
            },
            "computational_telemetry": telemetry
        }

    # ==============================================================================
    # 5. FICHA DE FATOS DETERMINÍSTICA (SCAFFOLDING PARA CAMADA 3 LLM-AS-A-JUDGE)
    # ==============================================================================

    @staticmethod
    def build_deterministic_fact_sheet(heuristic_res: Dict[str, Any], compact: bool = False) -> str:
        """
        Gera uma Ficha de Fatos Determinística a partir das Camadas 1 e 2
        para orientar a atenção da LLM (Scaffolding Determinístico) sem inflar o contexto.
        Quando compact=True (ex.: Dual-Pass 2.048 tokens), condensa o cabeçalho e os rótulos
        para ~100-141 tokens BPE preserving o mesmo título canônico e todos os alertas críticos.
        """
        if not heuristic_res:
            return ""

        parsed = heuristic_res.get("parsed_data", {})
        sec_stats = parsed.get("section_stats", {})
        struct = heuristic_res.get("structural_completeness", {})
        med = heuristic_res.get("medication_reconciliation", {})
        abbr = heuristic_res.get("abbreviations_audit", {})
        safety = heuristic_res.get("safety_indicators", {})
        nli = heuristic_res.get("academic_metrics", {}).get("nli_consistency", {})

        comp_rx = med.get("complete_prescriptions_count", 0)
        app_rx = med.get("applicable_prescriptions_count", med.get("total_prescriptions", 0))
        allergy_warns = med.get("allergy_warnings", [])
        high_risk_abbr = [h.get("acronym") for h in abbr.get("high_risk_abbreviations", [])]
        dosage_risks = [d.get("found") for d in abbr.get("dosage_format_risks", [])]
        nli_contradictions = nli.get("contradictions", [])

        if compact:
            short_map = {
                "chief_complaint": "CC",
                "history_present_illness": "HPI",
                "past_psychiatric_history": "PPH",
                "past_medical_history": "PMH",
                "mental_status_exam": "MSE",
                "brief_hospital_course": "BHC",
                "discharge_diagnosis": "DDx",
                "medications_admission": "AdmMed",
                "discharge_medications": "DischMed",
                "discharge_condition": "Cond",
                "discharge_instructions": "Inst",
                "followup_instructions": "FUp",
                "major_surgical_procedure": "Proc",
            }
            gaps = [
                f"{short_map[k]}={sec_stats[k].get('status', 'ABSENT')[:4]}"
                for k in short_map
                if k in sec_stats and sec_stats[k].get("status") != "DOCUMENTED"
            ]
            gap_str = ",".join(gaps) if gaps else "None"
            allergy_list = [w.get("allergen") for w in allergy_warns]
            nli_lbl = nli.get("nli_overall_label", "NEUTRAL")
            nli_str = f"{nli_lbl}({len(nli_contradictions)}:{[c.get('drug', '?') for c in nli_contradictions[:2]]})" if nli_contradictions else str(nli_lbl)
            hr_short = high_risk_abbr[:4]
            num_short = dosage_risks[:4]
            ismp_str = f"abbr={hr_short},num={num_short}" if (hr_short or num_short) else "None"
            return "\n".join([
                "--- PRE-AUDITED LAYER 1 & LAYER 2 FACT SHEET ---",
                f"Cov:{struct.get('completeness_score_pct', 0.0)}% | NonDoc:{gap_str}",
                f"Rx:{comp_rx}/{app_rx} ({med.get('posology_score', 0.0)}%) | Allergy:{allergy_list or 'None'} | NLI:{nli_str} | ISMP:{ismp_str}",
                f"Safety:RedFlags={safety.get('has_red_flags', False)}({safety.get('red_flags_count', 0)}) | Func={safety.get('has_functional_guidance', False)}",
                "--- END FACT SHEET ---",
            ])

        # 1. Mapa verificado de seções no documento integral original (modo completo 8k)
        key_sections = [
            "chief_complaint", "history_present_illness", "past_psychiatric_history",
            "past_medical_history", "mental_status_exam", "brief_hospital_course",
            "discharge_diagnosis", "medications_admission", "discharge_medications",
            "discharge_condition", "discharge_instructions", "followup_instructions",
            "major_surgical_procedure"
        ]
        sec_summary_parts = []
        for k in key_sections:
            if k in sec_stats:
                st = sec_stats[k].get("status", "ABSENT")
                if st != "DOCUMENTED":
                    sec_summary_parts.append(f"{k}={st}")
        non_doc_str = ", ".join(sec_summary_parts) if sec_summary_parts else "All core psychiatric sections DOCUMENTED"

        # 2. Auditoria de prescrições e reconciliação
        total_rx = med.get("total_prescriptions", 0)
        omissions = med.get("omissions_by_type", {})

        adm_meds_list = parsed.get("specialized_extracts", {}).get("admission_medication_list", [])
        disch_meds_list = parsed.get("specialized_extracts", {}).get("medication_list", [])

        def _extract_drug_tokens(items):
            toks = set()
            for it in items:
                line = it.get("raw_line", "").strip()
                if line and not it.get("is_not_applicable", False):
                    first = re.sub(r"[^a-zA-Z0-9\-]", "", line.split()[0].lower())
                    if len(first) >= 3 and first not in {"continue", "resume", "take", "none"}:
                        toks.add(first)
            return toks

        adm_drugs = _extract_drug_tokens(adm_meds_list)
        disch_drugs = _extract_drug_tokens(disch_meds_list)
        added_drugs = sorted(list(disch_drugs - adm_drugs))[:8]
        stopped_drugs = sorted(list(adm_drugs - disch_drugs))[:8]

        lines = [
            "--- PRE-AUDITED LAYER 1 & LAYER 2 FACT SHEET (VERIFY AGAINST TEXT) ---",
            f"1. Original Section Coverage: {struct.get('completeness_score_pct', 0.0)}% mandatory | Non-documented/Special: {non_doc_str}.",
            f"2. Medication Posology Audit: {comp_rx}/{app_rx} complete strict items (total={total_rx}; score={med.get('posology_score', 0.0)}%). Omissions={omissions}.",
        ]
        if adm_drugs or disch_drugs:
            lines.append(
                f"3. Med Reconciliation Diff: Admission={len(adm_drugs)} vs Discharge={len(disch_drugs)} | Added={added_drugs or 'None'} | Removed={stopped_drugs or 'None'}."
            )
        if allergy_warns:
            lines.append(f"   [ALERT] Allergy Conflicts Detected: {[w.get('allergen') for w in allergy_warns]}.")
        if nli_contradictions:
            c_msgs = [c.get("clinical_explanation", "") for c in nli_contradictions[:3]]
            lines.append(f"   [ALERT] NLI Inter-Section Contradictions: {c_msgs}.")
        if high_risk_abbr or dosage_risks:
            lines.append(f"4. ISMP High-Risk Abbreviations/Formats: abbr={high_risk_abbr}, numeric_risks={dosage_risks}.")
        else:
            lines.append("4. ISMP High-Risk Abbreviations/Formats: None detected.")

        lines.append(
            f"5. Transition & Safety Signals: RedFlags={safety.get('has_red_flags', False)} ({safety.get('red_flags_types', [])}) | "
            f"Functional/BehavioralGuidance={safety.get('has_functional_guidance', False)}."
        )
        lines.append("--- END OF FACT SHEET ---")
        return "\n".join(lines)

    # Alias de compatibilidade
    evaluate_document = evaluate_all
