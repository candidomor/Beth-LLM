"""
pipeline/abbreviations_checker.py
Auditor Contextual de Siglas Clínicas e Abreviações Médicas (Camada 2).
Separa rigorosamente:
1. Densidade Geral de Abreviações Médicas Reconhecidas (métrica puramente descritiva, sem penalização)
2. Ocorrência de Abreviações de Alto Risco ("Do Not Use" List do ISMP e Joint Commission)
   avaliadas com expressões regulares sensíveis ao contexto posológico.
"""

import re
import csv
from pathlib import Path
from typing import Dict, Any, List, Set, Tuple
from .config import META_INVENTORY_CSV, DANGEROUS_ABBREVIATIONS

class ClinicalAbbreviationsAuditor:
    """Auditor contextual de abreviações e siglas clínicas hospitalares."""

    def __init__(self, meta_inventory_path: Path = META_INVENTORY_CSV, max_load: int = 120000):
        self.meta_inventory_path = Path(meta_inventory_path)
        self.max_load = max_load
        self._sf_dict: Dict[str, List[str]] = {}
        self._loaded = False
        
        # Padrão geral para identificar siglas no texto (2 a 6 letras maiúsculas)
        self.acronym_pattern = re.compile(r"\b([A-Z]{2,6}|[A-Z](?:\.[A-Z]){1,5}\.?)\b")
        
        # ==============================================================================
        # REGEX CONTEXTUAIS SENSÍVEIS PARA SIGLAS DE ALTO RISCO (ISMP / Joint Commission)
        # ==============================================================================
        
        # "U" ou "u" como unidade de dose (precedido de dígito, ex: "10 U", "5u" - não confunde com "Unit No:")
        self.unit_risk_pattern = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:U|u)\b(?!\s*(?:No|Number|#|Admission|Service))")
        
        # "IU" ou "iu" como International Unit (precedido de dígito, ex: "5000 IU")
        self.iu_risk_pattern = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:IU|iu)\b")
        
        # "QD", "Q.D.", "qd" (daily)
        self.qd_risk_pattern = re.compile(r"\b(?:Q\.?D\.?|qd)\b")
        
        # "QOD", "Q.O.D.", "qod" (every other day)
        self.qod_risk_pattern = re.compile(r"\b(?:Q\.?O\.?D\.?|qod)\b")
        
        # "MS" ou "M.S." em contexto posológico ou isolado (ambiguidade Morfina vs Sulfato de Magnésio)
        self.ms_risk_pattern = re.compile(r"\b(?:MS|M\.S\.)\b(?!\s*(?:Word|Access|Excel|Dept|Clinic|Center|Hospital|Dr|MD))")
        
        # "MSO4" (morfina)
        self.mso4_risk_pattern = re.compile(r"\bMSO4\b", re.IGNORECASE)
        
        # "MgSO4" (sulfato de magnésio)
        self.mgso4_risk_pattern = re.compile(r"\b(?:MgSO4|MGSO4)\b")
        
        # Notação numérica perigosa em dosagem:
        # Zero à direita proibido: "5.0 mg" (pode ser lido como 50 mg se o ponto falhar)
        self.trailing_zero_pattern = re.compile(r"\b(\d+\.0)\s*(?:mg|mcg|g|ml|units?|meq)\b", re.IGNORECASE)
        # Falta de zero à esquerda: ".5 mg" (pode ser lido como 5 mg se o ponto for ignorado)
        self.naked_decimal_pattern = re.compile(r"(?<=\s|\()(\.\d+)\s*(?:mg|mcg|g|ml|units?|meq)\b", re.IGNORECASE)

    def _ensure_loaded(self):
        """Carrega a base do Meta-Inventory sob demanda com controle de cache."""
        if self._loaded:
            return

        if self.meta_inventory_path.exists():
            try:
                with open(self.meta_inventory_path, "r", encoding="utf-8", errors="replace") as f:
                    reader = csv.DictReader(f, delimiter="|")
                    count = 0
                    for row in reader:
                        sf = row.get("SF", "").strip()
                        lf = row.get("LF", "").strip()
                        if sf:
                            sf_upper = sf.upper()
                            if sf_upper not in self._sf_dict:
                                self._sf_dict[sf_upper] = []
                            if lf and len(self._sf_dict[sf_upper]) < 5:
                                self._sf_dict[sf_upper].append(lf)
                            count += 1
                        if count >= self.max_load:
                            break
            except Exception as e:
                print(f"[Aviso] Falha ao carregar Metainventory: {e}")
        
        self._loaded = True

    def audit_text(self, text: str) -> Dict[str, Any]:
        """
        Audita o texto clínico separando expressamente a densidade descritiva geral
        das ocorrências de alto risco ('Do Not Use' List).
        """
        self._ensure_loaded()

        words = text.split()
        total_words = len(words)
        if total_words == 0:
            return {
                "high_risk_abbreviations": [],
                "high_risk_count": 0,
                "dosage_format_risks": [],
                "recognized_abbreviations_density": {
                    "total_recognized_acronyms": 0,
                    "unique_acronyms_count": 0,
                    "density_pct": 0.0,
                    "methodological_note": "A densidade geral de abreviações reconhecidas é estritamente descritiva e não penaliza o laudo."
                },
                "dimension_score": 100.0
            }

        # ==============================================================================
        # 1. CATEGORIA 1: OCORRÊNCIAS DE ALTO RISCO (ISMP / Joint Commission "Do Not Use")
        # ==============================================================================
        high_risk_findings = []

        # Detecção contextual de 'U' posológico
        for m in self.unit_risk_pattern.finditer(text):
            high_risk_findings.append({
                "acronym": "U",
                "matched_text": m.group(0),
                "risk_description": "Uso de 'U'/'u' para dosagem pode ser confundido com '0', '4' ou 'cc'. Deve-se escrever 'unit' ou 'unidade'.",
                "severity": "CRITICAL"
            })

        # Detecção contextual de 'IU' posológico
        for m in self.iu_risk_pattern.finditer(text):
            high_risk_findings.append({
                "acronym": "IU",
                "matched_text": m.group(0),
                "risk_description": "Uso de 'IU' para unidades internacionais pode ser confundido com 'IV' (intravenoso). Escrever 'International Units'.",
                "severity": "CRITICAL"
            })

        # Detecção de 'QD' / 'QOD'
        for m in self.qd_risk_pattern.finditer(text):
            high_risk_findings.append({
                "acronym": "QD",
                "matched_text": m.group(0),
                "risk_description": "'QD' pode ser confundido com 'QOD'. Escrever 'daily' ou 'todos os dias'.",
                "severity": "HIGH"
            })
        for m in self.qod_risk_pattern.finditer(text):
            high_risk_findings.append({
                "acronym": "QOD",
                "matched_text": m.group(0),
                "risk_description": "'QOD' pode ser confundido com 'QD'. Escrever 'every other day' ou 'dias alternados'.",
                "severity": "HIGH"
            })

        # Detecção de 'MS' / 'MSO4' / 'MgSO4'
        for m in self.mso4_risk_pattern.finditer(text):
            high_risk_findings.append({
                "acronym": "MSO4",
                "matched_text": m.group(0),
                "risk_description": "'MSO4' pode ser confundido com 'MgSO4'. Escrever 'morphine sulfate'.",
                "severity": "CRITICAL"
            })
        for m in self.mgso4_risk_pattern.finditer(text):
            high_risk_findings.append({
                "acronym": "MgSO4",
                "matched_text": m.group(0),
                "risk_description": "'MgSO4' pode ser confundido com sulfato de morfina. Escrever 'magnesium sulfate'.",
                "severity": "CRITICAL"
            })

        # Riscos de formato numérico de dosagem
        dosage_risks = []
        for tz in self.trailing_zero_pattern.findall(text):
            dosage_risks.append({
                "type": "Trailing Zero (Zero à direita proibido)",
                "found": tz,
                "risk_description": f"'{tz}' pode ser interpretado como overdose de 10x se a pontuação falhar. Escrever sem o zero à direita.",
                "severity": "HIGH"
            })
        for nd in self.naked_decimal_pattern.findall(text):
            dosage_risks.append({
                "type": "Naked Decimal (Falta de zero à esquerda)",
                "found": nd,
                "risk_description": f"'{nd}' deve ser antecedido por zero ('0{nd}') para evitar risco de sobredose de 10x.",
                "severity": "HIGH"
            })

        # ==============================================================================
        # 2. CATEGORIA 2: DENSIDADE GERAL DE ABREVIAÇÕES (Descritiva - Sem Penalização)
        # ==============================================================================
        matches = self.acronym_pattern.findall(text)
        found_acronyms = [m.replace(".", "").upper() for m in matches]
        
        stopwords_acronyms = {
            "THE", "AND", "FOR", "NOT", "WAS", "HAD", "ALL", "NEW", "HER", "HIS",
            "SHE", "ANY", "OUT", "DAY", "ARE", "HAS", "BUT", "CAN", "MIMIC", "NOTE"
        }
        filtered_acronyms = [a for a in found_acronyms if a not in stopwords_acronyms]
        unique_acronyms = set(filtered_acronyms)

        recognized_acronyms = []
        for acr in list(unique_acronyms)[:30]:
            if acr in self._sf_dict and self._sf_dict[acr]:
                recognized_acronyms.append({
                    "sf": acr,
                    "senses": self._sf_dict[acr][:3],
                    "count": filtered_acronyms.count(acr)
                })

        density_pct = (len(filtered_acronyms) / total_words) * 100.0 if total_words > 0 else 0.0

        # ==============================================================================
        # 3. SCORE DETERMINÍSTICO DE SEGURANÇA LINGUÍSTICA (Apenas Siglas Proibidas Penalizam)
        # ==============================================================================
        safety_score = 100.0
        safety_score -= len(high_risk_findings) * 15.0
        safety_score -= len(dosage_risks) * 10.0
        final_dim_score = max(0.0, min(100.0, safety_score))

        return {
            "high_risk_abbreviations": high_risk_findings,
            "high_risk_count": len(high_risk_findings),
            "dosage_format_risks": dosage_risks,
            "recognized_abbreviations_density": {
                "total_recognized_acronyms": len(filtered_acronyms),
                "unique_acronyms_count": len(unique_acronyms),
                "density_pct": round(density_pct, 2),
                "sample_acronyms_detected": recognized_acronyms,
                "methodological_note": "A densidade geral de abreviações reconhecidas é estritamente descritiva e não penaliza o laudo."
            },
            "dimension_score": round(final_dim_score, 1),
            # Compatibilidade reversa para módulos existentes
            "total_acronyms": len(filtered_acronyms),
            "density_pct": round(density_pct, 2),
            "dangerous_found": high_risk_findings,
            "sample_acronyms_detected": recognized_acronyms
        }
