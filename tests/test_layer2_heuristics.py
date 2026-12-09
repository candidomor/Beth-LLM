"""
tests/test_layer2_heuristics.py
Testes unitários rigorosos para a Camada 2 (Métricas Determinísticas e Heurísticas Calibradas).
Valida:
1. Normalização de tokens '___' e remoção de grades tabulares de exames laboratoriais no Flesch
2. Cálculo separado da legibilidade para narrativa clínica e instruções ao paciente
3. Auditoria contextual de siglas ("Do Not Use" vs densidade geral descritiva)
4. Integridade Documental Posológica (os 5 elementos estruturais de prescrição e contagem de omissões)
5. Telemetria computacional (ms/laudo, doc/s e RAM via psutil)
"""

import unittest
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import (
    HeuristicQualityEvaluator,
    ClinicalAbbreviationsAuditor,
    DischargeSummaryParser
)

class TestLayer2Heuristics(unittest.TestCase):

    def setUp(self):
        self.evaluator = HeuristicQualityEvaluator()
        self.abbr_auditor = ClinicalAbbreviationsAuditor()
        self.parser = DischargeSummaryParser()

    def test_deidentification_and_tabular_labs_cleaning(self):
        """Testa se marcadores de anonimização '___' são normalizados e linhas tabulares de laboratório removidas."""
        text_with_labs = """The patient was admitted with shortness of breath.
Name: ___ Unit No: ___
Admission Date: ___ Discharge Date: ___
LABORATORY DATA ON ADMISSION:
WBC-10.2 RBC-4.1 Hgb-12.0 Plt-250
Na: 138 K: 4.2 Cl: 101 HCO3: 24 BUN: 18 Cr: 1.1 Glu: 110
The patient responded favorably to intravenous diuresis."""

        cleaned = self.evaluator.clean_text_for_readability(text_with_labs)
        
        # '___' deve ter sido substituído por substantivo neutro ('patient')
        self.assertNotIn("___", cleaned)
        self.assertIn("patient", cleaned)

        # As linhas puramente tabulares de laboratório devem ter sido expurgadas
        self.assertNotIn("WBC-10.2", cleaned)
        self.assertNotIn("Na: 138", cleaned)

        # O texto narrativo legítimo deve ser preservado
        self.assertIn("shortness of breath", cleaned)
        self.assertIn("responded favorably", cleaned)

    def test_separate_readability_metrics(self):
        """Testa se a legibilidade é calculada separadamente para narrativa clínica e instruções ao paciente."""
        sample_doc = """Service: MEDICINE
History of Present Illness: 70yo male with ischemic cardiomyopathy who presented with acute pulmonary edema.
Brief Hospital Course: Diuresed with intravenous furosemide. Improved clinically and was transitioned to oral medications.
Discharge Instructions: Please take your medications every day in the morning. Eat low salt meals and do not lift heavy objects. Call the clinic immediately if you feel short of breath."""

        res = self.evaluator.evaluate_all(sample_doc)
        readability = res["readability"]

        self.assertIn("clinical_narrative", readability)
        self.assertIn("patient_instructions", readability)
        self.assertIn("methodological_note", readability["clinical_narrative"])

        # As instruções ao paciente devem ter texto mais simples que a narrativa clínica
        self.assertGreater(readability["patient_instructions"]["flesch_reading_ease"], 0)
        self.assertGreater(readability["clinical_narrative"]["fkgl_grade_level"], 0)
        self.assertIn("Complexo", readability["clinical_narrative"]["reading_level"])

    def test_contextual_abbreviations_audit(self):
        """Testa a diferenciação contextual de 'U' posológico vs 'Unit No:' de cabeçalho."""
        # 1. 'Unit No:' não deve disparar erro de sigla proibida
        header_text = "Name: ___ Unit No: 12345 Service: MEDICINE"
        audit_header = self.abbr_auditor.audit_text(header_text)
        high_risk_acronyms_header = [h["acronym"] for h in audit_header["high_risk_abbreviations"]]
        self.assertNotIn("U", high_risk_acronyms_header)

        # 2. '10 U' em prescrição DEVE disparar alerta de alto risco
        prescription_with_u = "1. Regular Insulin 10 U SC with meals\n2. Furosemide 40 mg PO QD"
        audit_rx = self.abbr_auditor.audit_text(prescription_with_u)
        high_risk_acronyms_rx = [h["acronym"] for h in audit_rx["high_risk_abbreviations"]]
        
        self.assertIn("U", high_risk_acronyms_rx)
        self.assertIn("QD", high_risk_acronyms_rx)

        # 3. A densidade geral de abreviações reconhecidas deve ser calculada e conter a nota descritiva
        self.assertIn("recognized_abbreviations_density", audit_rx)
        self.assertIn("methodological_note", audit_rx["recognized_abbreviations_density"])

    def test_medication_documental_integrity(self):
        """Testa a avaliação estrutural dos 5 elementos da prescrição e contagem de omissões."""
        sample_meds_text = """Service: MEDICINE
Discharge Medications:
1. Furosemide 40 mg PO DAILY
2. Lisinopril 10 mg
3. Aspirin PO DAILY
4. Metoprolol Tartrate 25 mg PO BID"""

        parsed = self.parser.parse(sample_meds_text)
        integrity_res = self.evaluator.evaluate_medication_documental_integrity(parsed)

        self.assertEqual(integrity_res["total_prescriptions"], 4)
        # Furosemide e Metoprolol possuem os 5 elementos (nome, dose, unidade, via, freq)
        self.assertEqual(integrity_res["complete_prescriptions_count"], 2)
        self.assertEqual(integrity_res["documental_integrity_ratio"], 0.5)
        self.assertEqual(integrity_res["documental_integrity_percentage"], 50.0)

        # Omissões registradas: Lisinopril não tem via nem frequência; Aspirin não tem dose numérica nem unidade
        omissions = integrity_res["omissions_by_type"]
        self.assertGreater(omissions["missing_route"], 0)
        self.assertGreater(omissions["missing_frequency"], 0)
        self.assertGreater(omissions["missing_dose_amount"], 0)

    def test_telemetry_benchmark_collection(self):
        """Testa se a telemetria computacional (ms, doc/s, RAM) é coletada com psutil."""
        sample_doc = "Service: MEDICINE\nChief Complaint: Cough\nDischarge Instructions: Rest at home."
        res = self.evaluator.evaluate_all(sample_doc)

        self.assertIn("computational_telemetry", res)
        telemetry = res["computational_telemetry"]
        
        self.assertIn("latency_ms", telemetry)
        self.assertIn("throughput_docs_per_sec", telemetry)
        self.assertIn("ram_rss_mb", telemetry)
        self.assertGreater(telemetry["latency_ms"], 0.0)
        self.assertGreater(telemetry["ram_rss_mb"], 0.0)

    def test_anonymized_placeholder_neutral_denominator(self):
        """
        Testa o tratamento neutro de marcadores '___' (ANONYMIZED_PLACEHOLDER).
        A seção desidentificada é retirada do denominador de seções avaliadas,
        atingindo 100% de completude das seções avaliáveis sem penalizar nem bonificar falsamente.
        """
        # Laudo com 7 seções documentadas e 'discharge_condition' com marcador '___'
        text_with_placeholder = """Service: MEDICINE
Chief Complaint: Chest pain.
History of Present Illness: 55yo male with retrosternal pain.
Past Medical History: Hypertension, Dyslipidemia.
Brief Hospital Course: Patient underwent cardiac catheterization and stent placement.
Discharge Diagnosis: Non-ST elevation myocardial infarction.
Discharge Medications:
1. Aspirin 81 mg PO DAILY
2. Atorvastatin 80 mg PO DAILY
Discharge Condition: ___
Discharge Instructions: Take medications as prescribed and call clinic if pain recurs.
"""
        parsed = self.parser.parse(text_with_placeholder)
        comp = self.evaluator.evaluate_structural_completeness(parsed)

        self.assertEqual(comp["anonymized_count"], 1)
        # Como discharge_condition é ANONYMIZED_PLACEHOLDER, ela é excluída do denominador.
        # Todas as demais seções canônicas estão DOCUMENTED, logo o score deve ser 100.0%
        self.assertEqual(comp["completeness_score_pct"], 100.0)
        self.assertEqual(comp["evaluable_mandatory"], 7)

        # Se 'discharge_condition' estivesse ausente (ABSENT), a nota seria penalizada (< 100%)
        text_missing_condition = text_with_placeholder.replace("Discharge Condition: ___\n", "")
        parsed_missing = self.parser.parse(text_missing_condition)
        comp_missing = self.evaluator.evaluate_structural_completeness(parsed_missing)

        self.assertEqual(comp_missing["missing_count"], 1)
        self.assertLess(comp_missing["completeness_score_pct"], 100.0)

    def test_not_applicable_posology_exceptions(self):
        """
        Testa a introdução do estado NOT_APPLICABLE para prescrições condicionais legítimas:
        1. 'continue home medications as prescribed'
        2. Esquemas de desmame ou escala móvel de insulina
        3. Fármacos tópicos sem dose numérica estrita com instrução de aplicação
        Garante que não haja penalização por falsos positivos.
        """
        meds_text = """Service: MEDICINE
Discharge Medications:
1. Continue home medications as prescribed
2. Regular Insulin sliding scale per protocol with meals
3. Hydrocortisone cream 1% topical apply to affected area twice daily as needed
4. Metoprolol Tartrate 25 mg PO BID
"""
        parsed = self.parser.parse(meds_text)
        integrity_res = self.evaluator.evaluate_medication_documental_integrity(parsed)

        self.assertEqual(integrity_res["total_prescriptions"], 4)
        self.assertEqual(integrity_res["not_applicable_count"], 3)
        self.assertEqual(integrity_res["applicable_prescriptions_count"], 1)
        # Metoprolol é a única prescrição estrita aplicável e está 100% completa
        self.assertEqual(integrity_res["complete_prescriptions_count"], 1)
        self.assertEqual(integrity_res["documental_integrity_ratio"], 1.0)
        self.assertEqual(integrity_res["documental_integrity_percentage"], 100.0)
        self.assertEqual(integrity_res["posology_score"], 100.0)

        # Omissões devem ser zero (nenhum falso positivo computado)
        omissions = integrity_res["omissions_by_type"]
        self.assertEqual(omissions["missing_dose_amount"], 0)
        self.assertEqual(omissions["missing_route"], 0)
        self.assertEqual(omissions["missing_frequency"], 0)

        # Detalhes de status de cada item
        items = integrity_res["detailed_items"]
        self.assertEqual(items[0]["status"], "NOT_APPLICABLE")
        self.assertEqual(items[0]["not_applicable_reason"], "home_medications_continuation")
        self.assertEqual(items[1]["status"], "NOT_APPLICABLE")
        self.assertEqual(items[1]["not_applicable_reason"], "tapering_sliding_scale")
        self.assertEqual(items[2]["status"], "NOT_APPLICABLE")
        self.assertEqual(items[2]["not_applicable_reason"], "topical_conditional_non_numeric")
        self.assertEqual(items[3]["status"], "COMPLETE")

if __name__ == "__main__":
    unittest.main()
