"""
tests/test_parser_and_degradation.py
Testes unitários e de sensibilidade para a Etapa 0 e Camada 1.
Valida:
1. Classificação de seções (DOCUMENTED, ANONYMIZED_PLACEHOLDER, ABSENT)
2. Geração de Payload Enxuto para BioMistral (limite 2.048 tokens)
3. Amostragem estratificada e exportação de planilhas cegas para 2 médicos
4. Degradação sintética controlada (posologia, omissão crítica e siglas proibidas)
"""

import unittest
import sys
from pathlib import Path
import pandas as pd

# Garante que o diretório raiz esteja no sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import (
    DischargeSummaryParser,
    SectionStatus,
    HeuristicQualityEvaluator,
    ClinicalAbbreviationsAuditor,
    ClinicalDegradationEngine,
    StratifiedCorpusSampler,
    SYNTHETIC_DISCHARGE_NOTES,
    SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES
)

class TestParserAndDegradation(unittest.TestCase):

    def setUp(self):
        self.parser = DischargeSummaryParser()
        self.degrader = ClinicalDegradationEngine(seed=42)
        self.heuristics = HeuristicQualityEvaluator()
        self.abbr_auditor = ClinicalAbbreviationsAuditor()
        self.clean_sample_note = SYNTHETIC_DISCHARGE_NOTES[0]["text"]

    def test_section_status_classification(self):
        """Testa se o parser classifica corretamente DOCUMENTED, ANONYMIZED_PLACEHOLDER e ABSENT."""
        synthetic_note_with_anon = """Service: MEDICINE
Allergies: ___
Chief Complaint: Acute chest pain and diaphoresis.
History of Present Illness: 62yo male presenting with retrosternal pain.
Discharge Instructions: ___
"""
        parsed = self.parser.parse(synthetic_note_with_anon)
        stats = parsed["section_stats"]

        # Seção preenchida com texto clínico
        self.assertEqual(stats["chief_complaint"]["status"], SectionStatus.DOCUMENTED.value)
        self.assertTrue(stats["chief_complaint"]["present"])

        # Seções que contêm apenas marcadores de anonimização '___'
        self.assertEqual(stats["allergies"]["status"], SectionStatus.ANONYMIZED_PLACEHOLDER.value)
        self.assertEqual(stats["discharge_instructions"]["status"], SectionStatus.ANONYMIZED_PLACEHOLDER.value)
        self.assertTrue(stats["allergies"]["is_anonymized"])

        # Seção não existente no texto
        self.assertEqual(stats["discharge_diagnosis"]["status"], SectionStatus.ABSENT.value)
        self.assertFalse(stats["discharge_diagnosis"]["present"])

    def test_lean_payload_for_biomistral(self):
        """Testa se o payload enxuto respeita o limite estrito de 2.048 tokens do BioMistral."""
        parsed = self.parser.parse(self.clean_sample_note)
        payload = self.parser.build_lean_payload_for_llm(parsed, max_tokens=1800)

        self.assertIn("lean_sections", payload)
        self.assertIn("lean_formatted_text", payload)
        self.assertLessEqual(payload["estimated_tokens"], 2000)
        self.assertTrue(payload["fits_biomistral_2048"])
        self.assertIn("Chief Complaint", payload["lean_sections"])
        self.assertIn("Discharge Diagnosis", payload["lean_sections"])

    def test_posology_faults_degradation(self):
        """Testa se a degradação posológica remove frequências e injeta formatos proibidos (trailing zeros)."""
        degraded_text, logs = self.degrader.inject_posology_faults(self.clean_sample_note)

        self.assertGreater(len(logs), 0)
        # O laudo original continha "40 mg" ou "5 mg"; o degradador deve ter introduzido trailing zero ".0"
        self.assertTrue(".0 mg" in degraded_text or ".5 mg" in degraded_text or "DAILY" not in degraded_text)

        # Avaliar via Camada 2: o score de posologia DEVE cair
        orig_parsed = self.parser.parse(self.clean_sample_note)
        deg_parsed = self.parser.parse(degraded_text)

        orig_med = self.heuristics.evaluate_medication_reconciliation(orig_parsed)
        deg_med = self.heuristics.evaluate_medication_reconciliation(deg_parsed)

        # A completude posológica deve ser menor ou igual após a degradação
        self.assertLessEqual(deg_med["complete_posology_pct"], orig_med["complete_posology_pct"])

    def test_critical_omission_degradation(self):
        """Testa se a supressão do Brief Hospital Course é detectada e penaliza a completude estrutural."""
        degraded_text, logs = self.degrader.inject_critical_omissions(
            self.clean_sample_note,
            target_sections=["brief_hospital_course"]
        )

        self.assertIn("Brief Hospital Course suprimido", logs[0])

        orig_parsed = self.parser.parse(self.clean_sample_note)
        deg_parsed = self.parser.parse(degraded_text)

        orig_comp = self.heuristics.evaluate_structural_completeness(orig_parsed)
        deg_comp = self.heuristics.evaluate_structural_completeness(deg_parsed)

        # O score de completude estrutural DEVE cair após supressão da seção hospital course
        self.assertLess(deg_comp["completeness_score_pct"], orig_comp["completeness_score_pct"])

    def test_prohibited_abbreviations_degradation(self):
        """Testa se a injeção de siglas proibidas ('QD', 'MSO4') é identificada pelo auditor."""
        degraded_text, logs = self.degrader.inject_prohibited_abbreviations(self.clean_sample_note)

        self.assertGreater(len(logs), 0)
        audit_res = self.abbr_auditor.audit_text(degraded_text)

        dangerous_acronyms_found = [d["acronym"] for d in audit_res["dangerous_found"]]
        self.assertTrue(any(sig in dangerous_acronyms_found for sig in ["QD", "QOD", "MSO4", "U"]))

    def test_blind_physician_export(self):
        """Testa a geração de planilhas cegas para os 2 médicos avaliadores sem expor notas de IA."""
        sample_df = pd.DataFrame([
            {
                "note_id": n["synthetic_id"],
                "subject_id": "SUBJ-01",
                "hadm_id": "HADM-01",
                "service": n["service"],
                "word_count": len(n["text"].split()),
                "text": n["text"],
                "quality_quartile": "Q4_High"
            }
            for n in SYNTHETIC_DISCHARGE_NOTES
        ])

        sampler = StratifiedCorpusSampler()
        temp_out = Path("pipeline_output") / "test_blind_export"
        temp_out.mkdir(parents=True, exist_ok=True)

        p1_path, p2_path, guide_path = sampler.export_physician_blind_sheets(sample_df, output_dir=temp_out)

        self.assertTrue(p1_path.exists())
        self.assertTrue(p2_path.exists())
        self.assertTrue(guide_path.exists())

        # Verificar se as colunas estão cegas (sem notas de IA)
        df_p1 = pd.read_csv(p1_path, sep=";")
        self.assertIn("note_id", df_p1.columns)
        self.assertIn("D1_cobertura_estrutural_1a5", df_p1.columns)
        self.assertNotIn("cq_ds_index", df_p1.columns)
        self.assertNotIn("preliminary_quality_score", df_p1.columns)

    def test_semantic_contradiction_modality_d_and_layer2_bypass(self):
        """
        Testa a Nova Modalidade D: injeção de contradição semântica inter-seções.
        Comprova a quebra de circularidade: passa ilesa pela Camada 2 determinística
        (posologia 100% íntegra) e é capturada na Camada 3 (Juiz LLM).
        """
        deg_res = self.degrader.degrade_modality_d(self.clean_sample_note)
        deg_text = deg_res["degraded_text"]

        self.assertTrue(deg_res["has_semantic_contradiction"])
        self.assertGreater(len(deg_res["ground_truth_defects"]), 0)

        # Defeito mapeado especificamente para D2 (Consistência Clínica / Nexo Causal)
        d_defect = [d for d in deg_res["ground_truth_defects"] if d["modality"] == "D"][0]
        self.assertEqual(d_defect["target_dimension"], "d2_consistency_causality")
        self.assertTrue(d_defect["layer2_bypass"])

        # 1. Camada 2: Parser e Heurísticas Determinísticas
        deg_parsed = self.parser.parse(deg_text)
        deg_med = self.heuristics.evaluate_medication_reconciliation(deg_parsed)
        deg_abbr = self.abbr_auditor.audit_text(deg_text)

        # A posologia continua íntegra e sem siglas perigosas (Camada 2 intacta)
        self.assertEqual(deg_med["posology_score"], 100.0)
        self.assertEqual(len(deg_abbr["dangerous_found"]), 0)

        # 2. Camada 3: Juiz LLM (Modo Mock Calibrado com detector semântico)
        from pipeline import LLMClinicalJudge
        judge = LLMClinicalJudge(backend="mock")
        judge_res = judge.evaluate(deg_text)

        # O Juiz LLM deve identificar a quebra de consistência interna
        self.assertEqual(judge_res["checklist"]["free_of_internal_contradictions"], "NO")
        self.assertEqual(judge_res["scores"]["internal_consistency"], 1)
        self.assertEqual(judge_res["clinical_verdict"], "REJECT_UNSAFE")
        self.assertTrue(any(f["criterion"] == "internal_consistency" for f in judge_res["findings"]))

    def test_judge_defect_detection_metrics_calculation(self):
        """Testa o cálculo de Precisão, Recall e F1-Score do Juiz LLM com base no ground truth injetado."""
        from pipeline import LLMClinicalJudge
        judge = LLMClinicalJudge(backend="mock")

        # Gerar 2 casos degradados com Modalidade D e 2 casos limpos
        clean_note = self.clean_sample_note
        deg_res1 = self.degrader.degrade_modality_d(clean_note)
        deg_res2 = self.degrader.degrade_modality_d(clean_note)
        clean_res1 = {"ground_truth_defects": [], "has_semantic_contradiction": False, "perturbation_count": 0}
        clean_res2 = {"ground_truth_defects": [], "has_semantic_contradiction": False, "perturbation_count": 0}

        gt_records = [deg_res1, deg_res2, clean_res1, clean_res2]

        judge_evals = [
            judge.evaluate(deg_res1["degraded_text"]),
            judge.evaluate(deg_res2["degraded_text"]),
            judge.evaluate(clean_note),
            judge.evaluate(clean_note)
        ]

        metrics = ClinicalDegradationEngine.calculate_judge_defect_detection_metrics(
            ground_truth_records=gt_records,
            judge_evaluations=judge_evals,
            target_modality="inject_semantic_contradiction"
        )

        self.assertEqual(metrics["total_documents"], 4)
        self.assertEqual(metrics["true_positives"], 2)
        self.assertEqual(metrics["false_positives"], 0)
        self.assertEqual(metrics["true_negatives"], 2)
        self.assertEqual(metrics["false_negatives"], 0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_sampling_funnel_and_e1_e4_strata_and_ipw(self):
        """
        Testa o filtro de note_type == 'DS', o dicionário de auditoria do funil
        (corpus_funnel_stats), a renomeação E1..E4 e os pesos de reponderação IPW.
        """
        sampler = StratifiedCorpusSampler()
        df_sample = sampler.sample_experimental_corpus(n_llm=8, min_words=150, candidate_pool_size=40)

        # 1. Auditoria do funil de seleção
        stats = sampler.corpus_funnel_stats
        self.assertIn("total_raw", stats)
        self.assertIn("removed_by_note_type", stats)
        self.assertIn("removed_by_length", stats)
        self.assertIn("total_eligible", stats)
        self.assertIn("word_count_median", stats)
        self.assertIn("word_count_iqr", stats)
        self.assertGreater(stats["total_eligible"], 0)

        # 2. Estratos preliminares renomeados E1..E4 (sem colisão com quartis Q1..Q4 da Camada 4)
        self.assertIn("preliminary_stratum", df_sample.columns)
        unique_strata = [str(s) for s in df_sample["preliminary_stratum"].unique()]
        self.assertTrue(any(s.startswith("E") for s in unique_strata))

        # 3. Proporção populacional dos estratos e pesos IPW
        self.assertGreater(len(sampler.stratum_population_weights), 0)
        self.assertIn("stratum_population_weight", df_sample.columns)
        self.assertIn("ipw_weight", df_sample.columns)
        self.assertTrue((df_sample["ipw_weight"] > 0).all())

    def test_bhc_with_internal_psychiatric_subheadings_not_truncated(self):
        """Testa que subtítulos internos (# Legal Status:, # Psychiatric Course:, Safety:) e ___rief não truncam o BHC."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        parsed = self.parser.parse(psych_note)
        bhc = parsed["sections"]["brief_hospital_course"]
        self.assertIn("# Legal Status:", bhc)
        self.assertIn("# Psychiatric Course:", bhc)
        self.assertIn("# Medical:", bhc)
        self.assertIn("contracted for safety", bhc)
        self.assertTrue(parsed["section_stats"]["mental_status_exam"]["present"])

        # Testa também artefato real ___rief Hospital Course:
        artifact_note = psych_note.replace("Brief Hospital Course:", "___rief Hospital Course:")
        parsed_art = self.parser.parse(artifact_note)
        self.assertTrue(parsed_art["section_stats"]["brief_hospital_course"]["present"])
        self.assertIn("# Psychiatric Course:", parsed_art["sections"]["brief_hospital_course"])

    def test_documented_negative_classified_as_not_applicable(self):
        """Testa que negativas documentadas em seções opcionais ('Major Surgical or Invasive Procedure: None.') viram NOT_APPLICABLE."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        parsed = self.parser.parse(psych_note)
        proc_stat = parsed["section_stats"]["major_surgical_procedure"]
        self.assertEqual(proc_stat["status"], SectionStatus.NOT_APPLICABLE.value)
        self.assertTrue(proc_stat["is_not_applicable"])

    def test_multiline_medication_consolidation(self):
        """Testa consolidação de prescrição multi-linha ('1. Lamotrigine... \\n Sig: ... \\n Disp:...') em 1 item completo."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        parsed = self.parser.parse(psych_note)
        med_res = self.heuristics.evaluate_medication_documental_integrity(parsed)
        self.assertEqual(med_res["total_prescriptions"], 3)
        self.assertEqual(med_res["complete_prescriptions_count"], 3)
        self.assertEqual(med_res["posology_score"], 100.0)

    def test_psychiatric_red_flags_and_functional_guidance_and_modality_d(self):
        """Testa red flags psiquiátricos (988, suicídio, SJS), limitações funcionais e Modalidade D psicofarmacológica."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        h_res = self.heuristics.evaluate_all(psych_note)
        self.assertTrue(h_res["safety_indicators"]["has_red_flags"])
        self.assertTrue(h_res["safety_indicators"]["has_functional_guidance"])

        deg_d = self.degrader.degrade_modality_d(psych_note)
        self.assertTrue(deg_d["has_semantic_contradiction"])
        d_defect = [d for d in deg_d["ground_truth_defects"] if d["modality"] == "D"][0]
        self.assertEqual(d_defect["drug_name"], "Lamotrigine")
        self.assertIn("Stevens-Johnson", d_defect["adverse_event"])

        payload_check = ClinicalDegradationEngine.verify_degradation_present_in_payload(deg_d, deg_d["degraded_text"])
        self.assertTrue(payload_check["all_defects_preserved_in_payload"])

    def test_anonymized_followup_instructions_annotated_for_llm(self):
        """Testa que Followup Instructions: ___ recebe anotação HIPAA explícita nos payloads e no prompt da LLM."""
        from pipeline import SYSTEM_PROMPT
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        note_with_anon_fu = psych_note.replace(
            "Followup Instructions: Follow up with Dr. Patel at Outpatient Psychiatry Clinic in 5 days (appointment confirmed).",
            "Followup Instructions:\n___"
        )
        parsed = self.parser.parse(note_with_anon_fu)
        self.assertEqual(parsed["section_stats"]["followup_instructions"]["status"], SectionStatus.ANONYMIZED_PLACEHOLDER.value)

        lean = self.parser.build_lean_payload_for_llm(parsed, max_tokens=6000)
        self.assertIn("[HIPAA DE-IDENTIFIED BY PHYSIONET — DO NOT PENALIZE AS MISSING]", lean["lean_formatted_text"])

        dual = self.parser.build_dual_pass_payloads_for_llm(parsed)
        self.assertIn("[HIPAA DE-IDENTIFIED BY PHYSIONET — DO NOT PENALIZE AS MISSING]", dual["pass_2_medication_and_transition"]["formatted_text"])

        self.assertIn("Followup Instructions", SYSTEM_PROMPT)
        self.assertIn("MUST NEVER be penalized", SYSTEM_PROMPT)

    def test_nontrivial_modality_d_subtypes_bypass_layer2(self):
        """Testa que os 3 subtipos não-triviais para regex (paráfrase, contradição de dose e siglas não-ISMP) bypassam a Camada 2."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        for mode in ["paraphrased_contradiction", "dose_contradiction", "ambiguous_nonstandard_abbr"]:
            deg = self.degrader.degrade(psych_note, mode=mode, severity_rate=0.15)
            h_res = self.heuristics.evaluate_document(deg["degraded_text"])
            self.assertEqual(h_res["academic_metrics"]["nli_consistency"]["nli_overall_label"], "ENTAILMENT", msg=mode)
            self.assertEqual(h_res["medication_reconciliation"]["posology_score"], 100.0, msg=mode)
            self.assertEqual(h_res["abbreviations_audit"]["dimension_score"], 100.0, msg=mode)
            self.assertTrue(deg["has_regex_nontrivial_defect"], msg=mode)
            pres = ClinicalDegradationEngine.verify_degradation_present_in_payload(deg, deg["degraded_text"])
            self.assertTrue(pres["all_defects_preserved_in_payload"], msg=mode)

    def test_dose_response_scaling_and_neutral_verbosity_padding(self):
        """Testa escalonamento 5%/15%/30% nas modalidades e padding neutro preservando a Camada 2."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        d_5 = self.degrader.degrade(psych_note, mode="omit_sections", severity_rate=0.05)
        d_30 = self.degrader.degrade(psych_note, mode="omit_sections", severity_rate=0.30)
        self.assertGreater(len(d_30["ground_truth_defects"]), len(d_5["ground_truth_defects"]))

        pad = self.degrader.inject_neutral_verbosity_padding(psych_note, target_added_words=300)
        self.assertGreaterEqual(pad["added_words"], 250)
        h_orig = self.heuristics.evaluate_document(psych_note)
        h_pad = self.heuristics.evaluate_document(pad["padded_text"])
        self.assertEqual(h_orig["medication_reconciliation"]["posology_score"], h_pad["medication_reconciliation"]["posology_score"])
        self.assertEqual(h_orig["abbreviations_audit"]["dimension_score"], h_pad["abbreviations_audit"]["dimension_score"])
        self.assertEqual(h_orig["structural_completeness"]["completeness_score_pct"], h_pad["structural_completeness"]["completeness_score_pct"])

if __name__ == "__main__":
    unittest.main()
