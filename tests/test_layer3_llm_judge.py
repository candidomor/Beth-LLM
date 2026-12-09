"""
tests/test_layer3_llm_judge.py
Testes unitários rigorosos para a Camada 3 (LLM-as-a-Judge Especializado).
Valida:
1. Checklist estruturado nas 6 dimensões documentais (PDQI-9 / CareTransition-Audit)
2. Auditoria de alucinação de evidência literal (grounding verification)
3. Alimentação por payload segmentado (controle de orçamento <= 1.500 tokens para BioMistral)
4. Persistência incremental e checkpointing em .jsonl
5. Reparador determinístico de JSON
"""

import unittest
import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline import (
    LLMClinicalJudge,
    HeuristicQualityEvaluator,
    SYSTEM_PROMPT,
    SYNTHETIC_DISCHARGE_NOTES,
    SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES
)

class TestLayer3LLMJudge(unittest.TestCase):

    def setUp(self):
        self.temp_checkpoint_dir = Path("pipeline_output") / "test_checkpoints"
        self.temp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.judge = LLMClinicalJudge(
            backend="mock",
            model_key="biomistral_7b",
            input_representation="segmented_payload",
            checkpoint_dir=self.temp_checkpoint_dir
        )
        self.sample_text = SYNTHETIC_DISCHARGE_NOTES[0]["text"]

    def test_checklist_and_dimensions_in_system_prompt(self):
        """Testa se o prompt sistema contém as 6 dimensões PDQI-9 e exigência de evidência literal."""
        self.assertIn("completeness", SYSTEM_PROMPT)
        self.assertIn("internal_consistency", SYSTEM_PROMPT)
        self.assertIn("clinical_coherence", SYSTEM_PROMPT)
        self.assertIn("medication_and_safety", SYSTEM_PROMPT)
        self.assertIn("functional_and_followup_clarity", SYSTEM_PROMPT)
        self.assertIn("organization_and_clarity", SYSTEM_PROMPT)
        self.assertIn("evidence", SYSTEM_PROMPT)
        self.assertIn("checklist", SYSTEM_PROMPT)

    def test_biomistral_payload_budget_control(self):
        """Testa se o format_prompt controla o orçamento para não estourar a janela de 2.048 tokens."""
        prompt, evaluated_text = self.judge.format_prompt(self.sample_text, max_tokens=1500)
        word_count = len(evaluated_text.split())
        estimated_tokens = int(word_count * 1.33)

        self.assertLessEqual(estimated_tokens, 1500)
        self.assertIn("CHIEF COMPLAINT", evaluated_text)
        self.assertIn("DISCHARGE DIAGNOSIS", evaluated_text)

    def test_evidence_grounding_audit(self):
        """Testa a auditoria de evidências literais para detectar alucinação do modelo avaliador."""
        # 1. Finding com evidência real existente no texto
        grounded_finding = {
            "criterion": "medication_and_safety",
            "severity": "MINOR",
            "evidence": "Furosemide 40 mg PO DAILY",
            "explanation": "Prescrição com posologia documentada."
        }
        # 2. Finding com evidência alucinada (não existente no sumário)
        hallucinated_finding = {
            "criterion": "clinical_coherence",
            "severity": "CRITICAL",
            "evidence": "Patient underwent emergency craniotomy for subdural hematoma",
            "explanation": "Alucinação: paciente nunca fez craniotomia."
        }

        findings = [grounded_finding, hallucinated_finding]
        verified, stats = self.judge.verify_evidence_grounding(findings, self.sample_text)

        self.assertEqual(stats["total_findings"], 2)
        self.assertEqual(stats["grounded_findings_count"], 1)
        self.assertEqual(stats["unsupported_findings_count"], 1)
        self.assertTrue(verified[0]["evidence_grounded"])
        self.assertFalse(verified[1]["evidence_grounded"])

    def test_deterministic_json_repairer(self):
        """Testa a recuperação robusta de JSONs envolvidos em markdown ou com vírgulas trailing."""
        markdown_json = """Aqui está a minha avaliação clínica:
```json
{
  "scores": {
    "completeness": 5,
    "clinical_coherence": 4,
  },
  "clinical_verdict": "APPROVE_SAFE",
}
```
Espero ter ajudado."""

        parsed, is_valid = self.judge._repair_and_parse_json(markdown_json)
        self.assertIn("scores", parsed)
        self.assertEqual(parsed["scores"]["completeness"], 5)
        self.assertEqual(parsed["clinical_verdict"], "APPROVE_SAFE")
        self.assertEqual(is_valid, "repaired")
        self.assertTrue(is_valid.is_repaired)

    def test_incremental_checkpointing(self):
        """Testa o salvamento e recuperação incremental em .jsonl para tolerância a falhas no Colab."""
        test_note_id = "TEST-NOTE-CHECKPOINT-999"
        eval_result = self.judge.evaluate(self.sample_text, note_id=test_note_id)

        self.assertIn("checklist", eval_result)
        self.assertIn("evidence_grounding_audit", eval_result)
        self.assertIn("telemetry", eval_result)

        # Verificar se o checkpoint foi gravado em disco
        processed_ids = self.judge.load_processed_checkpoint_ids()
        self.assertIn(test_note_id, processed_ids)

    def test_derived_scores_from_checklist_mathematical_derivation(self):
        """
        Testa a derivação matemática das notas Likert (1.0 a 5.0) a partir do checklist objetivo,
        reduzindo o ruído holístico e preservando raw_likert_scores para ablação.
        """
        # 1. Checklist perfeito: todas as respostas "YES" devem gerar nota máxima 5.0
        perfect_checklist = {
            "core_sections_documented": "YES",
            "discharge_diagnosis_specific": "YES",
            "free_of_internal_contradictions": "YES",
            "interventions_align_with_diagnoses": "YES",
            "medications_posology_complete": "YES",
            "no_known_allergen_prescribed": "YES",
            "functional_restrictions_explicit": "YES",
            "red_flags_and_followup_clear": "YES",
            "concise_and_well_organized": "YES"
        }
        derived_perfect = self.judge.compute_derived_scores_from_checklist(perfect_checklist)
        for dim, score in derived_perfect.items():
            self.assertEqual(score, 5.0, f"Dimensão {dim} deveria ser 5.0")

        # 2. Checklist com "PARTIAL": nota deve ser exatamente 3.0 (1.0 + 4.0 * 0.5)
        partial_checklist = {k: "PARTIAL" for k in perfect_checklist}
        derived_partial = self.judge.compute_derived_scores_from_checklist(partial_checklist)
        for dim, score in derived_partial.items():
            self.assertEqual(score, 3.0, f"Dimensão {dim} deveria ser 3.0")

        # 3. Checklist com "NO": nota deve ser exatamente 1.0 (1.0 + 4.0 * 0.0)
        no_checklist = {k: "NO" for k in perfect_checklist}
        derived_no = self.judge.compute_derived_scores_from_checklist(no_checklist)
        for dim, score in derived_no.items():
            self.assertEqual(score, 1.0, f"Dimensão {dim} deveria ser 1.0")

        # 4. Tratamento neutro de NOT_APPLICABLE: ignorado no denominador
        # Ex: no_known_allergen_prescribed é NOT_APPLICABLE; medications_posology_complete é YES
        na_checklist = dict(perfect_checklist)
        na_checklist["no_known_allergen_prescribed"] = "NOT_APPLICABLE"
        derived_na = self.judge.compute_derived_scores_from_checklist(na_checklist)
        self.assertEqual(derived_na["medication_and_safety"], 5.0)

        # 5. Por padrão, os 9 itens atuam como scaffolding pré-Likert e indicadores diagnósticos
        # preservando os escores Likert originais (1-5); use_checklist_derived_scores=True habilita derivação direta.
        eval_res = self.judge.evaluate(self.sample_text)
        self.assertIn("raw_likert_scores", eval_res)
        self.assertIn("checklist_derived_scores", eval_res)
        self.assertIn("scores", eval_res)
        self.assertEqual(eval_res["scores"], eval_res["raw_likert_scores"])

        derived_judge = LLMClinicalJudge(
            backend="mock",
            model_key="biomistral_7b",
            input_representation="segmented_payload",
            checkpoint_dir=self.temp_checkpoint_dir,
            use_checklist_derived_scores=True,
        )
        derived_res = derived_judge.evaluate(self.sample_text)
        self.assertEqual(derived_res["scores"], derived_res["checklist_derived_scores"])

    def test_fuzzy_grounding_normalization_and_ellipses(self):
        """
        Testa a auditoria de ancoragem literal com normalização fuzzy, suporte a reticências
        e correspondência contínua aproximada (SequenceMatcher ratio >= 0.85).
        """
        source_doc = """Service: MEDICINE
Chief Complaint: Acute retrosternal chest pain.
Brief Hospital Course: Patient was promptly admitted and treated with intravenous furosemide 40 mg daily.
Discharge Medications:
1. Furosemide 40 mg PO DAILY
Discharge Instructions: Please call clinic immediately if shortness of breath worsens.
"""
        # A. Citação com pontuação e espaços múltiplos (normalização)
        finding_norm = {
            "criterion": "medication_and_safety",
            "severity": "MINOR",
            "evidence": "treated with intravenous furosemide 40 mg daily.",
            "explanation": "Citação com pontuação extra."
        }
        # B. Citação fragmentada por reticências
        finding_ellipses = {
            "criterion": "completeness",
            "severity": "MINOR",
            "evidence": "treated with intravenous... 40 mg daily",
            "explanation": "Citação com elipse."
        }
        # C. Citação aproximada via SequenceMatcher (com pequena variação morfológica)
        finding_fuzzy = {
            "criterion": "instructions",
            "severity": "MINOR",
            "evidence": "Please call clinic immediately if shortness of breath worsen",
            "explanation": "Similaridade aproximada >= 0.85."
        }
        # D. Citação totalmente fabricada
        finding_fabricated = {
            "criterion": "clinical_coherence",
            "severity": "CRITICAL",
            "evidence": "Patient underwent emergency exploratory laparotomy for peritonitis",
            "explanation": "Evidência inventada."
        }

        findings = [finding_norm, finding_ellipses, finding_fuzzy, finding_fabricated]
        verified, stats = self.judge.verify_evidence_grounding(findings, source_doc)

        self.assertEqual(stats["total_findings_reported"], 4)
        self.assertEqual(stats["grounded_findings_count"], 3)
        self.assertEqual(stats["discarded_ungrounded_findings_count"], 1)
        self.assertEqual(stats["literal_grounding_rate"], 0.75)
        self.assertEqual(stats["literal_grounding_rate_pct"], 75.0)

        self.assertTrue(verified[0]["evidence_grounded"])
        self.assertTrue(verified[1]["evidence_grounded"])
        self.assertTrue(verified[2]["evidence_grounded"])
        self.assertFalse(verified[3]["evidence_grounded"])

    def test_json_repairer_status_and_telemetry(self):
        """Testa os 3 estados do reparador de JSON (native_valid, repaired, unrecoverable) e a telemetria detalhada."""
        # 1. JSON nativo válido
        clean_json = '{"checklist": {}, "scores": {"completeness": 5}, "clinical_verdict": "APPROVE_SAFE"}'
        parsed_clean, status_clean = self.judge._repair_and_parse_json(clean_json)
        self.assertEqual(status_clean, "native_valid")
        self.assertTrue(status_clean.is_native_valid)

        # 2. JSON reparável com markdown e vírgulas trailing
        repaired_raw = "```json\n{\"scores\": {\"completeness\": 4,}, \"clinical_verdict\": \"APPROVE_SAFE\",}\n```"
        parsed_rep, status_rep = self.judge._repair_and_parse_json(repaired_raw)
        self.assertEqual(status_rep, "repaired")
        self.assertTrue(status_rep.is_repaired)

        # 3. JSON irrecuperável
        broken_raw = "Texto qualquer que não contém nenhum formato JSON estruturado."
        parsed_unrec, status_unrec = self.judge._repair_and_parse_json(broken_raw)
        self.assertEqual(status_unrec, "unrecoverable")
        self.assertTrue(status_unrec.is_unrecoverable)

        # 4. Telemetria gerada no evaluate()
        eval_res = self.judge.evaluate(self.sample_text)
        telem = eval_res["telemetry"]
        self.assertIn("prompt_version", telem)
        self.assertIn("model_revision", telem)
        self.assertIn("gpu_peak_vram_mb", telem)
        self.assertIn("ram_rss_mb", telem)
        self.assertIn("input_tokens", telem)
        self.assertIn("output_tokens", telem)
        self.assertIn("json_parse_status", telem)
        self.assertEqual(telem["prompt_version"], LLMClinicalJudge.PROMPT_VERSION)

    def test_deterministic_fact_sheet_scaffolding_injection(self):
        """Testa se heuristic_context da Camada 2 é injetado no prompt sem contaminar o texto-fonte do grounding."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        heur = HeuristicQualityEvaluator()
        h_res = heur.evaluate_all(psych_note)

        prompt, evaluated_text = self.judge.format_prompt(psych_note, max_tokens=1500, heuristic_context=h_res)
        self.assertIn("PRE-AUDITED LAYER 1 & LAYER 2 FACT SHEET", prompt)
        self.assertNotIn("PRE-AUDITED LAYER 1 & LAYER 2 FACT SHEET", evaluated_text)

        eval_res = self.judge.evaluate(psych_note, heuristic_context=h_res)
        self.assertTrue(eval_res["telemetry"]["fact_sheet_injected"])

    def test_dual_pass_split_for_2k_biomistral(self):
        """Testa o modo dual_pass_split (2 grupamentos de tokens) para BioMistral-7B."""
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        dual_judge = LLMClinicalJudge(
            backend="mock",
            model_key="biomistral_7b",
            input_representation="dual_pass_split",
            checkpoint_dir=self.temp_checkpoint_dir
        )
        res = dual_judge.evaluate(psych_note)
        self.assertEqual(res["telemetry"]["num_passes"], 2)
        self.assertIn("completeness", res["scores"])
        self.assertIn("medication_and_safety", res["scores"])
        self.assertIn("functional_and_followup_clarity", res["scores"])

    def test_no_silent_mock_fallback_on_real_backend_error(self):
        """Testa que erro no backend Ollama real com allow_mock_fallback=False NÃO retorna resultado mock disfarçado."""
        offline_judge = LLMClinicalJudge(
            backend="ollama",
            model_key="openbiollm_8b",
            ollama_url="http://127.0.0.1:59999",
            input_representation="full_8k",
            allow_mock_fallback=False,
        )
        res = offline_judge.evaluate(SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"])
        self.assertTrue(res["telemetry"]["inference_error"])
        self.assertEqual(res["clinical_verdict"], "INFERENCE_ERROR")
        self.assertFalse(res["telemetry"]["json_adherence_valid"])

    def test_polarity_inversion_rejected_and_threshold_sensitivity(self):
        """Testa rejeição de inversão de polaridade mesmo com SequenceMatcher >= 0.85 e sensibilidade 0.80/0.85/0.90."""
        source_doc = "Mental Status Exam: Patient denies suicidal ideation and homicidal ideation during examination."
        flipped_quote = {
            "criterion": "clinical_coherence",
            "severity": "CRITICAL",
            "evidence": "Patient endorses suicidal ideation and homicidal ideation during examination",
            "explanation": "Patient endorses active suicidal ideation.",
        }
        verified, stats = self.judge.verify_evidence_grounding([flipped_quote], source_doc)
        self.assertGreaterEqual(verified[0]["grounding_similarity"], 0.85)
        self.assertTrue(verified[0]["polarity_mismatch"])
        self.assertFalse(verified[0]["evidence_grounded"])
        self.assertEqual(stats["polarity_mismatch_count"], 1)
        self.assertEqual(stats["literal_grounding_rate_pct"], 0.0)
        self.assertIn("0.80", stats["threshold_sensitivity"])
        self.assertIn("0.85", stats["threshold_sensitivity"])
        self.assertIn("0.90", stats["threshold_sensitivity"])

    def test_zero_shot_pdqi9_mode_and_manual_audit_manifest(self):
        """Testa modo zero-shot PDQI-9 (sem checklist/Ficha de Fatos) e manifesto DUA-seguro de 100 trechos."""
        zs_judge = LLMClinicalJudge(
            backend="mock",
            model_key="qwen25_7b",
            input_representation="full_8k",
            prompt_mode="zero_shot_pdqi9",
            inject_fact_sheet=False,
        )
        psych_note = SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES[0]["text"]
        heur = HeuristicQualityEvaluator().evaluate_all(psych_note)
        prompt, _ = zs_judge.format_prompt(psych_note, heuristic_context=heur)
        self.assertNotIn("PRE-AUDITED LAYER 1 & LAYER 2 FACT SHEET", prompt)

        res = zs_judge.evaluate(psych_note, heuristic_context=heur)
        self.assertEqual(res["checklist"], {})
        self.assertFalse(res["telemetry"]["fact_sheet_injected"])
        self.assertEqual(res["telemetry"]["prompt_mode"], "zero_shot_pdqi9")
        self.assertIn("completeness", res["scores"])

        # Manifesto DUA-seguro (sem texto bruto por padrão)
        evals = [{"note_id": "N1", **res, "findings": [{"criterion": "d", "severity": "MINOR", "evidence": "sample"}]}]
        manifest = LLMClinicalJudge.sample_evidence_snippets_for_manual_audit(evals, n_snippets=100)
        self.assertTrue(manifest["dua_safe_metadata_only"])
        self.assertEqual(manifest["sampled_count"], 1)
        self.assertNotIn("evidence_text_citi_only", manifest["audit_items"][0])
        self.assertIn("evidence_sha256_prefix", manifest["audit_items"][0])

    def test_tagged_checkpoint_resume_map(self):
        """Testa checkpointing isolado por tag e recuperação via load_processed_checkpoints_map."""
        import uuid
        tag = f"unit_{uuid.uuid4().hex[:8]}"
        ckpt_judge = LLMClinicalJudge(
            backend="mock",
            model_key="qwen25_7b",
            input_representation="full_8k",
            checkpoint_dir=self.temp_checkpoint_dir,
            checkpoint_tag=tag,
        )
        ckpt_judge.evaluate(self.sample_text, note_id="RES-01")
        ckpt_map = ckpt_judge.load_processed_checkpoints_map()
        self.assertIn("RES-01", ckpt_map)
        ckpt_file = ckpt_judge._get_checkpoint_file()
        if ckpt_file.exists():
            ckpt_file.unlink()

    def test_hf_prefill_prompt_eos_and_transformers_reconstruction(self):
        """Testa prefill simétrico '{\\n', eos_token_id (<|eot_id|>) e reconstrução sem '{' duplicado."""
        class _FakeTokenizer:
            eos_token_id = 128001
            pad_token_id = 128001
            unk_token_id = 0
            chat_template = "dummy"

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "<SYS>" + msgs[-1]["content"] + "<ASSISTANT>"

            def convert_tokens_to_ids(self, tok_str):
                return 128009 if tok_str == "<|eot_id|>" else 0

            def encode(self, txt, add_special_tokens=True):
                return txt.split()

        class _FakePipeline:
            def __init__(self):
                self.tokenizer = _FakeTokenizer()
                self.calls = []

            def __call__(self, prompt_str, **kwargs):
                self.calls.append((prompt_str, kwargs))
                # Simula modelo continuando diretamente após o prefixo '{\n'
                suffix = (
                    '  "scores": {"completeness": 4, "internal_consistency": 5, "clinical_coherence": 4, '
                    '"medication_and_safety": 4, "functional_and_followup_clarity": 4, "organization_and_clarity": 4},\n'
                    '  "findings": [],\n'
                    '  "clinical_verdict": "APPROVE_SAFE"\n}'
                )
                return [{"generated_text": suffix}]

        # 1. Verifica OpenBioLLM-8B (has_chat_template=False) e Qwen (has_chat_template=True)
        tok = _FakeTokenizer()
        ob_judge = LLMClinicalJudge(backend="transformers", model_key="openbiollm_8b", input_representation="full_8k")
        ob_rendered, ob_prefilled = ob_judge._render_prefilled_hf_prompt("SYS", "USR", tokenizer=tok)
        self.assertTrue(ob_prefilled)
        self.assertTrue(ob_rendered.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n{\n"))

        qw_judge = LLMClinicalJudge(backend="transformers", model_key="qwen25_7b", input_representation="full_8k")
        qw_rendered, qw_prefilled = qw_judge._render_prefilled_hf_prompt("SYS", "USR", tokenizer=tok)
        self.assertTrue(qw_prefilled)
        self.assertTrue(qw_rendered.endswith("<ASSISTANT>{\n"))

        eos_ids = LLMClinicalJudge._collect_hf_eos_token_ids(tok)
        self.assertEqual(eos_ids, [128001, 128009])

        # 2. Testa _evaluate_transformers com retorno apenas do sufixo
        fake_pipe = _FakePipeline()
        qw_judge.hf_pipeline = fake_pipe
        parsed, status, in_tok, out_tok = qw_judge._evaluate_transformers("Audit note", "SYS")
        self.assertEqual(status, "native_valid")
        self.assertEqual(parsed["clinical_verdict"], "APPROVE_SAFE")
        self.assertGreater(in_tok, 0)
        self.assertGreater(out_tok, 0)
        self.assertTrue(fake_pipe.calls[0][1]["return_full_text"] is False)
        self.assertEqual(fake_pipe.calls[0][1]["eos_token_id"], [128001, 128009])

    def test_max_new_tokens_registry_and_parse_diagnostic_telemetry(self):
        """Valida teto max_new_tokens=1200 em full_8k e telemetria DUA-segura de falha de parse."""
        from pipeline.config import OPEN_MODELS_REGISTRY

        for mk in ("qwen25_7b", "mistral_7b", "openbiollm_8b", "llama3_8b"):
            self.assertEqual(OPEN_MODELS_REGISTRY[mk]["max_new_tokens"], 1200)
        self.assertEqual(OPEN_MODELS_REGISTRY["biomistral_7b"]["max_new_tokens"], 450)

        class _FakeTok:
            eos_token_id = 2
            pad_token_id = 2
            unk_token_id = 0
            chat_template = "dummy"

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "<U>" + msgs[-1]["content"] + "<A>"

            def convert_tokens_to_ids(self, tok_str):
                return 0

            def encode(self, txt, add_special_tokens=True):
                # Retorna >= 1200 tokens quando a string simular truncamento em 1200 tokens
                if "TRUNCATED_AT_LIMIT" in txt:
                    return ["t"] * 1200
                return txt.split()

        class _FakeTruncationPipeline:
            def __init__(self, responses):
                self.tokenizer = _FakeTok()
                self.responses = list(responses)
                self.calls = []

            def __call__(self, prompt_str, **kwargs):
                self.calls.append(kwargs)
                resp = self.responses.pop(0)
                return [{"generated_text": resp}]

        secret_clinical_note = (
            "CHIEF COMPLAINT: CLINICAL_SECRET_DO_NOT_LEAK\n"
            "DISCHARGE DIAGNOSIS: Major Depressive Disorder\n"
            "BRIEF HOSPITAL COURSE: Patient stabilized cleanly.\n"
            "DISCHARGE MEDICATIONS: Sertraline 50 mg PO DAILY\n"
            "DISCHARGE INSTRUCTIONS: Follow up in 7 days or call 988.\n"
        )

        # 1. Single-pass full_8k atingindo limite e falhando no JSON
        pipe_full = _FakeTruncationPipeline(['  "checklist": {"core_sections_documented": "YES" TRUNCATED_AT_LIMIT'])
        j_full = LLMClinicalJudge(backend="transformers", model_key="llama3_8b", input_representation="full_8k")
        j_full.hf_pipeline = pipe_full
        res_full = j_full.evaluate(secret_clinical_note)

        self.assertEqual(pipe_full.calls[0]["max_new_tokens"], 1200)
        tel_full = res_full["telemetry"]
        self.assertEqual(tel_full["json_parse_status"], "unrecoverable")
        self.assertTrue(tel_full["hit_max_new_tokens"])
        self.assertIn("JSONDecodeError", tel_full["json_parse_error_detail"])
        self.assertNotIn("CLINICAL_SECRET_DO_NOT_LEAK", tel_full["json_parse_error_detail"])
        self.assertGreater(tel_full["raw_response_char_len"], 0)
        for internal_k in ("_hit_max_new_tokens", "_json_parse_error_detail", "_raw_response_char_len", "_pass1_parse_status", "_pass2_parse_status"):
            self.assertNotIn(internal_k, res_full)

        # 2. Dual-pass split (biomistral_7b): p1 falha, p2 válido -> propaga status por passe e erro estrutural
        valid_p2 = (
            '  "checklist": {"medications_posology_complete": "YES", "no_known_allergen_prescribed": "YES", '
            '"functional_restrictions_explicit": "YES", "red_flags_and_followup_clear": "YES"},\n'
            '  "scores": {"medication_and_safety": 4, "functional_and_followup_clarity": 4},\n'
            '  "findings": [],\n'
            '  "functional_restrictions_identified": ["None identified"],\n'
            '  "clinical_verdict": "APPROVE_SAFE"\n}'
        )
        pipe_dual = _FakeTruncationPipeline(['  "checklist": { "broken": ', valid_p2])
        j_dual = LLMClinicalJudge(backend="transformers", model_key="biomistral_7b", input_representation="dual_pass_split")
        j_dual.hf_pipeline = pipe_dual
        res_dual = j_dual.evaluate(secret_clinical_note)

        self.assertEqual(pipe_dual.calls[0]["max_new_tokens"], 450)
        tel_dual = res_dual["telemetry"]
        self.assertEqual(tel_dual["json_parse_status"], "unrecoverable")
        self.assertEqual(tel_dual["pass1_parse_status"], "unrecoverable")
        self.assertEqual(tel_dual["pass2_parse_status"], "native_valid")
        self.assertIn("p1: JSONDecodeError", tel_dual["json_parse_error_detail"])
        self.assertNotIn("CLINICAL_SECRET_DO_NOT_LEAK", tel_dual["json_parse_error_detail"])
        self.assertGreater(tel_dual["raw_response_char_len"], len(valid_p2))


if __name__ == "__main__":
    unittest.main()
