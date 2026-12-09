"""
tests/test_v6b_no_quantization.py
Testes unitários para o modo v6b (sem quantização BF16/FP16/INT8),
modelos experimentais (gemma2_9b, phi4_14b, qwen25_14b), coorte estratificada de 200 notas
e integridade/isolamento do notebook colab_pipeline_execution_v6b.ipynb.
"""

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pipeline.config import (
    ALL_MODELS_REGISTRY,
    EXPERIMENTAL_MODELS_REGISTRY,
    OPEN_MODELS_REGISTRY,
    OUTPUT_DIR,
)
from pipeline.llm_judge import LLMClinicalJudge
from run_gpu_experiments import build_stratified_cohort_200


class TestV6bModelsRegistryAndJudge(unittest.TestCase):
    def test_registries_preserve_official_5_and_add_3_experimental(self):
        self.assertEqual(len(OPEN_MODELS_REGISTRY), 5)
        self.assertEqual(set(EXPERIMENTAL_MODELS_REGISTRY.keys()), {"gemma2_9b", "phi4_14b", "qwen25_14b"})
        self.assertEqual(len(ALL_MODELS_REGISTRY), 8)
        self.assertFalse(ALL_MODELS_REGISTRY["gemma2_9b"]["supports_system_role"])
        self.assertTrue(ALL_MODELS_REGISTRY["phi4_14b"]["supports_system_role"])
        self.assertTrue(ALL_MODELS_REGISTRY["qwen25_14b"]["supports_system_role"])

    def test_llm_judge_chat_formatting_and_eos_tokens_for_new_families(self):
        gemma_judge = LLMClinicalJudge(backend="mock", model_key="gemma2_9b")
        self.assertEqual(gemma_judge.model_info["base_family"], "Gemma")
        gemma_msgs = gemma_judge._format_hf_chat_input("SYS", "USER")
        self.assertEqual(len(gemma_msgs), 1)
        self.assertEqual(gemma_msgs[0]["role"], "user")
        self.assertIn("SYS", gemma_msgs[0]["content"])
        self.assertIn("USER", gemma_msgs[0]["content"])

        phi_judge = LLMClinicalJudge(backend="mock", model_key="phi4_14b")
        phi_msgs = phi_judge._format_hf_chat_input("SYS", "USER")
        self.assertEqual([m["role"] for m in phi_msgs], ["system", "user"])

        qwen14_judge = LLMClinicalJudge(backend="mock", model_key="qwen25_14b")
        self.assertEqual(qwen14_judge.model_info["repo_id"], "Qwen/Qwen2.5-14B-Instruct")

        class _MockTokenizer:
            eos_token_id = 1
            unk_token_id = 0
            added_tokens_encoder = {"<end_of_turn>": 107, "<|im_end|>": 151645}

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self.added_tokens_encoder.get(tok, 0)

        eos_ids = LLMClinicalJudge._collect_hf_eos_token_ids(_MockTokenizer())
        self.assertEqual(eos_ids, [1, 107, 151645])


class TestStratifiedCohort200(unittest.TestCase):
    def test_synthetic_cohort_200_superset_and_stratum_balance(self):
        strata = ["E1_Low", "E2_MediumLow", "E3_MediumHigh", "E4_High"]
        rows_500 = []
        for i in range(500):
            rows_500.append({
                "note_id": f"N-{i + 1:04d}",
                "subject_id": f"S-{(i // 2) + 1:04d}",
                "preliminary_stratum": strata[i % 4],
                "ipw_weight": 1.0,
                "text": "Dummy note",
            })
        df_500 = pd.DataFrame(rows_500)
        # Simula 12/12/13/13 nos estratos, idêntico ao cohort_human_50 real
        df_50 = pd.concat([
            df_500[df_500["preliminary_stratum"] == "E1_Low"].iloc[:12],
            df_500[df_500["preliminary_stratum"] == "E2_MediumLow"].iloc[:12],
            df_500[df_500["preliminary_stratum"] == "E3_MediumHigh"].iloc[:13],
            df_500[df_500["preliminary_stratum"] == "E4_High"].iloc[:13],
        ], axis=0)

        c200_a = build_stratified_cohort_200(df_500, df_50, seed=42)
        c200_b = build_stratified_cohort_200(df_500, df_50, seed=42)
        self.assertEqual(len(c200_a), 200)
        ids_a = [r["note_id"] for r in c200_a]
        ids_b = [r["note_id"] for r in c200_b]
        self.assertEqual(ids_a, ids_b)
        self.assertEqual(len(set(ids_a)), 200)
        self.assertTrue(set(df_50["note_id"].tolist()).issubset(set(ids_a)))

        df_200 = pd.DataFrame(c200_a)
        counts = df_200["preliminary_stratum"].value_counts().to_dict()
        self.assertEqual(counts, {s: 50 for s in strata})

    def test_real_frozen_parquet_cohort_200_if_available(self):
        p50 = OUTPUT_DIR / "cohort_human_50.parquet"
        p500 = OUTPUT_DIR / "cohort_experimental_500.parquet"
        if not (p50.exists() and p500.exists()):
            self.skipTest("Parquets congelados não estão presentes neste ambiente.")
        df_50 = pd.read_parquet(p50, columns=["note_id", "subject_id", "preliminary_stratum", "ipw_weight"])
        df_500 = pd.read_parquet(p500, columns=["note_id", "subject_id", "preliminary_stratum", "ipw_weight"])
        c200 = build_stratified_cohort_200(df_500, df_50, seed=42)
        self.assertEqual(len(c200), 200)
        ids_200 = [str(r["note_id"]) for r in c200]
        self.assertEqual(len(set(ids_200)), 200)
        self.assertTrue(set(df_50["note_id"].astype(str)).issubset(set(ids_200)))
        counts = pd.DataFrame(c200)["preliminary_stratum"].value_counts().to_dict()
        self.assertEqual(counts, {"E1_Low": 50, "E2_MediumLow": 50, "E3_MediumHigh": 50, "E4_High": 50})


class TestRunnerV6bCliAndNotebook(unittest.TestCase):
    def test_cli_cohort_200_and_cross_reuse_with_full_500_mock(self):
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp_dir:
            cmd_200 = [
                sys.executable,
                "run_gpu_experiments.py",
                "--phase", "cohort_200",
                "--backend", "mock",
                "--quantization", "bf16",
                "--models", "qwen25_7b", "gemma2_9b", "phi4_14b",
                "--use-synthetic",
                "--no-resume",
                "--output-dir", tmp_dir,
            ]
            subprocess.run(cmd_200, cwd=str(repo_root), check=True, capture_output=True, text=True)

            rep_200 = json.loads((Path(tmp_dir) / "report_cohort_200.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_200["phase"], "cohort_200")
            self.assertEqual(rep_200["quantization_mode"], "bf16")
            self.assertTrue(rep_200["includes_all_human_50"])
            self.assertEqual(set(rep_200["by_model"].keys()), {"qwen25_7b", "gemma2_9b", "phi4_14b"})

            cmd_500 = [
                sys.executable,
                "run_gpu_experiments.py",
                "--phase", "full_500",
                "--backend", "mock",
                "--quantization", "bf16",
                "--models", "qwen25_7b",
                "--use-synthetic",
                "--resume",
                "--output-dir", tmp_dir,
            ]
            subprocess.run(cmd_500, cwd=str(repo_root), check=True, capture_output=True, text=True)
            rep_500 = json.loads((Path(tmp_dir) / "report_full_500.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_500["quantization_mode"], "bf16")
            # As 16 notas sintéticas de cohort_200 devem ter sido reaproveitadas no resume de full_500
            self.assertEqual(rep_500["by_model"]["qwen25_7b"]["resumed_from_checkpoint"], 16)

    def test_v6b_notebook_valid_ast_and_isolation(self):
        repo_root = Path(__file__).resolve().parent.parent
        nb_path = repo_root / "notebooks" / "colab_pipeline_execution_v6b.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        all_src = []
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            raw_code = "".join(cell["source"])
            all_src.append(raw_code)
            cleaned_lines = [
                ln for ln in raw_code.splitlines() if not ln.lstrip().startswith("!")
            ]
            ast.parse("\n".join(cleaned_lines), filename=f"cell_{idx}")

        joined = "\n".join(all_src)
        self.assertIn("no_quantization_test_colab", joined)
        self.assertIn('QUANTIZATION_MODE = "bf16"', joined)
        self.assertIn("gemma2_9b", joined)
        self.assertIn("phi4_14b", joined)
        self.assertIn("qwen25_14b", joined)


if __name__ == "__main__":
    unittest.main()
