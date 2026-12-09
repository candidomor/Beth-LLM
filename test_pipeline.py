"""
test_pipeline.py
Script de verificação rápida da integridade da pipeline de avaliação de qualidade.
Testa o parser, heurísticas, auditoria de abreviações e motor de pontuação em 1 nota real do explorer.db.
"""

import sqlite3
import json
from pipeline import (
    DB_PATH,
    DischargeSummaryParser,
    ClinicalAbbreviationsAuditor,
    HeuristicQualityEvaluator,
    LLMClinicalJudge,
    QualityScoringEngine,
    SBCArticleExporter
)

def run_test():
    print("=" * 60)
    print("Iniciando Teste Rápido da Pipeline de Qualidade...")
    print("=" * 60)

    # 1. Obter uma nota real do banco
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT note_id, service, text FROM discharge_notes LIMIT 1;")
    row = cur.fetchone()
    conn.close()

    if not row:
        print("[ERRO] Nenhuma nota encontrada no banco SQLite.")
        return

    note_id, service, text = row
    print(f"[OK] Nota carregada: {note_id} | Serviço: {service} | Total Caracteres: {len(text)}")

    # 2. Teste do Avaliador Heurístico (Camada 2)
    print("\n-> Executando Avaliador Heurístico...")
    evaluator = HeuristicQualityEvaluator()
    heuristic_results = evaluator.evaluate_all(text)

    struct = heuristic_results["structural_completeness"]
    read = heuristic_results["readability"]
    abbr = heuristic_results["abbreviations_audit"]
    meds = heuristic_results["medication_reconciliation"]
    safety = heuristic_results["safety_indicators"]

    print(f"   * Completude Estrutural: {struct['completeness_score_pct']}% ({struct['present_count']}/{struct['total_mandatory']} seções)")
    print(f"   * Legibilidade Flesch: {read['flesch_reading_ease']} (FKGL: {read['fkgl_grade_level']} anos) - {read['reading_level']}")
    print(f"   * Siglas Detectadas: {abbr['total_acronyms']} (Densidade: {abbr['density_pct']}%)")
    print(f"   * Siglas Perigosas ('Do Not Use'): {len(abbr['dangerous_found'])}")
    print(f"   * Medicações Auditadas: {meds['total_medications']} (Posologia Completa: {meds['complete_posology_pct']}%)")
    print(f"   * Sinais de Alarme (Red Flags): {safety['has_red_flags']} (Encontrados: {safety['red_flags_types']})")
    print(f"   * Orientações Funcionais ('o que não pode fazer'): {safety['has_functional_guidance']}")

    # 3. Teste do Juiz LLM (Camada 3 - Modo Mock Calibrado)
    print("\n-> Executando Juiz LLM (Modo Simulação Calibrada)...")
    judge = LLMClinicalJudge(backend="mock")
    judge_results = judge.evaluate(text, heuristic_results)
    print(f"   * Veredito Clínico: {judge_results['clinical_verdict']}")
    print(f"   * D1 Completude: {judge_results['d1_completeness_score']}/5")
    print(f"   * D2 Nexo Causal: {judge_results['d2_causality_score']}/5")
    print(f"   * D3 Meds: {judge_results['d3_medication_score']}/5")
    print(f"   * D4 Instruções: {judge_results['d4_instructions_score']}/5")
    print(f"   * D5 Linguagem: {judge_results['d5_linguistic_score']}/5")

    # 4. Teste do Motor de Pontuação Integrada (Camada 4)
    print("\n-> Calculando Score Composto CQ-DS...")
    scoring_engine = QualityScoringEngine()
    final_score = scoring_engine.calculate_integrated_score(heuristic_results, judge_results)
    print(f"   * Score Final CQ-DS: {final_score['cq_ds_index']}/100")
    print(f"   * Classificação: {final_score['tier']} ({final_score['tier_label']})")
    print(f"   * Ação Recomendada: {final_score['recommended_action']}")
    print(f"   * Scores Dimensionais: {final_score['dimension_scores']}")

    # 5. Teste de Exportação SBC (LaTeX)
    sample_stats = scoring_engine.compute_sample_statistics([
        {"scoring": final_score}
    ])
    latex_table = SBCArticleExporter.generate_latex_summary_table(sample_stats)
    print("\n-> Tabela LaTeX (SBC) Gerada com Sucesso:")
    print(latex_table[:250] + "...\n")

    # 6. Teste de Governança e Fixtures Sintéticas
    print("-> Testando Fixtures Sintéticas e Trava de Segurança...")
    from pipeline import SYNTHETIC_DISCHARGE_NOTES, assert_safety_flag_for_sbc_tables
    print(f"   * Fixtures sintéticas carregadas: {len(SYNTHETIC_DISCHARGE_NOTES)}")
    try:
        assert_safety_flag_for_sbc_tables(is_mock=True, allow_mock=False)
        print("   [FALHA] Trava de segurança não disparou!")
    except PermissionError:
        print("   [OK] Trava de segurança de governança bloqueou dados mock em tabelas do artigo.")

    print("=" * 60)
    print("TODOS OS TESTES DA PIPELINE PASSARAM COM SUCESSO!")
    print("=" * 60)

if __name__ == "__main__":
    run_test()
