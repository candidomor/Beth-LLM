"""
pipeline/__init__.py
Pacote Modular para Avaliação de Qualidade de Sumários de Alta (MIMIC-IV-Note).
Implementa Rúbrica Clínica Multidimensional, Análise Determinística, LLM-as-a-Judge e Exportador SBC.
"""

from .config import (
    QUALITY_DIMENSIONS,
    QUALITY_TIERS,
    QUALITY_LEVELS,
    MANDATORY_SECTIONS,
    OPEN_MODELS_REGISTRY,
    EXPERIMENTAL_MODELS_REGISTRY,
    ALL_MODELS_REGISTRY,
    get_model_info,
    DANGEROUS_ABBREVIATIONS,
    DB_PATH,
    OUTPUT_DIR,
    BASE_DIR
)
from .parsers import DischargeSummaryParser, SectionStatus
from .abbreviations_checker import ClinicalAbbreviationsAuditor
from .heuristics import HeuristicQualityEvaluator
from .llm_judge import LLMClinicalJudge, SYSTEM_PROMPT
from .scoring import QualityScoringEngine
from .export_sbc import SBCArticleExporter
from .synthetic_fixtures import (
    SYNTHETIC_DISCHARGE_NOTES,
    SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES,
    assert_safety_flag_for_sbc_tables,
)
from .sampling import StratifiedCorpusSampler
from .synthetic_degradation import ClinicalDegradationEngine
from .validation import ClinicalValidationEngine
from .benchmark import AblationBenchmarkSuite
from .academic_metrics import AcademicMetricsEvaluator

__all__ = [
    "QUALITY_DIMENSIONS",
    "QUALITY_TIERS",
    "QUALITY_LEVELS",
    "MANDATORY_SECTIONS",
    "OPEN_MODELS_REGISTRY",
    "EXPERIMENTAL_MODELS_REGISTRY",
    "ALL_MODELS_REGISTRY",
    "get_model_info",
    "DANGEROUS_ABBREVIATIONS",
    "DB_PATH",
    "OUTPUT_DIR",
    "BASE_DIR",
    "DischargeSummaryParser",
    "SectionStatus",
    "ClinicalAbbreviationsAuditor",
    "HeuristicQualityEvaluator",
    "LLMClinicalJudge",
    "SYSTEM_PROMPT",
    "QualityScoringEngine",
    "SBCArticleExporter",
    "SYNTHETIC_DISCHARGE_NOTES",
    "SYNTHETIC_PSYCHIATRY_DISCHARGE_NOTES",
    "assert_safety_flag_for_sbc_tables",
    "StratifiedCorpusSampler",
    "ClinicalDegradationEngine",
    "ClinicalValidationEngine",
    "AblationBenchmarkSuite",
    "AcademicMetricsEvaluator"
]
