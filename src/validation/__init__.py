"""
src/validation/__init__.py
Módulo de validação clínica e psicométrica com avaliadores humanos e modelos de linguagem.
"""

from .human_validation import HumanValidationPipeline, fallback_krippendorff_alpha_ordinal

__all__ = [
    "HumanValidationPipeline",
    "fallback_krippendorff_alpha_ordinal"
]
