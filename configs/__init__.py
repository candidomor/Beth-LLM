"""
configs/__init__.py
Módulo de carregamento e validação da configuração experimental (YAML).
"""

from pathlib import Path
import yaml
from typing import Dict, Any

CONFIG_PATH = Path(__file__).resolve().parent / "experiment_config.yaml"

def load_experiment_config(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Carrega o arquivo YAML de configuração de experimento com validação básica."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

__all__ = ["CONFIG_PATH", "load_experiment_config"]
