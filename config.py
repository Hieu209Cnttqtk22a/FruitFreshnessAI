"""Project paths and model configuration loading."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
HISTORY_PATH = DATA_DIR / "prediction_history.csv"
MODEL_FILES = [
    "mobilenetv2.onnx",
    "baseline_knn.joblib",
    "baseline_linear_svm.joblib",
    "model_config.json",
]


class ConfigError(Exception):
    """Raised when model configuration is missing or invalid."""


def get_paths() -> dict:
    return {
        "root": ROOT,
        "models": MODEL_DIR,
        "results": RESULTS_DIR,
        "data": DATA_DIR,
        "history": HISTORY_PATH,
        "charts": RESULTS_DIR / "charts",
        "reports": RESULTS_DIR / "reports",
        "predictions": RESULTS_DIR / "predictions",
    }


def load_model_config() -> dict:
    path = MODEL_DIR / "model_config.json"
    try:
        with path.open(encoding="utf-8") as handle:
            cfg = json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"Model configuration file not found: {path}") from exc
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Could not read model configuration file: {path} ({exc})") from exc
    if not isinstance(cfg, dict):
        raise ConfigError(f"Invalid model configuration: {path} must contain a JSON object.")
    _validate_config(cfg, path)
    return cfg


def missing_model_files() -> list[str]:
    return [name for name in MODEL_FILES if not (MODEL_DIR / name).is_file()]


def _validate_config(cfg: dict, path: Path) -> None:
    names = cfg.get("class_names")
    if not isinstance(names, list) or len(names) != 6:
        raise ConfigError(
            f"Invalid model configuration ({path.name}): class_names must contain exactly 6 labels."
        )
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != 6:
        raise ConfigError(
            f"Invalid model configuration ({path.name}): class_names must be 6 unique non-empty strings."
        )
    if cfg.get("num_classes") != 6:
        raise ConfigError(
            f"Invalid model configuration ({path.name}): num_classes must be 6."
        )
    if cfg.get("output") != "logits":
        raise ConfigError(
            f"Invalid model configuration ({path.name}): output must be \"logits\"."
        )
    for key in ("image_size", "resize_shorter_side", "center_crop"):
        value = cfg.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(
                f"Invalid model configuration ({path.name}): {key} must be a positive integer."
            )
    for key in ("mean", "std"):
        values = cfg.get(key)
        if not isinstance(values, list) or len(values) != 3:
            raise ConfigError(
                f"Invalid model configuration ({path.name}): {key} must contain exactly 3 values."
            )
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
            raise ConfigError(
                f"Invalid model configuration ({path.name}): {key} must contain numbers."
            )
