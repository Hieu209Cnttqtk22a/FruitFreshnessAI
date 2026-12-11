"""Smoke tests for the FruitFreshnessAI research console.

Covers config/preprocessing/inference contracts, history storage, the app
shell, and the integrity of the current evidence bundle. UI text is English
by design. Tests never launch Gradio, never write to the real data/ folder and
never train.
"""

import ast
import csv
import hashlib
import importlib.metadata
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
import features  # noqa: E402
import history  # noqa: E402
import predict  # noqa: E402
import reporting  # noqa: E402
import theme  # noqa: E402
import ui  # noqa: E402

EXPECTED_LABELS = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange",
]

MODEL_NAMES = ["MobileNetV2", "k-NN", "Linear SVM"]

RESULT_KEYS = {
    "model",
    "label",
    "fruit",
    "freshness",
    "score",
    "score_type",
    "class_scores",
    "latency_ms",
    "error",
}

PRODUCT_MODULES = [
    "app.py",
    "config.py",
    "features.py",
    "predict.py",
    "reporting.py",
    "history.py",
    "ui.py",
    "theme.py",
]

STALE_METRIC_LITERALS = ("18,531", "18531", "99.96", "27,198", "27198", "3,271", "5,396")


def _gradient_rgb(width: int = 300, height: int = 400) -> Image.Image:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    red = np.tile(x, (height, 1))
    green = np.tile(y[:, None], (1, width))
    blue = ((red.astype(np.int32) + green.astype(np.int32)) // 2).astype(np.uint8)
    return Image.fromarray(np.stack([red, green, blue], axis=2))


def _sha256_file(path: Path):
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def model_config() -> dict:
    return config.load_model_config()


@pytest.fixture(scope="session")
def loaded_models() -> dict:
    bundle = predict.get_models()
    errors = bundle.get("errors") or {}
    if errors:
        pytest.fail(f"Could not load the real model artifacts: {errors}")
    return bundle


@pytest.fixture()
def temp_history(monkeypatch, tmp_path) -> Path:
    path = tmp_path / "data" / "prediction_history.csv"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "HISTORY_PATH", path)
    return path


@pytest.fixture()
def empty_evidence(monkeypatch, tmp_path) -> Path:
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    return results


# ---------------------------------------------------------------------------
# Configuration and preprocessing
# ---------------------------------------------------------------------------


def test_ut01_load_model_config(model_config):
    assert model_config["class_names"] == EXPECTED_LABELS
    assert model_config["num_classes"] == 6
    assert model_config["output"] == "logits"
    assert model_config["image_size"] == 224
    assert model_config["center_crop"] == 224
    assert model_config["resize_shorter_side"] == 232
    assert model_config["mean"] == [0.485, 0.456, 0.406]
    assert model_config["std"] == [0.229, 0.224, 0.225]


@pytest.mark.parametrize("width,height", [(300, 400), (400, 300)])
def test_ut02_preprocess_mobilenet(model_config, width, height):
    tensor = features.preprocess_mobilenet(_gradient_rgb(width, height), model_config)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()
    assert float(tensor.max() - tensor.min()) > 0.0


def test_ut03_rgb_histogram():
    histogram = features.rgb_histogram(_gradient_rgb(320, 240))
    assert histogram.shape == (96,)
    assert histogram.dtype == np.float32
    for start in range(0, 96, 32):
        assert float(histogram[start : start + 32].sum()) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Inference contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_ut04_predict_one_contract(loaded_models, model_name, model_config):
    result = predict.predict_one(_gradient_rgb(300, 400), model_name)
    assert isinstance(result, dict)
    assert set(result) == RESULT_KEYS
    assert result["model"] == model_name
    assert result["error"] is None
    assert result["label"] in EXPECTED_LABELS
    assert result["fruit"] and result["freshness"] in {"Fresh", "Rotten"}
    assert isinstance(result["latency_ms"], float) and result["latency_ms"] >= 0.0


def test_ut04_class_scores_are_real_model_outputs(loaded_models):
    image = _gradient_rgb()
    mobilenet = predict.predict_one(image, "MobileNetV2")
    knn = predict.predict_one(image, "k-NN")
    svm = predict.predict_one(image, "Linear SVM")

    assert len(mobilenet["class_scores"]) == 6
    assert sum(mobilenet["class_scores"]) == pytest.approx(1.0, abs=1e-6)
    assert mobilenet["class_scores"][EXPECTED_LABELS.index(mobilenet["label"])] == pytest.approx(
        mobilenet["score"], abs=1e-9
    )

    assert len(knn["class_scores"]) == 6
    assert sum(knn["class_scores"]) == pytest.approx(1.0, abs=1e-6)
    assert knn["score_type"] == "vote_fraction"

    assert len(svm["class_scores"]) == 6
    assert svm["score_type"] == "margin"
    assert svm["class_scores"][EXPECTED_LABELS.index(svm["label"])] == pytest.approx(
        svm["score"], abs=1e-9
    )


def test_ut04_predict_all_returns_three_rows(loaded_models):
    results = predict.predict_all(_gradient_rgb())
    assert [row.get("model") for row in results] == MODEL_NAMES


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_ut05_predict_one_repeatable(loaded_models, model_name):
    image = _gradient_rgb(300, 400)
    assert predict.predict_one(image, model_name)["label"] == predict.predict_one(image, model_name)["label"]


def test_ut06_svm_margin_is_never_a_percentage(loaded_models):
    result = predict.predict_one(_gradient_rgb(), "Linear SVM")
    assert result["error"] is None
    assert result["score_type"] == "margin"
    margin_text = ui.score_value_text(result["score"], "margin")
    assert "not a percentage" in margin_text
    assert re.search(r"\d\s*%", margin_text) is None
    assert "%" not in ui.score_label("margin")


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_ut07_missing_model_config_raises_clear_config_error(monkeypatch, tmp_path):
    empty_models = tmp_path / "models"
    empty_models.mkdir()
    monkeypatch.setattr(config, "MODEL_DIR", empty_models)
    with pytest.raises(config.ConfigError) as excinfo:
        config.load_model_config()
    message = str(excinfo.value)
    assert "model_config.json" in message
    assert "not found" in message
    monkeypatch.undo()
    assert config.load_model_config()["class_names"] == EXPECTED_LABELS


@pytest.mark.parametrize("size", [5, 7, 0, 12])
def test_ut08_decode_scores_wrong_length(size):
    values = np.linspace(0.1, 0.6, size) if size else np.asarray([], dtype=np.float64)
    with pytest.raises(ValueError) as excinfo:
        predict.decode_scores(values)
    assert "6" in str(excinfo.value)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_ut08_decode_scores_non_finite(bad_value):
    values = np.zeros(6, dtype=np.float64)
    values[3] = bad_value
    with pytest.raises(ValueError) as excinfo:
        predict.decode_scores(values)
    assert "non-finite" in str(excinfo.value)


def test_ut08_decode_scores_valid_maps_to_config_labels():
    values = np.zeros(6, dtype=np.float64)
    values[1] = 10.0
    assert predict.decode_scores(values) == "fresh_banana"


# ---------------------------------------------------------------------------
# History storage
# ---------------------------------------------------------------------------


def test_history_roundtrip_and_export(temp_history):
    empty = history.read_history()
    assert list(empty.columns) == history.COLUMNS and empty.empty

    correct_row = history.append_record(
        r"C:\photos\apple_01.jpg", "MobileNetV2", "fresh_apple", "fresh_apple", 12.345
    )
    wrong_row = history.append_record("/tmp/banana.png", "k-NN", "fresh_banana", "rotten_banana", "8.1")
    unlabeled = history.append_record("C:/x/orange.webp", "Linear SVM", "fresh_orange", "Unknown", 3.0)

    assert correct_row["filename"] == "apple_01.jpg" and correct_row["correct"] == "True"
    assert wrong_row["filename"] == "banana.png" and wrong_row["correct"] == "False"
    assert unlabeled["ground_truth"] == "" and unlabeled["correct"] == ""

    frame = history.read_history()
    assert len(frame) == 3
    export_path = Path(history.export_csv_path())
    assert export_path == temp_history.resolve()
    assert export_path.read_text(encoding="utf-8-sig").splitlines()[0] == ",".join(history.COLUMNS)


def test_history_display_and_filter_helpers():
    assert history.display_correct("True") == history.OUTCOME_CORRECT
    assert history.display_correct("False") == history.OUTCOME_WRONG
    assert history.display_correct("") == history.OUTCOME_UNLABELED
    assert history.display_ground_truth("Unknown") == "—"
    assert history.display_ground_truth("fresh_apple") == "fresh_apple"
    assert history.FILTER_ALL == "All"
    assert history.OUTCOMES == ["All", "Correct", "Incorrect", "Unlabeled"]

    frame = pd.DataFrame(
        [
            {"timestamp": "t1", "filename": "apple.jpg", "model": "MobileNetV2", "predicted": "fresh_apple", "ground_truth": "fresh_apple", "correct": "True", "latency_ms": "10.0"},
            {"timestamp": "t2", "filename": "banana.jpg", "model": "k-NN", "predicted": "fresh_banana", "ground_truth": "rotten_banana", "correct": "False", "latency_ms": "8.0"},
            {"timestamp": "t3", "filename": "orange.jpg", "model": "MobileNetV2", "predicted": "fresh_orange", "ground_truth": "", "correct": "", "latency_ms": "3.0"},
        ],
        columns=history.COLUMNS,
    )
    assert len(history.filter_records(frame, model="k-NN")) == 1
    assert len(history.filter_records(frame, outcome=history.OUTCOME_UNLABELED)) == 1
    assert len(history.search_records(frame, "banana")) == 1
    assert len(history.search_records(frame, "mobilenet")) == 2
    stats = history.accuracy_stats(frame)
    assert stats == {"total": 3, "labeled": 2, "correct": 1, "wrong": 1, "accuracy": 0.5}


def test_history_clear_only_removes_rows(temp_history):
    history.append_record("a.jpg", "MobileNetV2", "fresh_apple", None, 1.0)
    history.append_record("b.jpg", "k-NN", "fresh_banana", None, 1.0)
    assert history.clear_history() == 2
    frame = history.read_history()
    assert frame.empty
    assert temp_history.read_text(encoding="utf-8-sig").strip() == ",".join(history.COLUMNS)


# ---------------------------------------------------------------------------
# App shell
# ---------------------------------------------------------------------------


def test_app_build_returns_six_tab_console(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "HISTORY_PATH", tmp_path / "data" / "prediction_history.csv")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "empty_results")

    import gradio as gr

    import app as app_module

    real_history = PROJECT_ROOT / "data" / "prediction_history.csv"
    real_history_hash = _sha256_file(real_history)

    demo = app_module.build_app()
    assert isinstance(demo, gr.Blocks)
    assert app_module.APP_TITLE == "FruitFreshnessAI"

    tabs = [block for block in demo.blocks.values() if isinstance(block, gr.Tab)]
    assert [tab.label for tab in tabs] == [page["label"] for page in theme.PAGE_META]

    input_images = [
        block
        for block in demo.blocks.values()
        if isinstance(block, gr.Image) and getattr(block, "interactive", None) is not False
    ]
    assert len(input_images) == 1
    assert input_images[0].type == "filepath"
    assert list(input_images[0].sources) == ["upload", "clipboard"]
    assert input_images[0].elem_id == "ff-upload"

    assert (tmp_path / "data" / "prediction_history.csv").is_file()
    assert _sha256_file(real_history) == real_history_hash


def test_app_uploader_lives_inside_classification_tab():
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    classification = source.index('with gr.Tab("Fruit Classification"')
    uploader = source.index("shared_image = gr.Image(")
    comparison = source.index('with gr.Tab("Model Comparison"')
    assert classification < uploader < comparison


def test_app_shell_markup_contains_navigation_and_theme():
    sidebar = ui.sidebar_html({"MobileNetV2": {"ok": True}, "k-NN": {"ok": True}, "Linear SVM": {"ok": True}})
    for page in theme.PAGE_META:
        assert ui.esc(page["label"]) in sidebar
    assert "System status" in sidebar
    assert "data-ff-action=\"toggle-theme\"" in sidebar

    topbar = ui.topbar_html({"MobileNetV2": {"ok": True}, "k-NN": {"ok": True}, "Linear SVM": {"ok": True}})
    assert "3/3 models ready" in topbar
    assert "data-ff-page-title" in topbar

    head = theme.head_html()
    assert "<style>" in head
    assert "data-ff-theme" in head
    assert "data-ff-nav" in head
    assert "prefers-reduced-motion" in head

    assert inspect.signature(ui.dashboard_hero).parameters
    assert "Fruit Intelligence" in ui.dashboard_hero(50, 6)


def test_app_constants_are_english():
    import app as app_module

    assert app_module.GT_UNKNOWN == "Unknown"
    assert app_module.ALL_MODELS == "All three models"
    assert app_module.COMPARE_HEADERS[0] == "Model"
    assert app_module.HISTORY_COLUMNS == history.COLUMNS
    assert "uncalibrated" in ui.score_label("softmax")
    assert "vote share" in ui.score_label("vote_fraction")
    assert "not a probability" in ui.score_label("margin")


def test_ui_empty_panels_have_no_invented_values():
    empty = ui.empty_analysis_html()
    assert "Analysis panel is waiting" in empty
    for label in EXPECTED_LABELS:
        assert label not in empty
    assert "%" not in empty

    placeholder = ui.comparison_placeholder_html()
    assert "Awaiting the shared image" in placeholder
    assert "Fresh" not in placeholder and "Rotten" not in placeholder


# ---------------------------------------------------------------------------
# Evidence integrity (current bundle)
# ---------------------------------------------------------------------------

HAS_BUNDLE = (PROJECT_ROOT / "results" / "reports" / "test_metrics.json").is_file()


@pytest.mark.skipif(not HAS_BUNDLE, reason="results/ bundle not present")
def test_current_evidence_bundle_matches_the_latest_run():
    summary = reporting.get_summary()
    cards = summary["cards"]
    assert cards["total_epochs"] == 50
    assert cards["head_epochs"] == 10
    assert cards["finetune_epochs"] == 40
    assert cards["best_epoch"] == 10
    assert cards["train_count"] == 9513
    assert cards["val_count"] == 2043
    assert cards["test_count"] == 2043
    assert cards["test_accuracy"] == pytest.approx(0.9853157121879589)
    assert cards["test_macro_f1"] == pytest.approx(0.9847644815798233)

    extended = reporting.extended_test_metrics()
    assert extended["macro_precision"] == pytest.approx(0.9847963133857288)
    assert extended["macro_recall"] == pytest.approx(0.9850297281940907)
    assert extended["weighted_f1"] == pytest.approx(0.9853718436483839)
    assert extended["mean_inference_seconds"] == pytest.approx(0.00830608014292708)

    confusion = reporting.confusion_matrix()
    assert confusion is not None
    assert confusion["n"] == 2043
    diagonal = sum(confusion["matrix"][i][i] for i in range(6))
    assert diagonal / confusion["n"] == pytest.approx(0.9853157121879589)

    artifacts = reporting.artifact_sizes()
    filenames = {item["filename"] for item in artifacts}
    assert {"mobilenetv2.onnx", "baseline_knn.joblib", "baseline_linear_svm.joblib"} <= filenames


@pytest.mark.skipif(not HAS_BUNDLE, reason="results/ bundle not present")
def test_dashboard_uses_current_real_metrics(monkeypatch, tmp_path):
    import app as app_module

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "HISTORY_PATH", tmp_path / "data" / "prediction_history.csv")

    bundle = app_module._load_bundle()
    kpis = app_module._dashboard_kpis(bundle)
    for expected in ("98.53%", "98.48%", "98.50%", "98.54%", "13,599", "Epoch 10", "8.31 ms", "8.49 MB"):
        assert expected in kpis
    for stale in STALE_METRIC_LITERALS:
        assert stale not in kpis

    insights = app_module._dashboard_insights(bundle)
    assert "epoch 10" in insights
    assert "98.39%" in insights


@pytest.mark.skipif(not HAS_BUNDLE, reason="results/ bundle not present")
def test_training_findings_and_charts_reflect_the_real_run():
    records = reporting.read_training_history()
    assert records is not None and len(records) == 50
    rows = records.to_dict("records")
    charts = ui.training_curves_html(rows, 10)
    assert charts.count("<svg") >= 4
    assert "best epoch 10" in charts
    findings = ui.training_findings_html(rows, 10)
    assert "Best checkpoint · epoch 10" in findings
    assert "Stage 2 did not overtake stage 1" in findings

    confusion_html = ui.confusion_matrix_html(reporting.confusion_matrix())
    assert "2,043 test predictions" in confusion_html
    assert "98.53%" in confusion_html


def test_no_stale_metrics_in_ui_sources():
    for module_name in ("app.py", "ui.py", "theme.py"):
        source = (PROJECT_ROOT / module_name).read_text(encoding="utf-8")
        for literal in STALE_METRIC_LITERALS:
            assert literal not in source, f"{module_name} still contains {literal}"


# ---------------------------------------------------------------------------
# Static guards and environment
# ---------------------------------------------------------------------------


def _parse_module(name: str) -> ast.AST:
    path = PROJECT_ROOT / name
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _name_ids(node: ast.AST) -> set:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def test_static_guard_no_training_code_in_app_modules():
    training_calls = {"fit", "fit_transform", "fit_predict", "partial_fit", "backward", "step"}
    offenders = []
    for module_name in PRODUCT_MODULES:
        tree = _parse_module(module_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in training_calls:
                    offenders.append(f"{module_name}:{node.lineno} call .{func.attr}()")
                if isinstance(func, ast.Name) and func.id in training_calls:
                    offenders.append(f"{module_name}:{node.lineno} call {func.id}()")
            if isinstance(node, ast.Attribute) and node.attr == "optimizer":
                offenders.append(f"{module_name}:{node.lineno} uses .optimizer")
            if isinstance(node, ast.Name) and node.id == "optimizer":
                offenders.append(f"{module_name}:{node.lineno} uses optimizer")
            if isinstance(node, (ast.For, ast.While)):
                iterable = node.iter if isinstance(node, ast.For) else node.test
                epoch_names = {name for name in _name_ids(iterable) if "epoch" in name.lower()}
                if epoch_names:
                    offenders.append(f"{module_name}:{node.lineno} loop over epoch names {sorted(epoch_names)}")
    assert offenders == [], f"Training code found in application modules: {offenders}"


def test_static_guard_no_deep_learning_training_imports():
    forbidden = {"torch", "torchvision", "tensorflow", "keras"}
    offenders = []
    for module_name in PRODUCT_MODULES:
        tree = _parse_module(module_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        offenders.append(f"{module_name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    offenders.append(f"{module_name}:{node.lineno} from {node.module}")
    assert offenders == [], f"Training library imports found: {offenders}"


def test_requirements_pins_match_installed_versions():
    requirements = PROJECT_ROOT / "requirements.txt"
    pins = {}
    for raw_line in requirements.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line and "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
    expected = {"gradio", "onnxruntime", "numpy", "pillow", "scikit-learn", "joblib", "pandas"}
    assert expected <= set(pins)
    assert "torch" not in pins and "tensorflow" not in pins
    for name, pinned_version in pins.items():
        assert importlib.metadata.version(name) == pinned_version
