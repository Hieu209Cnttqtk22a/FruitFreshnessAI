"""UI callback and renderer tests for the redesigned research console.

All callbacks run against the real trained artifacts but with synthetic
images and a temporary history CSV. No Gradio server is launched and the
project data/ folder is never written.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402
import config  # noqa: E402
import history  # noqa: E402
import predict  # noqa: E402
import reporting  # noqa: E402
import ui  # noqa: E402

LABELS = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange",
]


def _gradient_rgb(width: int = 300, height: int = 400) -> Image.Image:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    red = np.tile(x, (height, 1))
    green = np.tile(y[:, None], (1, width))
    blue = ((red.astype(np.int32) + green.astype(np.int32)) // 2).astype(np.uint8)
    return Image.fromarray(np.stack([red, green, blue], axis=2))


def _write_image(tmp_path: Path, name: str = "fruit.png") -> Path:
    path = tmp_path / name
    _gradient_rgb().save(path, format="PNG")
    return path


@pytest.fixture(scope="session", autouse=True)
def loaded_models():
    bundle = predict.get_models()
    errors = bundle.get("errors") or {}
    if errors:
        pytest.fail(f"Could not load model artifacts: {errors}")
    return bundle


@pytest.fixture()
def temp_history(monkeypatch, tmp_path):
    path = tmp_path / "data" / "prediction_history.csv"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "HISTORY_PATH", path)
    return path


def _fake_result(label="fresh_apple", kind="softmax", scores=None, model="MobileNetV2"):
    if scores is None:
        if kind == "margin":
            scores = [-0.4, 0.2, 0.1, -0.2, 0.5, 0.0]
        else:
            scores = [0.8, 0.05, 0.03, 0.07, 0.03, 0.02]
    index = LABELS.index(label)
    return {
        "model": model,
        "label": label,
        "fruit": label.split("_", 1)[1].capitalize(),
        "freshness": label.split("_", 1)[0].capitalize(),
        "score": scores[index],
        "score_type": kind,
        "class_scores": scores,
        "latency_ms": 12.3,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Pure renderers
# ---------------------------------------------------------------------------


def test_ui_format_helpers():
    assert ui.fmt_int(13599) == "13,599"
    assert ui.fmt_pct(0.9853157) == "98.53%"
    assert ui.fmt_pct(98.53) == "98.53%"
    assert ui.fmt_bytes(8_899_010).endswith("MB")
    assert ui.pretty_class("fresh_apple") == "Fresh Apple"
    assert ui.fruit_of("rotten_banana") == "Banana"
    assert ui.freshness_of("fresh_orange") == "Fresh"
    assert ui.freshness_of("rotten_orange") == "Rotten"
    assert ui.score_value_text(0.37, "margin").startswith("0.3700")
    assert "not a percentage" in ui.score_value_text(0.37, "margin")


def test_ui_analysis_panel_softmax_distribution():
    panel = ui.analysis_panel_html(_fake_result(), "", LABELS)
    assert "Fresh" in panel and "Apple" in panel and "fresh_apple" in panel
    assert "Softmax model score (uncalibrated)" in panel
    assert panel.count("ff-dist-row") == 6
    assert "not a calibrated probability" in panel
    assert "food-safety" in panel


def test_ui_analysis_panel_knn_and_svm_scores():
    knn = ui.analysis_panel_html(
        _fake_result(label="rotten_banana", kind="vote_fraction", model="k-NN", scores=[0.05, 0.1, 0.05, 0.1, 0.7, 0.0]),
        "",
        LABELS,
    )
    assert "Neighbour vote distribution" in knn
    assert "rotten_banana" in knn
    assert "k=7" in knn

    svm = ui.analysis_panel_html(
        _fake_result(label="rotten_banana", kind="margin", model="Linear SVM"),
        "",
        LABELS,
    )
    assert "Linear SVM decision function" in svm
    assert "not probabilities, not percentages" in svm.lower()
    assert "%" not in re.sub(r"<[^>]+>", " ", svm)


def test_ui_analysis_panel_error_has_no_label():
    panel = ui.analysis_error_html("k-NN", "Missing artifact")
    assert "Analysis unavailable" in panel
    assert "Missing artifact" in panel
    assert "Fresh Apple" not in panel and "Rotten" not in panel


def test_ui_comparison_summary_agreement_and_disagreement():
    same = [
        {"model": name, "label": "fresh_apple", "score": 0.5, "score_type": "softmax", "latency_ms": 10.0 + index, "error": None}
        for index, name in enumerate(predict.MODEL_NAMES)
    ]
    text = ui.comparison_summary_html(same)
    assert "3/3 models agree" in text
    assert "not evidence of correctness" in text
    assert "Fastest this run" in text
    assert "three different scales" in text

    mixed = [
        dict(same[0], label="fresh_apple"),
        dict(same[1], label="rotten_apple"),
        dict(same[2], label="fresh_apple"),
    ]
    mixed_text = ui.comparison_summary_html(mixed)
    assert "Models disagree" in mixed_text

    failures = [dict(same[0]), {"model": "k-NN", "error": "load error"}, dict(same[2])]
    assert "2/3 models agree" in ui.comparison_summary_html(failures)

    cards = ui.comparison_cards_html(failures)
    assert "Error" in cards
    assert "Fresh" in cards


def test_ui_confusion_matrix_and_evidence_status():
    matrix = {
        "labels": LABELS,
        "matrix": [[10, 0, 0, 1, 0, 0], [0, 9, 0, 0, 0, 0], [0, 0, 8, 0, 0, 2], [1, 0, 0, 7, 0, 1], [0, 0, 0, 0, 9, 0], [0, 0, 1, 1, 0, 8]],
        "n": 57,
    }
    html = ui.confusion_matrix_html(matrix)
    assert "57 test predictions" in html
    assert "Fresh Apple" in html and "Rotten Orange" in html

    status = ui.evidence_status_html(
        {"missing_files": ["results/reports/test_metrics.json"], "file_status": {}, "missing_fields": [], "warnings": []},
        {},
        None,
        None,
        {},
    )
    assert "Evidence bundle incomplete" in status
    assert "does not substitute" in status

    valid = ui.evidence_status_html(
        {"missing_files": [], "file_status": {"training_summary": "invalid"}, "missing_fields": ["Missing accuracy"], "warnings": ["Inconsistent totals"]},
        {},
        None,
        None,
        {},
    )
    assert "Unreadable JSON evidence" in valid
    assert "Missing accuracy" in valid
    assert "Consistency warnings" in valid


def test_ui_history_helpers():
    empty = ui.history_empty_html()
    assert "No analysis history yet" in empty
    details = ui.record_details_html(
        {"timestamp": "2026-12-11 09:00:00", "filename": "fruit.png", "model": "k-NN", "predicted": "fresh_apple", "ground_truth": "—", "correct": "Unlabeled", "latency_ms": "8.0 ms"}
    )
    assert "Selected record" in details
    assert "fruit.png" in details
    assert "image itself is never written" in details


# ---------------------------------------------------------------------------
# Classification callbacks
# ---------------------------------------------------------------------------


def test_run_classification_generator_success(temp_history, tmp_path):
    image = _write_image(tmp_path)
    states = list(app.run_classification(str(image), "MobileNetV2"))
    assert len(states) == 2
    scanning_panel, scanning_status, _details = states[0]
    assert "ff-scanning" in scanning_panel
    assert "Analyzing" in scanning_status

    panel, status, details = states[-1]
    assert "ff-analysis" in panel
    assert "Fresh" in panel or "Rotten" in panel
    assert "Softmax model score (uncalibrated)" in panel
    assert panel.count("ff-dist-row") == 6
    assert "predicted" in status
    assert "Raw label" in details
    assert "Class order" in details


@pytest.mark.parametrize("model_name", predict.MODEL_NAMES)
def test_run_classification_all_models(temp_history, tmp_path, model_name):
    image = _write_image(tmp_path, f"{model_name.replace(' ', '_')}.png")
    states = list(app.run_classification(str(image), model_name))
    panel, status, details = states[-1]
    assert "Analysis unavailable" not in panel
    assert model_name in status
    assert "Technical details" in details


def test_run_classification_missing_and_corrupt(temp_history, tmp_path):
    states = list(app.run_classification(None, "MobileNetV2"))
    assert len(states) == 1
    assert "Analysis panel is waiting" in states[0][0]
    assert "Upload a fruit image" in states[0][1]

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not an image")
    states = list(app.run_classification(str(corrupt), "MobileNetV2"))
    panel, status, details = states[-1]
    assert "Analysis unavailable" in panel
    assert "Unreadable" not in status and "No prediction" in status
    assert "No successful prediction" in details


def test_run_classification_rejects_unknown_model(temp_history, tmp_path):
    image = _write_image(tmp_path)
    states = list(app.run_classification(str(image), "YOLO"))
    panel, status, _ = states[-1]
    assert "Analysis unavailable" in panel
    assert "Invalid model" in status


def test_margin_classification_never_mentions_percentage(temp_history, tmp_path, monkeypatch):
    image = _write_image(tmp_path)

    def _margin_result(pil_image, model_name):
        return _fake_result(label="fresh_orange", kind="margin", model="Linear SVM")

    monkeypatch.setattr(predict, "predict_one", _margin_result)
    states = list(app.run_classification(str(image), "Linear SVM"))
    panel, status, details = states[-1]
    assert "Linear SVM decision function" in panel
    plain_panel = re.sub(r"<[^>]+>", " ", panel)
    plain_details = re.sub(r"<[^>]+>", " ", details)
    assert "%" not in plain_panel
    assert "%" not in plain_details
    assert "%" not in re.sub(r"<[^>]+>", " ", status)


def test_model_unavailable_states_are_explicit():
    health = ui.model_health_html([
        {
            "name": "MobileNetV2",
            "ok": False,
            "error": "Missing ONNX artifact",
            "artifact": "mobilenetv2.onnx",
            "artifact_bytes_text": "—",
            "f1_text": "—",
            "score_kind": "softmax model score (uncalibrated)",
        }
    ])
    assert "Unavailable" in health
    assert "Missing ONNX artifact" in health
    assert "Ready" not in health

    topbar = ui.topbar_html(
        {"MobileNetV2": {"ok": False, "error": "missing"}, "k-NN": {"ok": True}, "Linear SVM": {"ok": True}}
    )
    assert "2/3 models ready" in topbar
    assert "3/3 models ready" not in topbar


def test_run_classification_model_error(temp_history, tmp_path, monkeypatch):
    image = _write_image(tmp_path)

    def _error_result(pil_image, model_name):
        return {"model": model_name, "label": None, "score": None, "score_type": None, "class_scores": None, "latency_ms": None, "error": "Missing ONNX artifact"}

    monkeypatch.setattr(predict, "predict_one", _error_result)
    states = list(app.run_classification(str(image), "MobileNetV2"))
    panel, status, details = states[-1]
    assert "Analysis unavailable" in panel
    assert "Missing ONNX artifact" in panel
    assert "No prediction" in status
    assert "Fresh" not in panel and "Rotten" not in panel


def test_clear_classification_outputs():
    panel, status, details = app._clear_classification()
    assert "Analysis panel is waiting" in panel
    assert "changed" in status.lower()
    assert "No successful prediction" in details


# ---------------------------------------------------------------------------
# Comparison callbacks
# ---------------------------------------------------------------------------


def test_run_comparison_flow(temp_history, tmp_path):
    image = _write_image(tmp_path)
    cards, summary, rows = app.run_comparison(str(image))
    assert cards.count("ff-compare-card") == 3
    assert len(rows) == 3
    assert [row[0] for row in rows] == predict.MODEL_NAMES
    assert all(len(row) == len(app.COMPARE_HEADERS) for row in rows)
    assert ("agree" in summary) or ("disagree" in summary)
    assert "not evidence of correctness" in summary
    assert "three different scales" in summary

    states = app.run_comparison(None)
    assert states[2] == []
    assert "Upload the shared image" in states[1]

    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"bad")
    cards, summary, rows = app.run_comparison(str(corrupt))
    assert cards.count("Error") == 3
    assert all(row[5].startswith("Error:") for row in rows)


# ---------------------------------------------------------------------------
# Testing and history callbacks
# ---------------------------------------------------------------------------


def test_run_testing_unlabeled_then_labeled(temp_history, tmp_path):
    image = _write_image(tmp_path)
    out = app.run_testing(str(image), app.ALL_MODELS, app.GT_UNKNOWN)
    assert len(out) == 11
    rows, table_update, records, file_value, status, stats, empty_update, details, *_rest = out
    assert len(rows) == 3
    assert all(row[5] == history.OUTCOME_UNLABELED for row in rows)
    assert all(row[6] == "Saved" for row in rows)
    assert "3 record(s)" in status
    assert "Unlabeled" in status
    assert isinstance(table_update, dict) and table_update.get("visible") is True
    assert Path(file_value) == temp_history.resolve()
    assert len(records) == 3
    assert "Labeled accuracy" in stats

    expected_label = predict.predict_one(_gradient_rgb(), "MobileNetV2")["label"]
    out = app.run_testing(str(image), "MobileNetV2", expected_label)
    rows = out[0]
    assert len(rows) == 1
    assert rows[0][5] == history.OUTCOME_CORRECT
    assert "Ground truth" in out[4]
    frame = history.read_history()
    assert len(frame) == 4
    assert frame.iloc[-1]["correct"] == "True"


def test_run_testing_errors_do_not_save(temp_history, tmp_path):
    out = app.run_testing(None, app.ALL_MODELS, app.GT_UNKNOWN)
    assert len(out) == 11 and out[0] == []
    assert history.read_history().empty

    corrupt = tmp_path / "bad.jpg"
    corrupt.write_bytes(b"bad")
    out = app.run_testing(str(corrupt), app.ALL_MODELS, app.GT_UNKNOWN)
    assert out[0] == []
    assert "Nothing was saved" in out[4]
    assert history.read_history().empty


def test_history_filter_reload_and_clear(temp_history):
    history.append_record("apple.png", "MobileNetV2", "fresh_apple", "fresh_apple", 10.0)
    history.append_record("banana.png", "k-NN", "fresh_banana", "rotten_banana", 8.0)
    history.append_record("orange.png", "MobileNetV2", "fresh_orange", None, 3.0)

    table, records, stats, empty, details = app.apply_history_filters("banana", history.FILTER_ALL, history.FILTER_ALL)
    assert len(records) == 1
    assert records[0]["filename"] == "banana.png"
    assert "Incorrect" in records[0]["correct"]
    assert table.get("visible") is True

    cleared = app.clear_history_filters()
    assert len(cleared) == 8
    assert cleared[0]["value"] == ""
    assert cleared[1]["value"] == history.FILTER_ALL
    assert cleared[4] is not None

    reloaded = app.reload_history("", history.FILTER_ALL, history.FILTER_ALL)
    assert len(reloaded) == 7
    assert "3" in reloaded[3]

    class _Event:
        index = 0

    detail = app.show_history_details(_Event(), records)
    assert "banana.png" in detail


def test_clear_history_requires_confirmation(temp_history):
    history.append_record("apple.png", "MobileNetV2", "fresh_apple", None, 10.0)

    cancelled = app.clear_history_action(False)
    assert len(cancelled) == 8
    assert "cancelled" in cancelled[6].lower()
    assert len(history.read_history()) == 1

    cleared = app.clear_history_action(True)
    assert len(cleared) == 8
    assert "Local history cleared" in cleared[6]
    assert history.read_history().empty


def test_image_change_and_remove_callbacks(temp_history, tmp_path):
    image = _write_image(tmp_path)
    outputs = app._on_image_change(str(image))
    assert len(outputs) == 11
    assert "Ready to analyze" in outputs[0]
    assert isinstance(outputs[4], dict) and outputs[4].get("visible") is True
    assert outputs[7] == []
    assert outputs[9] == []

    empty = app._on_image_change(None)
    assert len(empty) == 11
    assert "One fruit per image" in empty[0]
    assert empty[4].get("visible") is False

    removed = app.remove_image()
    assert len(removed) == 12
    assert removed[0] == {"__type__": "update", "value": None}


def test_invalid_image_file_info(tmp_path):
    corrupt = tmp_path / "bad.jpg"
    corrupt.write_bytes(b"bad")
    info = app._file_info(str(corrupt))
    assert info["ok"] is False
    assert info["filename"] == "bad.jpg"


# ---------------------------------------------------------------------------
# Evidence refresh
# ---------------------------------------------------------------------------


def test_refresh_evidence_with_empty_results(monkeypatch, temp_history, tmp_path):
    results = tmp_path / "empty_results"
    results.mkdir()
    monkeypatch.setattr(config, "RESULTS_DIR", results)

    values = app.refresh_evidence()
    assert len(values) == 25
    assert "Not available" in values[0] or "No verified value" in values[0]
    assert "Evidence bundle incomplete" in values[13]
    assert "No training was performed" in values[-1]
    for path in values[4:10]:
        assert path is None or str(path).endswith(".png")
    assert values[21] is None or str(values[21]).endswith(".png")


@pytest.mark.skipif(not (PROJECT_ROOT / "results" / "reports" / "test_metrics.json").is_file(), reason="results/ bundle not present")
def test_refresh_evidence_with_real_bundle(temp_history):
    values = app.refresh_evidence()
    assert len(values) == 25
    kpis = values[0]
    assert "98.53%" in kpis and "13,599" in kpis and "Epoch 10" in kpis
    assert "98.76%" not in kpis
    assert "Evidence bundle complete" in values[13]
    findings = values[11]
    assert "Best checkpoint · epoch 10" in findings
    runtime = values[21]
    assert runtime is not None and Path(runtime).is_file()
    for path in values[4:10]:
        assert path is None or (Path(path).is_file() and Path(path).suffix.lower() == ".png")
    assert "No training was performed" in values[-1]
