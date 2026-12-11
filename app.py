"""FruitFreshnessAI - premium research console around the trained artifacts.

The module only formats verified evidence and wires callbacks to config.py,
predict.py, reporting.py and history.py. It never trains, rewrites checkpoints
or invents metrics. The interface language is English by design brief.
"""

import time
from datetime import datetime
from pathlib import Path

import gradio as gr
from PIL import Image

import config
import history
import predict
import reporting
import theme
import ui

def _html(value, **kwargs):
    """Render custom HTML without Gradio's prose/button default CSS."""
    kwargs.setdefault("apply_default_css", False)
    kwargs.setdefault("padding", False)
    return gr.HTML(value, **kwargs)


APP_TITLE = theme.APP_TITLE
APP_SUBTITLE = theme.APP_SUBTITLE
GT_UNKNOWN = "Unknown"
ALL_MODELS = "All three models"

COMPARE_HEADERS = [
    "Model",
    "Predicted class",
    "Score type",
    "Score value",
    "Latency (ms)",
    "Status",
]
TESTING_HEADERS = [
    "Model",
    "Predicted class",
    "Score type",
    "Score value",
    "Latency (ms)",
    "Outcome",
    "Status",
]
HISTORY_DISPLAY_HEADERS = [
    "Timestamp",
    "File",
    "Model",
    "Predicted",
    "Ground truth",
    "Outcome",
    "Latency (ms)",
]
HISTORY_COLUMNS = list(history.COLUMNS)

CHART_SPECS = [
    ("accuracy_curve", "Accuracy by epoch"),
    ("loss_curve", "Loss by epoch"),
    ("f1_curve", "Validation macro F1"),
    ("confusion_matrix", "Confusion matrix"),
    ("class_distribution", "Class distribution"),
    ("per_class_metrics", "Per-class metrics"),
    ("model_comparison_chart", "Model comparison"),
]

FALLBACK_CLASS_NAMES = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange",
]

MODEL_SCORE_KIND = {
    "MobileNetV2": "softmax model score (uncalibrated)",
    "k-NN": "neighbour vote share",
    "Linear SVM": "signed decision margin",
}

APP_THEME = gr.themes.Base()


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _safe_call(func, default, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception:
        return default


def _frame_records(frame):
    if frame is None:
        return []
    try:
        return [record for record in frame.fillna("").to_dict("records")]
    except Exception:
        return []


def _class_names():
    cfg = _safe_call(config.load_model_config, None)
    if isinstance(cfg, dict) and isinstance(cfg.get("class_names"), list) and cfg["class_names"]:
        return list(cfg["class_names"])
    return list(FALLBACK_CLASS_NAMES)


def _load_image(path):
    if not path:
        return None, "No image selected."
    try:
        with Image.open(path) as image:
            image.load()
            return image.copy().convert("RGB"), None
    except Exception as exc:
        return None, f"Could not read the image: {exc}"


def _file_info(path):
    if not path:
        return None
    try:
        stat = Path(path).stat()
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format or "Image"
        return {
            "ok": True,
            "filename": Path(path).name,
            "format": image_format,
            "width": int(width),
            "height": int(height),
            "size_bytes": stat.st_size,
            "size_text": ui.fmt_bytes(stat.st_size),
        }
    except Exception as exc:
        return {
            "ok": False,
            "filename": Path(str(path)).name,
            "format": None,
            "width": None,
            "height": None,
            "size_bytes": None,
            "size_text": None,
            "error": str(exc) or "The file could not be opened.",
        }


def _card_value(bundle, key):
    cards = bundle.get("cards") if isinstance(bundle, dict) else None
    return (cards or {}).get(key)


def _load_bundle():
    summary = _safe_call(reporting.get_summary, {}) or {}
    charts = _safe_call(reporting.existing_chart_paths, {}) or {}
    comparison_frame = _safe_call(reporting.read_comparison, None)
    report_frame = _safe_call(reporting.read_classification_report, None)
    examples = _safe_call(reporting.prediction_example_paths, {}) or {}
    training_frame = _safe_call(reporting.read_training_history, None)
    training_records = _frame_records(training_frame)
    extended = _safe_call(reporting.extended_test_metrics, {}) or {}
    artifacts = _safe_call(reporting.artifact_sizes, []) or []
    extra_charts = _safe_call(reporting.extra_chart_paths, {}) or {}
    statuses = _safe_call(predict.model_status, {}) or {}
    return {
        "summary": summary,
        "cards": summary.get("cards") if isinstance(summary.get("cards"), dict) else {},
        "class_counts": summary.get("class_counts") if isinstance(summary.get("class_counts"), list) else [],
        "charts": charts,
        "comparison_frame": comparison_frame,
        "comparison_rows": _frame_records(comparison_frame),
        "report_frame": report_frame,
        "report_rows": _frame_records(report_frame),
        "examples": examples,
        "training_records": training_records,
        "extended": extended,
        "confusion": _safe_call(reporting.confusion_matrix, None),
        "original_only": _safe_call(reporting.read_original_only_metrics, None),
        "training_config": _safe_call(reporting.read_training_config, None),
        "audit": _safe_call(reporting.read_group_split_audit, None),
        "environment": _safe_call(reporting.read_environment, None),
        "artifacts": artifacts,
        "extra_charts": extra_charts,
        "statuses": statuses,
        "class_names": _class_names(),
        "model_config": _safe_call(config.load_model_config, {}) or {},
    }


def _artifact_map(artifacts):
    return {
        item.get("filename"): item.get("bytes")
        for item in artifacts or []
        if isinstance(item, dict) and item.get("filename")
    }


def _health_models(bundle):
    comparison = {str(row.get("model")): row for row in bundle["comparison_rows"]}
    artifacts = _artifact_map(bundle["artifacts"])
    models = []
    for name in predict.MODEL_NAMES:
        info = bundle["statuses"].get(name) if isinstance(bundle["statuses"], dict) else {}
        info = info if isinstance(info, dict) else {}
        artifact_name = ui.MODEL_ARTIFACT.get(name)
        row = comparison.get(name) or {}
        models.append(
            {
                "name": name,
                "ok": bool(info.get("ok")),
                "error": info.get("error"),
                "artifact": artifact_name,
                "artifact_bytes_text": ui.fmt_bytes(artifacts.get(artifact_name)),
                "f1_text": ui.fmt_pct(row.get("test_f1_macro")),
                "score_kind": MODEL_SCORE_KIND.get(name),
            }
        )
    return models


def _percent_parts(value):
    number = ui.safe_float(value)
    if number is None:
        return None, None
    if 0.0 <= number <= 1.0:
        number *= 100.0
    return f"{number:.2f}%", number


def _dashboard_kpis(bundle):
    cards = bundle["cards"]
    extended = bundle["extended"]
    artifacts = _artifact_map(bundle["artifacts"])

    test_count_text = ui.fmt_int(cards.get("test_count"))

    def pct_card(label, value, icon_name, tone, tip, sub):
        text, number = _percent_parts(value)
        if number is None:
            return ui.kpi_card(label, ui.UNKNOWN, icon_name=icon_name, tone=tone, tip=tip, sub="No verified value in the evidence files.")
        return ui.kpi_card(label, text, icon_name=icon_name, tone=tone, tip=tip, sub=sub, count=number, decimals=2, suffix="%")

    accuracy = extended.get("accuracy") if extended.get("accuracy") is not None else cards.get("test_accuracy")
    macro_f1 = extended.get("macro_f1") if extended.get("macro_f1") is not None else cards.get("test_macro_f1")
    macro_precision = extended.get("macro_precision")
    macro_recall = extended.get("macro_recall")
    weighted_f1 = extended.get("weighted_f1")
    train = ui.safe_int(cards.get("train_count"))
    val = ui.safe_int(cards.get("val_count"))
    test = ui.safe_int(cards.get("test_count"))
    dataset_total = train + val + test if None not in (train, val, test) else None
    best_epoch = ui.safe_int(cards.get("best_epoch"))
    best_val = extended.get("best_validation_macro_f1")
    mean_seconds = ui.safe_float(extended.get("mean_inference_seconds"))
    onnx_bytes = ui.safe_float(artifacts.get("mobilenetv2.onnx"))

    kpis = [
        pct_card(
            "Test accuracy", accuracy, "target", "", 
            f"Top-1 accuracy on the {test_count_text}-image held-out test split, which includes offline-augmented variants.",
            "Held-out test split",
        ),
        pct_card(
            "Macro F1", macro_f1, "analytics", "",
            "Unweighted mean F1 across the six classes. This is also the checkpoint-selection metric.",
            "Unweighted across 6 classes",
        ),
        pct_card(
            "Macro precision", macro_precision, "compare", "cyan",
            "Unweighted mean precision across the six classes.",
            "Unweighted across 6 classes",
        ),
        pct_card(
            "Macro recall", macro_recall, "scan", "cyan",
            "Unweighted mean recall across the six classes.",
            "Unweighted across 6 classes",
        ),
        pct_card(
            "Weighted F1", weighted_f1, "layers", "violet",
            "Support-weighted F1 from the classification report; larger classes carry more weight.",
            "Support-weighted",
        ),
        ui.kpi_card(
            "Best checkpoint", f"Epoch {best_epoch}" if best_epoch is not None else ui.UNKNOWN,
            icon_name="target", tone="orange",
            tip="Checkpoint with the highest validation macro F1. The final epoch is not automatically selected.",
            sub=f"Validation macro F1 {ui.fmt_pct(best_val)}" if best_val is not None else "Selected on validation macro F1",
            count=best_epoch, decimals=0, prefix="Epoch ", accent=True,
        ),
        ui.kpi_card(
            "Dataset images", ui.fmt_int(dataset_total), icon_name="database", tone="",
            tip="Canonical images after SHA-256 deduplication; train, validation and test are source-group disjoint.",
            sub=(
                f"{ui.fmt_int(train)} train · {ui.fmt_int(val)} validation · {ui.fmt_int(test)} test"
                if dataset_total is not None else "Split counts not available"
            ),
            count=dataset_total, decimals=0,
        ),
        ui.kpi_card(
            "Mean test inference",
            f"{mean_seconds * 1000:.2f} ms" if mean_seconds is not None else ui.UNKNOWN,
            icon_name="clock", tone="cyan", value_sm=True,
            tip="Mean per-image inference time measured during test evaluation on the training host.",
            sub="Measured during evaluation",
            count=(mean_seconds * 1000) if mean_seconds is not None else None, decimals=2, suffix=" ms",
        ),
    ]
    if onnx_bytes is not None:
        kpis.append(
            ui.kpi_card(
                "Deployed model size", ui.fmt_bytes(onnx_bytes), icon_name="cpu", tone="orange", value_sm=True,
                tip="Size of the ONNX artifact actually loaded by the application.",
                sub="mobilenetv2.onnx",
                count=onnx_bytes / (1024 ** 2), decimals=2, suffix=" MB",
            )
        )
    return ui.kpi_grid(kpis)


def _dashboard_insights(bundle):
    records = bundle["training_records"]
    items = []
    valid = [record for record in records if ui.safe_float(record.get("val_macro_f1")) is not None]
    if valid:
        best = max(valid, key=lambda record: ui.safe_float(record.get("val_macro_f1")) or -1)
        final = valid[-1]
        items.append(
            {
                "icon": "target",
                "title": f"Best checkpoint · epoch {ui.safe_int(best.get('global_epoch'))}",
                "body": (
                    f"Validation macro F1 reached <b>{ui.fmt_pct(best.get('val_macro_f1'))}</b> and selected the deployed checkpoint. "
                    f"The final epoch recorded <b>{ui.fmt_pct(final.get('val_macro_f1'))}</b>; fine-tuning did not overtake the head stage."
                ),
            }
        )
    audit = bundle["audit"] if isinstance(bundle["audit"], dict) else {}
    cards = bundle["cards"]
    items.append(
        {
            "icon": "database",
            "title": "Group-disjoint evidence",
            "body": (
                f"<b>{ui.fmt_int((ui.safe_int(cards.get('train_count')) or 0) + (ui.safe_int(cards.get('val_count')) or 0) + (ui.safe_int(cards.get('test_count')) or 0))}</b> canonical images, "
                f"<b>{ui.fmt_int(audit.get('inferred_base_image_groups'))}</b> source groups, zero shared SHA-256 across splits. "
                "Filename-inferred groups are not verified physical fruit specimens."
            ),
        }
    )
    comparison = {str(row.get("model")): row for row in bundle["comparison_rows"]}
    mobile_train = ui.safe_int((comparison.get("MobileNetV2") or {}).get("n_train_used"))
    baseline_train = ui.safe_int((comparison.get("k-NN") or {}).get("n_train_used"))
    items.append(
        {
            "icon": "analytics",
            "title": "Benchmark fairness",
            "body": (
                f"MobileNetV2 trained on <b>{ui.fmt_int(mobile_train)}</b> images; the baselines on <b>{ui.fmt_int(baseline_train)}</b>. "
                "The test split is shared but the training budgets are not — this comparison is transparent, not budget-matched."
            ),
        }
    )
    items.append(
        {
            "icon": "info",
            "title": "Scores are not probabilities",
            "body": (
                "Softmax scores, neighbour vote shares and SVM margins live on three different scales. "
                "The console never converts a margin into a percentage and never treats agreement as correctness."
            ),
        }
    )
    return ui.insight_cards_html(items)


def _comparison_blocks(bundle):
    rows = bundle["comparison_rows"]
    extra = bundle.get("extra_charts") or {}
    figures = {
        "comparison": (bundle.get("charts") or {}).get("model_comparison_chart"),
        "per_class": (bundle.get("charts") or {}).get("per_class_metrics"),
        "confusion": (bundle.get("charts") or {}).get("confusion_matrix"),
        "sizes": extra.get("model_sizes"),
        "original": extra.get("original_vs_augmented"),
        "confidence": extra.get("confidence_distribution"),
    }
    return {
        "overview": ui.benchmark_model_cards(rows),
        "figures": figures,
    }


def _training_kpis(bundle):
    cards = bundle["cards"]
    extended = bundle["extended"]
    accuracy = extended.get("accuracy") if extended.get("accuracy") is not None else cards.get("test_accuracy")
    macro_f1 = extended.get("macro_f1") if extended.get("macro_f1") is not None else cards.get("test_macro_f1")
    train = ui.safe_int(cards.get("train_count"))
    val = ui.safe_int(cards.get("val_count"))
    test = ui.safe_int(cards.get("test_count"))
    dataset_total = train + val + test if None not in (train, val, test) else None
    best_epoch = ui.safe_int(cards.get("best_epoch"))
    best_val = extended.get("best_validation_macro_f1")
    total_epochs = ui.safe_int(cards.get("total_epochs"))
    head_epochs = ui.safe_int(cards.get("head_epochs"))
    finetune_epochs = ui.safe_int(cards.get("finetune_epochs"))
    return ui.kpi_grid([
        ui.kpi_card(
            "Test accuracy / macro F1",
            f"{ui.fmt_pct(accuracy)} / {ui.fmt_pct(macro_f1)}",
            icon_name="target", value_sm=True,
            tip="Metrics computed on the held-out test split, not on any uploaded image.",
            sub="Held-out test split",
        ),
        ui.kpi_card(
            "Best checkpoint", f"Epoch {best_epoch}" if best_epoch is not None else ui.UNKNOWN,
            icon_name="analytics", tone="orange",
            tip="Selected by validation macro F1 during the 50-epoch run.",
            sub=f"Validation macro F1 {ui.fmt_pct(best_val)}" if best_val is not None else "",
            count=best_epoch, decimals=0, prefix="Epoch ", accent=True,
        ),
        ui.kpi_card(
            "Dataset images", ui.fmt_int(dataset_total), icon_name="database",
            sub=f"{ui.fmt_int(train)} / {ui.fmt_int(val)} / {ui.fmt_int(test)} train · val · test",
            count=dataset_total, decimals=0,
        ),
        ui.kpi_card(
            "Epochs completed", ui.fmt_int(total_epochs), icon_name="clock", tone="cyan",
            sub=f"{ui.fmt_int(head_epochs)} head + {ui.fmt_int(finetune_epochs)} fine-tune",
            count=total_epochs, decimals=0,
        ),
    ])


def _training_blocks(bundle):
    cards = bundle["cards"]
    head_epochs = ui.safe_int(cards.get("head_epochs"))
    return {
        "kpis": _training_kpis(bundle),
        "findings": ui.training_findings_html(bundle["training_records"], head_epochs),
        "dataset": ui.dataset_composition_html(bundle["class_counts"]),
        "evidence": ui.evidence_status_html(
            bundle["summary"],
            bundle["charts"],
            bundle["comparison_frame"],
            bundle["report_frame"],
            bundle["examples"],
        ),
    }


def _evidence_views(bundle):
    dashboard = {
        "kpis": _dashboard_kpis(bundle),
        "health": ui.model_health_html(_health_models(bundle)),
        "insights": _dashboard_insights(bundle),
    }
    return dashboard, _comparison_blocks(bundle), _training_blocks(bundle)


# ---------------------------------------------------------------------------
# History helpers
# ---------------------------------------------------------------------------

def _history_records(frame):
    if frame is None:
        return [], []
    try:
        raw_records = frame.fillna("").to_dict("records")
    except Exception:
        return [], []
    rows = []
    records = []
    for record in raw_records:
        ground_truth = history.display_ground_truth(record.get("ground_truth"))
        outcome = history.display_correct(record.get("correct"))
        row = [
            str(record.get("timestamp", "")),
            str(record.get("filename", "")),
            str(record.get("model", "")),
            str(record.get("predicted", "")),
            ground_truth,
            outcome,
            ui.fmt_ms(record.get("latency_ms")) if str(record.get("latency_ms") or "").strip() else "—",
        ]
        rows.append(row)
        records.append(
            {
                "timestamp": row[0],
                "filename": row[1],
                "model": row[2],
                "predicted": row[3],
                "ground_truth": row[4],
                "correct": row[5],
                "latency_ms": row[6],
            }
        )
    return rows, records


def _history_payload(frame):
    rows, records = _history_records(frame)
    stats = _safe_call(history.accuracy_stats, {}, frame) or {}
    file_value = _safe_call(history.export_csv_path, None)
    return {
        "rows": rows,
        "records": records,
        "stats": ui.history_stats_html(stats),
        "file": file_value,
        "table": gr.update(value=rows, visible=bool(rows)),
        "empty": gr.update(visible=not rows),
        "details": ui.record_details_html(None),
    }


def _history_snapshot():
    return _history_payload(_safe_call(history.read_history, None))


def _filtered_history(query, model_filter, outcome_filter):
    frame = _safe_call(history.read_history, None)
    try:
        filtered = history.filter_records(frame, model=model_filter, outcome=outcome_filter)
        filtered = history.search_records(filtered, query)
    except Exception:
        filtered = frame
    return _history_payload(filtered)


# ---------------------------------------------------------------------------
# Classification callbacks
# ---------------------------------------------------------------------------

def _details_reset():
    return ui.fold("Technical details", "<p>No successful prediction to detail yet.</p>")


def _classification_status(result=None, state="idle", model_name=""):
    if state == "scanning":
        return (
            '<div class="ff-status-line"><span class="ff-spinner"></span>'
            f"Analyzing the shared image with <b>{ui.esc(model_name)}</b>…</div>"
        )
    if state == "changed":
        return ui.callout("The image or model changed. Run classification again; the app never infers automatically.", tone="info", icon_name="info")
    if state == "missing":
        return ui.callout("Upload a fruit image in the workspace, choose a model and run classification.", tone="info", icon_name="upload")
    if state == "error":
        return ui.callout(f"<b>No prediction.</b> {ui.esc((result or {}).get('error') or 'The model did not return a label.')}", tone="danger", icon_name="alert")
    if isinstance(result, dict) and result.get("label"):
        return ui.callout(
            f"<b>{ui.esc(result.get('model'))}</b> predicted <b>{ui.esc(ui.pretty_class(result.get('label')))}</b>. "
            "The score is a model output, not accuracy.",
            tone="ok", icon_name="check",
        )
    return ui.callout("Upload a fruit image in the workspace, choose a model and run classification.", tone="info", icon_name="upload")


def run_classification(image_path, model_name):
    if not image_path:
        yield ui.empty_analysis_html(), _classification_status(state="missing"), _details_reset()
        return
    pil_image, error = _load_image(image_path)
    if error or pil_image is None:
        message = error or "Could not read the image."
        yield ui.analysis_error_html(str(model_name or "Model"), message), _classification_status({"error": message}, state="error"), _details_reset()
        return
    if model_name not in predict.MODEL_NAMES:
        message = "Invalid model selection. Choose MobileNetV2, k-NN or Linear SVM."
        yield ui.analysis_error_html(str(model_name or "Model"), message), _classification_status({"error": message}, state="error"), _details_reset()
        return
    thumbnail = ui.image_data_uri(pil_image)
    started = time.perf_counter()
    yield (
        ui.scanning_panel_html(thumbnail, str(model_name)),
        _classification_status(state="scanning", model_name=str(model_name)),
        _details_reset(),
    )
    try:
        result = predict.predict_one(pil_image, str(model_name))
    except Exception as exc:
        result = {"model": model_name, "error": f"Unexpected inference error: {exc}"}
    elapsed = time.perf_counter() - started
    if elapsed < 0.4:
        time.sleep(0.4 - elapsed)
    if not isinstance(result, dict):
        result = {"model": model_name, "error": "The model returned no result."}
    file_info = _file_info(image_path)
    final_panel = ui.analysis_panel_html(result, thumbnail, _class_names())
    details = ui.technical_details_html(result, _class_names(), file_info)
    state = "success" if result.get("label") and not result.get("error") else "error"
    yield final_panel, _classification_status(result, state=state), details


def _on_image_change(image_path):
    info = _file_info(image_path) if image_path else None
    upload_meta = ui.upload_meta_html(info)
    return (
        upload_meta,
        ui.empty_analysis_html(),
        _classification_status(state="changed" if image_path else "missing"),
        _details_reset(),
        gr.update(value=image_path, visible=bool(image_path)),
        ui.comparison_placeholder_html(),
        ui.callout("The shared image changed. Run the three-model comparison to analyze the current image.", tone="info", icon_name="info"),
        [],
        gr.update(value=image_path, visible=bool(image_path)),
        [],
        _classification_status(state="changed" if image_path else "missing"),
    )


def remove_image():
    return (gr.update(value=None),) + _on_image_change(None)


def _clear_classification():
    return (
        ui.empty_analysis_html(),
        _classification_status(state="changed"),
        _details_reset(),
    )


# ---------------------------------------------------------------------------
# Comparison callbacks
# ---------------------------------------------------------------------------

def run_comparison(image_path):
    if not image_path:
        return (
            ui.comparison_placeholder_html(),
            ui.callout("Upload the shared image first, then run the three-model comparison.", tone="info", icon_name="upload"),
            [],
        )
    pil_image, error = _load_image(image_path)
    if error or pil_image is None:
        message = error or "Could not read the image."
        results = [{"model": name, "error": message} for name in predict.MODEL_NAMES]
        return ui.comparison_cards_html(results), ui.callout(f"<b>Unreadable image.</b> {ui.esc(message)}", tone="danger", icon_name="alert"), ui.comparison_table_rows(results)
    try:
        results = predict.predict_all(pil_image)
    except Exception as exc:
        results = [{"model": name, "error": f"Comparison error: {exc}"} for name in predict.MODEL_NAMES]
    return ui.comparison_cards_html(results), ui.comparison_summary_html(results), ui.comparison_table_rows(results)


# ---------------------------------------------------------------------------
# Testing and history callbacks
# ---------------------------------------------------------------------------

def _testing_status(message_html, tone="info", icon_name="info"):
    return ui.callout(message_html, tone=tone, icon_name=icon_name)


def run_testing(image_path, model_choice, ground_truth):
    snapshot = _history_snapshot()
    if not image_path:
        return (
            [], snapshot["table"], snapshot["records"], snapshot["file"],
            _testing_status("Select the shared image before testing.", "info", "upload"),
            snapshot["stats"], snapshot["empty"], snapshot["details"],
            gr.update(value=""),
            gr.update(value=history.FILTER_ALL),
            gr.update(value=history.FILTER_ALL),
        )
    pil_image, error = _load_image(image_path)
    if error or pil_image is None:
        message = error or "Could not read the image."
        return (
            [], snapshot["table"], snapshot["records"], snapshot["file"],
            _testing_status(f"<b>Unreadable image.</b> {ui.esc(message)} Nothing was saved.", "danger", "alert"),
            snapshot["stats"], snapshot["empty"], snapshot["details"],
            gr.update(value=""),
            gr.update(value=history.FILTER_ALL),
            gr.update(value=history.FILTER_ALL),
        )
    truth = None
    if ground_truth and ground_truth != GT_UNKNOWN:
        truth = str(ground_truth).strip() or None
    if model_choice == ALL_MODELS:
        try:
            results = predict.predict_all(pil_image)
        except Exception as exc:
            results = [{"model": name, "error": f"Inference error: {exc}"} for name in predict.MODEL_NAMES]
    elif model_choice in predict.MODEL_NAMES:
        try:
            results = [predict.predict_one(pil_image, str(model_choice))]
        except Exception as exc:
            results = [{"model": model_choice, "error": f"Inference error: {exc}"}]
    else:
        return (
            [], snapshot["table"], snapshot["records"], snapshot["file"],
            _testing_status("Choose a valid model option before testing.", "danger", "alert"),
            snapshot["stats"], snapshot["empty"], snapshot["details"],
            gr.update(value=""),
            gr.update(value=history.FILTER_ALL),
            gr.update(value=history.FILTER_ALL),
        )

    filename = Path(str(image_path)).name
    rows = []
    saved = 0
    failed = 0
    save_errors = []
    for result in results or []:
        if isinstance(result, dict) and not result.get("error") and result.get("label"):
            outcome = (
                history.OUTCOME_UNLABELED
                if truth is None
                else (history.OUTCOME_CORRECT if result["label"] == truth else history.OUTCOME_WRONG)
            )
            row = [
                str(result.get("model")),
                str(result.get("label")),
                ui.score_label(result.get("score_type")),
                ui.score_value_text(result.get("score"), result.get("score_type")),
                ui.fmt_ms(result.get("latency_ms")),
                outcome,
                "Saved",
            ]
            try:
                history.append_record(
                    filename=filename,
                    model=result.get("model"),
                    predicted=result["label"],
                    ground_truth=truth,
                    latency_ms=result.get("latency_ms"),
                )
                saved += 1
            except Exception as exc:
                row[-1] = f"History error: {exc}"
                save_errors.append(str(exc))
                failed += 1
        else:
            error = (result or {}).get("error") if isinstance(result, dict) else None
            row = [
                str((result or {}).get("model") or "—"),
                "—", "—", "—", "—", "—",
                f"Error: {error or 'no predicted label'}",
            ]
            failed += 1
        rows.append(row)

    snapshot = _history_snapshot()
    status_parts = [f"Image <code>{ui.esc(filename)}</code>: saved {saved} record(s), {failed} not saved."]
    if truth is None:
        status_parts.append("No ground truth was provided, so outcomes are recorded as <b>Unlabeled</b> and excluded from labeled accuracy.")
    else:
        status_parts.append(f"Ground truth <code>{ui.esc(truth)}</code> applies to every row for this image.")
    if save_errors:
        status_parts.append(f"CSV write error: {ui.esc(save_errors[0])}")
    tone = "ok" if saved else "warn"
    if saved:
        gr.Info(f"Saved {saved} history record(s).")
    else:
        gr.Warning("No prediction could be saved.")
    return (
        rows,
        snapshot["table"],
        snapshot["records"],
        snapshot["file"],
        _testing_status(" ".join(status_parts), tone, "check" if saved else "alert"),
        snapshot["stats"],
        snapshot["empty"],
        snapshot["details"],
        gr.update(value=""),
        gr.update(value=history.FILTER_ALL),
        gr.update(value=history.FILTER_ALL),
    )


def reload_history(query, model_filter, outcome_filter):
    payload = _filtered_history(query, model_filter, outcome_filter)
    stamp = datetime.now().strftime("%H:%M:%S")
    status = _testing_status(
        f"History reloaded at {stamp}: <b>{len(payload['rows'])}</b> matching record(s).",
        "info",
        "refresh",
    )
    return (
        payload["table"],
        payload["records"],
        payload["file"],
        status,
        payload["stats"],
        payload["empty"],
        payload["details"],
    )


def apply_history_filters(query, model_filter, outcome_filter):
    payload = _filtered_history(query, model_filter, outcome_filter)
    return payload["table"], payload["records"], payload["stats"], payload["empty"], payload["details"]


def clear_history_filters():
    payload = _history_snapshot()
    return (
        gr.update(value=""),
        gr.update(value=history.FILTER_ALL),
        gr.update(value=history.FILTER_ALL),
        payload["table"],
        payload["records"],
        payload["stats"],
        payload["empty"],
        payload["details"],
    )


def show_history_details(evt: gr.SelectData, records):
    index = evt.index
    if isinstance(index, (list, tuple)):
        index = index[0] if index else None
    try:
        position = int(index)
    except (TypeError, ValueError):
        return ui.record_details_html(None)
    if isinstance(records, list) and 0 <= position < len(records):
        return ui.record_details_html(records[position])
    return ui.record_details_html(None)


def clear_history_action(confirmed):
    if not confirmed:
        gr.Warning("Tick the confirmation box before deleting the local history.")
        return (
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(),
            _testing_status("Deletion cancelled: confirmation was not checked.", "warn", "alert"),
            gr.update(value=False),
        )
    removed = _safe_call(history.clear_history, 0)
    gr.Info(f"Deleted {removed} local history record(s).")
    payload = _history_snapshot()
    return (
        payload["table"],
        payload["records"],
        payload["file"],
        payload["stats"],
        payload["empty"],
        payload["details"],
        _testing_status(f"Local history cleared. <b>{removed}</b> record(s) removed; the CSV header is preserved.", "ok", "check"),
        gr.update(value=False),
    )


# ---------------------------------------------------------------------------
# Evidence refresh
# ---------------------------------------------------------------------------

def refresh_evidence():
    bundle = _load_bundle()
    dashboard, comparison, training = _evidence_views(bundle)
    charts = bundle["charts"]
    stamp = datetime.now().strftime("%H:%M:%S")
    chart_values = [charts.get(key) for key, _label in CHART_SPECS]
    return (
        dashboard["kpis"],
        dashboard["health"],
        dashboard["insights"],
        comparison["overview"],
        comparison["figures"].get("comparison"),
        comparison["figures"].get("per_class"),
        comparison["figures"].get("confusion"),
        comparison["figures"].get("sizes"),
        comparison["figures"].get("original"),
        comparison["figures"].get("confidence"),
        training["kpis"],
        training["findings"],
        training["dataset"],
        training["evidence"],
        *chart_values,
        bundle["extra_charts"].get("epoch_runtime"),
        bundle["examples"].get("correct"),
        bundle["examples"].get("incorrect"),
        _testing_status(f"Evidence re-read from disk at {stamp}. No training was performed.", "ok", "refresh"),
    )


# ---------------------------------------------------------------------------
# Application shell
# ---------------------------------------------------------------------------

def _footer_html() -> str:
    return f'''
<div class="ff-footer">
  <span><b>FruitFreshnessAI</b> · AI-powered fruit quality intelligence · local research demo</span>
  <span>Visual freshness classification is not food-safety certification. Evidence: results/ · Models: models/</span>
</div>'''


def build_app():
    bundle = _load_bundle()
    dashboard, comparison, training = _evidence_views(bundle)
    class_names = bundle["class_names"]
    initial_history = _history_snapshot()
    training_config = bundle["training_config"] if isinstance(bundle["training_config"], dict) else {}
    audit = bundle["audit"] if isinstance(bundle["audit"], dict) else {}
    environment = bundle["environment"] if isinstance(bundle["environment"], dict) else {}
    charts = bundle["charts"]
    examples = bundle["examples"]
    comparison_by_model = {str(row.get("model")): row for row in bundle["comparison_rows"]}
    mobile_train = ui.safe_int((comparison_by_model.get("MobileNetV2") or {}).get("n_train_used"))
    baseline_train = ui.safe_int((comparison_by_model.get("k-NN") or {}).get("n_train_used"))

    with gr.Blocks(title=f"{APP_TITLE} — Fruit Quality Intelligence") as demo:
        with gr.Row(elem_id="ff-app"):
            with gr.Column(elem_id="ff-sidebar", scale=0, min_width=0):
                _html(ui.sidebar_html(bundle["statuses"]), padding=False)

            with gr.Column(elem_id="ff-main", scale=1, min_width=0):
                _html(ui.topbar_html(bundle["statuses"]), padding=False)

                with gr.Tabs(elem_id="ff-tabs", selected="dashboard"):
                    # -----------------------------------------------------
                    # Dashboard
                    # -----------------------------------------------------
                    with gr.Tab("Dashboard", id="dashboard"):
                        with gr.Column(elem_classes="ff-page"):
                            _html(ui.dashboard_hero(_card_value(bundle, "total_epochs"), _card_value(bundle, "num_classes")))
                            _html(ui.pipeline_steps_html())
                            _html(ui.section_head(
                                "Research performance",
                                "Held-out test metrics and verified dataset facts. Every value is read from results/reports.",
                                "analytics",
                                extra=ui.evidence_chips(bundle["summary"]),
                            ))
                            dashboard_kpis = _html(dashboard["kpis"])
                            _html(ui.section_head(
                                "Model health",
                                "Status is verified by loading the real artifacts; no static ready badge is used.",
                                "cpu",
                            ))
                            dashboard_health = _html(dashboard["health"])
                            _html(ui.section_head(
                                "Research notes",
                                "Checkpoint selection, dataset integrity and benchmark caveats in plain language.",
                                "flask",
                            ))
                            dashboard_insights = _html(dashboard["insights"])
                            _html(ui.callout(
                                "Start with <b>Fruit Classification</b> for a live inference, then audit the experiment in "
                                "<b>Training Analytics</b>. The evidence bundle is read-only; the app never fabricates missing values.",
                                tone="info", icon_name="sparkles",
                            ))

                    # -----------------------------------------------------
                    # Classification studio
                    # -----------------------------------------------------
                    with gr.Tab("Fruit Classification", id="classification"):
                        with gr.Column(elem_classes="ff-page"):
                            _html(ui.page_head(
                                "Classification Studio",
                                "Analyze one fruit image",
                                "Upload a JPG, PNG or WebP image with one dominant fruit. The same image powers the three-model comparison and testing history.",
                            ))
                            with gr.Row(elem_classes="ff-row-2"):
                                with gr.Column():
                                    _html(ui.section_head("Image workspace", "Shared across Classification, Comparison and Testing.", "image"))
                                    shared_image = gr.Image(
                                        type="filepath",
                                        sources=["upload", "clipboard"],
                                        height=330,
                                        show_label=True,
                                        label="Drop a fruit image or click to upload",
                                        elem_id="ff-upload",
                                        buttons=["fullscreen", "download"],
                                    )
                                    upload_meta = _html(ui.upload_meta_html(None))
                                    with gr.Row():
                                        remove_button = gr.Button("Remove image", variant="secondary")
                                        clear_button = gr.Button("Clear results", variant="secondary")
                                with gr.Column():
                                    _html(ui.section_head("Model selector", "Three real models. Scores have different meanings.", "layers"))
                                    model_choice = gr.Radio(
                                        choices=list(predict.MODEL_NAMES),
                                        value="MobileNetV2",
                                        label="Inference model",
                                        elem_classes="ff-segmented",
                                    )
                                    _html(ui.model_choice_cards(bundle["comparison_rows"], bundle["artifacts"]))
                                    run_button = gr.Button("Run classification", variant="primary", elem_classes="ff-run-btn")
                                    _html(ui.score_semantics_html())

                            _html(ui.section_head("Analysis panel", "Real inference output for the shared image.", "scan"))
                            result_panel = _html(ui.empty_analysis_html())
                            result_status = _html(_classification_status(state="missing"))
                            result_details = _html(_details_reset())

                            classify_outputs = [result_panel, result_status, result_details]
                            run_button.click(
                                fn=run_classification,
                                inputs=[shared_image, model_choice],
                                outputs=classify_outputs,
                                show_progress="hidden",
                                trigger_mode="once",
                            )
                            model_choice.change(fn=_clear_classification, inputs=None, outputs=classify_outputs)
                            clear_button.click(fn=_clear_classification, inputs=None, outputs=classify_outputs)

                    # -----------------------------------------------------
                    # Benchmark laboratory
                    # -----------------------------------------------------
                    with gr.Tab("Model Comparison", id="comparison"):
                        with gr.Column(elem_classes="ff-page"):
                            _html(ui.page_head(
                                "Benchmark Laboratory",
                                "Three models, identical test split",
                                "Compare the trained artifacts on verified test metrics, then run all three models on the same uploaded image.",
                            ))
                            _html(ui.section_head(
                                "Comparative overview",
                                "Best macro F1 is computed from the CSV, never hardcoded.",
                                "compare",
                            ))
                            comparison_overview = _html(comparison["overview"])
                            _html(ui.section_head(
                                "Verified experiment figures",
                                "Unmodified PNG files exported by the training run. No generated or redrawn imagery.",
                                "image",
                            ))
                            _html(ui.callout(
                                "These six PNGs are the unmodified figures exported by the training run "
                                "(including chapter figures from the training bundle). They are the canonical "
                                "benchmark evidence; no redrawn or duplicated charts are shown below.",
                                tone="info",
                                icon_name="shield",
                            ))
                            comp_figures = comparison["figures"]

                            def _figure(key):
                                return gr.Image(
                                    type="filepath",
                                    show_label=False,
                                    value=comp_figures.get(key),
                                    interactive=False,
                                    buttons=["fullscreen", "download"],
                                    height=300,
                                    elem_classes="ff-evidence-figure",
                                )

                            _html(ui.figure_caption("Test benchmark — three models and per-class metrics", "model_comparison.png · per_class_metrics.png"))
                            with gr.Row(elem_classes="ff-row-2"):
                                comparison_fig_comparison = _figure("comparison")
                                comparison_fig_perclass = _figure("per_class")
                            _html(ui.figure_caption("Error analysis — confusion matrix and artifact sizes", "confusion_matrix.png · model_sizes.png"))
                            with gr.Row(elem_classes="ff-row-2"):
                                comparison_fig_confusion = _figure("confusion")
                                comparison_fig_sizes = _figure("sizes")
                            _html(ui.figure_caption("Evaluation scope — original vs augmented and confidence", "original_vs_augmented.png · confidence_distribution.png"))
                            with gr.Row(elem_classes="ff-row-2"):
                                comparison_fig_original = _figure("original")
                                comparison_fig_confidence = _figure("confidence")

                            _html(ui.section_head(
                                "Same-image comparison",
                                "All three models run on the image uploaded in the Classification Studio.",
                                "scan",
                            ))
                            with gr.Row(elem_classes="ff-row-2"):
                                with gr.Column():
                                    comparison_preview = gr.Image(
                                        interactive=False,
                                        height=240,
                                        show_label=False,
                                        container=False,
                                        elem_classes="ff-preview",
                                        buttons=["fullscreen", "download"],
                                        visible=False,
                                    )
                                    comparison_run = gr.Button("Run 3-model comparison", variant="primary", elem_classes="ff-run-btn")
                                    _html(ui.callout(
                                        "If no image is shown, open <b>Fruit Classification</b> and upload the shared image first.",
                                        tone="info", icon_name="upload",
                                    ))
                                with gr.Column():
                                    comparison_cards = _html(ui.comparison_placeholder_html())
                                    comparison_summary = _html(ui.callout(
                                        "No comparison has run for the shared image yet.",
                                        tone="info", icon_name="info",
                                    ))
                            with gr.Accordion("Raw score table (three scales)", open=False, elem_classes="ff-accordion"):
                                comparison_table = gr.Dataframe(
                                    headers=COMPARE_HEADERS,
                                    datatype=["str"] * len(COMPARE_HEADERS),
                                    value=[],
                                    interactive=False,
                                    wrap=True,
                                    label="Per-model raw scores",
                                )
                                _html(ui.callout(
                                    "Scores are <b>not</b> comparable across models: softmax is uncalibrated, k-NN reports neighbour shares and Linear SVM reports a signed margin. "
                                    "Consensus is not accuracy.",
                                    tone="warn", icon_name="alert",
                                ))
                            comparison_run.click(
                                fn=run_comparison,
                                inputs=[shared_image],
                                outputs=[comparison_cards, comparison_summary, comparison_table],
                                show_progress="minimal",
                            )

                    # -----------------------------------------------------
                    # Training analytics
                    # -----------------------------------------------------
                    with gr.Tab("Training Analytics", id="training"):
                        with gr.Column(elem_classes="ff-page"):
                            _html(ui.page_head(
                                "Training Analytics",
                                "The 50-epoch experiment",
                                "Epoch-level figures, checkpoint selection and dataset counts, read from the saved evidence files.",
                            ))
                            training_kpis = _html(training["kpis"])
                            _html(ui.section_head(
                                "Verified figures",
                                "The original training charts and prediction examples exported by the experiment. No redrawn charts.",
                                "image",
                            ))
                            with gr.Row(elem_classes="ff-row-2"):
                                chart_accuracy = gr.Image(type="filepath", label=CHART_SPECS[0][1], value=charts.get("accuracy_curve"), interactive=False, buttons=["fullscreen", "download"], height=300)
                                chart_loss = gr.Image(type="filepath", label=CHART_SPECS[1][1], value=charts.get("loss_curve"), interactive=False, buttons=["fullscreen", "download"], height=300)
                            with gr.Row(elem_classes="ff-row-2"):
                                chart_f1 = gr.Image(type="filepath", label=CHART_SPECS[2][1], value=charts.get("f1_curve"), interactive=False, buttons=["fullscreen", "download"], height=300)
                                chart_confusion = gr.Image(type="filepath", label=CHART_SPECS[3][1], value=charts.get("confusion_matrix"), interactive=False, buttons=["fullscreen", "download"], height=300)
                            with gr.Row(elem_classes="ff-row-2"):
                                chart_distribution = gr.Image(type="filepath", label=CHART_SPECS[4][1], value=charts.get("class_distribution"), interactive=False, buttons=["fullscreen", "download"], height=300)
                                chart_per_class = gr.Image(type="filepath", label=CHART_SPECS[5][1], value=charts.get("per_class_metrics"), interactive=False, buttons=["fullscreen", "download"], height=300)
                            with gr.Row(elem_classes="ff-row-2"):
                                chart_comparison = gr.Image(type="filepath", label=CHART_SPECS[6][1], value=charts.get("model_comparison_chart"), interactive=False, buttons=["fullscreen", "download"], height=320)
                                chart_runtime = gr.Image(type="filepath", label="Epoch runtime (exported figure)", value=(bundle.get("extra_charts") or {}).get("epoch_runtime"), interactive=False, buttons=["fullscreen", "download"], height=320)
                            with gr.Row(elem_classes="ff-row-2"):
                                example_correct = gr.Image(type="filepath", label="Correct predictions (examples)", value=examples.get("correct"), interactive=False, buttons=["fullscreen", "download"], height=320)
                                example_incorrect = gr.Image(type="filepath", label="Incorrect predictions (examples)", value=examples.get("incorrect"), interactive=False, buttons=["fullscreen", "download"], height=320)

                            _html(ui.section_head(
                                "Research findings",
                                "What the experiment actually shows — including the unsuccessful fine-tuning stage.",
                                "flask",
                            ))
                            training_findings = _html(training["findings"])
                            _html(ui.section_head(
                                "Dataset class counts",
                                "Exact per-class splits; the visual distribution is the exported class_distribution.png above.",
                                "database",
                            ))
                            training_dataset = _html(training["dataset"])

                            _html(ui.section_head("Evidence status", "Read-only integrity report for the results/ bundle.", "shield"))
                            evidence_status = _html(training["evidence"])
                            refresh_button = gr.Button("Refresh evidence from disk", variant="secondary")
                            refresh_status = _html("")
                            _html(ui.fold(
                                "Transparency notes",
                                "<p>Test images include offline-augmented variants of source images, and splits are disjoint by filename-inferred groups, not verified physical specimens. "
                                "The baselines were fit on 8,000 training images while MobileNetV2 used 9,513. "
                                "Softmax scores are uncalibrated and SVM margins are not percentages. Visual freshness classification is not food-safety certification.</p>",
                            ))

                    # -----------------------------------------------------
                    # Architecture & methodology
                    # -----------------------------------------------------
                    with gr.Tab("Architecture & Methodology", id="architecture"):
                        with gr.Column(elem_classes="ff-page"):
                            _html(ui.page_head(
                                "Architecture & Methodology",
                                "Two branches, one honest pipeline",
                                "The exact preprocessing and inference paths implemented in features.py and predict.py, plus the verified training configuration.",
                            ))
                            _html(ui.section_head("Inference pipeline", "Flat MobileNetV2 ONNX branch and a 96-D histogram branch for the baselines.", "layers"))
                            _html(ui.pipeline_diagram_html(bundle["model_config"]))
                            _html(ui.section_head("The three models", "Strengths and trade-offs reflected from the source and evidence.", "compare"))
                            _html(ui.architecture_model_cards(bundle["comparison_rows"]))
                            _html(ui.section_head("Methodology details", "Verified values from model_config.json, training_config.json and the split audit.", "flask"))
                            _html(ui.methodology_html(
                                bundle["model_config"],
                                training_config,
                                audit,
                                environment,
                                class_names,
                                bundle["summary"],
                            ))
                            _html(ui.section_head("Scope and limitations", "What this research demo does not claim.", "shield"))
                            _html(ui.limitations_html(mobile_train, baseline_train))

                    # -----------------------------------------------------
                    # Testing & history
                    # -----------------------------------------------------
                    with gr.Tab("Testing & History", id="testing"):
                        with gr.Column(elem_classes="ff-page"):
                            _html(ui.page_head(
                                "Testing & History",
                                "Label, test, audit",
                                "Score predictions against an optional ground-truth label and keep a local audit trail. Only file names and metadata are stored.",
                            ))
                            _html(ui.section_head("Testing workspace", "The shared image is classified again and optionally graded against your label.", "flask"))
                            with gr.Row(elem_classes="ff-row-2"):
                                with gr.Column():
                                    testing_preview = gr.Image(interactive=False, height=240, show_label=False, container=False, elem_classes="ff-preview", buttons=["fullscreen", "download"], visible=False)
                                    _html(ui.callout(
                                        "Upload or replace the shared image from <b>Fruit Classification</b>. Testing never modifies the image.",
                                        tone="info", icon_name="info",
                                    ))
                                with gr.Column():
                                    testing_model = gr.Radio(choices=[ALL_MODELS, *predict.MODEL_NAMES], value=ALL_MODELS, label="Model under test", elem_classes="ff-segmented")
                                    testing_truth = gr.Dropdown(choices=[GT_UNKNOWN, *class_names], value=GT_UNKNOWN, label="Ground truth (optional)")
                                    testing_run = gr.Button("Test & save to history", variant="primary", elem_classes="ff-run-btn")
                                    _html(ui.callout(
                                        "Outcome is graded only when a ground-truth label is chosen. Unlabeled rows are saved but excluded from labeled accuracy.",
                                        tone="info", icon_name="info",
                                    ))
                            testing_result_table = gr.Dataframe(headers=TESTING_HEADERS, datatype=["str"] * len(TESTING_HEADERS), value=[], interactive=False, wrap=True, label="This run's predictions", elem_id="ff-testing-table")
                            testing_status = _html(_testing_status("No test has run yet.", "info", "info"))

                            _html(ui.section_head("Analysis history", "Local CSV audit trail stored at data/prediction_history.csv.", "history"))
                            history_stats = _html(initial_history["stats"])
                            with gr.Row(elem_classes="ff-filters-row"):
                                history_search = gr.Textbox(label="Search", placeholder="File, model, class, outcome…", scale=2)
                                history_search_button = gr.Button("Search", variant="secondary", scale=0)
                            with gr.Row(elem_classes="ff-filters-row"):
                                history_model_filter = gr.Dropdown(choices=[history.FILTER_ALL, *predict.MODEL_NAMES], value=history.FILTER_ALL, label="Model filter")
                                history_outcome_filter = gr.Dropdown(choices=list(history.OUTCOMES), value=history.FILTER_ALL, label="Outcome filter")
                                history_reload = gr.Button("Reload history", variant="secondary")
                                history_clear_filters = gr.Button("Clear filters", variant="secondary")
                            history_table = gr.Dataframe(
                                headers=HISTORY_DISPLAY_HEADERS,
                                datatype=["str"] * len(HISTORY_DISPLAY_HEADERS),
                                value=initial_history["rows"],
                                interactive=False,
                                wrap=True,
                                label="Analysis history",
                                elem_id="ff-history-table",
                                visible=bool(initial_history["rows"]),
                            )
                            history_empty = _html(ui.history_empty_html(), visible=not initial_history["rows"])
                            history_details = _html(ui.record_details_html(None))
                            history_export = gr.File(label="Download local history CSV", value=initial_history["file"], interactive=False)
                            with gr.Accordion("Danger zone · delete local history", open=False, elem_classes="ff-accordion ff-danger-zone"):
                                _html(ui.callout(
                                    "This permanently clears every row from <code>data/prediction_history.csv</code>. Files, models and results are untouched.",
                                    tone="danger", icon_name="alert",
                                ))
                                history_confirm = gr.Checkbox(label="I understand this permanently deletes the local history", value=False)
                                history_delete = gr.Button("Delete local history", variant="stop")
                                history_action_status = _html("")

                            history_state = gr.State(initial_history["records"])

                            testing_run.click(
                                fn=run_testing,
                                inputs=[shared_image, testing_model, testing_truth],
                                outputs=[
                                    testing_result_table,
                                    history_table,
                                    history_state,
                                    history_export,
                                    testing_status,
                                    history_stats,
                                    history_empty,
                                    history_details,
                                    history_search,
                                    history_model_filter,
                                    history_outcome_filter,
                                ],
                            )
                            history_search.submit(
                                fn=apply_history_filters,
                                inputs=[history_search, history_model_filter, history_outcome_filter],
                                outputs=[history_table, history_state, history_stats, history_empty, history_details],
                            )
                            history_search_button.click(
                                fn=apply_history_filters,
                                inputs=[history_search, history_model_filter, history_outcome_filter],
                                outputs=[history_table, history_state, history_stats, history_empty, history_details],
                            )
                            for trigger in (history_model_filter, history_outcome_filter):
                                trigger.change(
                                    fn=apply_history_filters,
                                    inputs=[history_search, history_model_filter, history_outcome_filter],
                                    outputs=[history_table, history_state, history_stats, history_empty, history_details],
                                )
                            history_reload.click(
                                fn=reload_history,
                                inputs=[history_search, history_model_filter, history_outcome_filter],
                                outputs=[history_table, history_state, history_export, testing_status, history_stats, history_empty, history_details],
                            )
                            history_clear_filters.click(
                                fn=clear_history_filters,
                                inputs=None,
                                outputs=[history_search, history_model_filter, history_outcome_filter, history_table, history_state, history_stats, history_empty, history_details],
                            )
                            history_table.select(
                                fn=show_history_details,
                                inputs=[history_state],
                                outputs=[history_details],
                            )
                            history_delete.click(
                                fn=clear_history_action,
                                inputs=[history_confirm],
                                outputs=[
                                    history_table,
                                    history_state,
                                    history_export,
                                    history_stats,
                                    history_empty,
                                    history_details,
                                    history_action_status,
                                    history_confirm,
                                ],
                            )

                            _html(ui.callout(
                                "History is a local, single-user CSV on this machine. Images are never copied into it, and unlabeled rows do not count toward accuracy.",
                                tone="info", icon_name="shield",
                            ))

                # Shared image lifecycle
                shared_image.change(
                    fn=_on_image_change,
                    inputs=[shared_image],
                    outputs=[
                        upload_meta,
                        result_panel,
                        result_status,
                        result_details,
                        comparison_preview,
                        comparison_cards,
                        comparison_summary,
                        comparison_table,
                        testing_preview,
                        testing_result_table,
                        testing_status,
                    ],
                )
                remove_button.click(
                    fn=remove_image,
                    inputs=None,
                    outputs=[
                        shared_image,
                        upload_meta,
                        result_panel,
                        result_status,
                        result_details,
                        comparison_preview,
                        comparison_cards,
                        comparison_summary,
                        comparison_table,
                        testing_preview,
                        testing_result_table,
                        testing_status,
                    ],
                )

                refresh_button.click(
                    fn=refresh_evidence,
                    inputs=None,
                    outputs=[
                        dashboard_kpis,
                        dashboard_health,
                        dashboard_insights,
                        comparison_overview,
                        comparison_fig_comparison,
                        comparison_fig_perclass,
                        comparison_fig_confusion,
                        comparison_fig_sizes,
                        comparison_fig_original,
                        comparison_fig_confidence,
                        training_kpis,
                        training_findings,
                        training_dataset,
                        evidence_status,
                        chart_accuracy,
                        chart_loss,
                        chart_f1,
                        chart_confusion,
                        chart_distribution,
                        chart_per_class,
                        chart_comparison,
                        chart_runtime,
                        example_correct,
                        example_incorrect,
                        refresh_status,
                    ],
                )

                _html(_footer_html())

    return demo


def launch_app(inbrowser=False):
    return build_app().launch(
        inbrowser=bool(inbrowser),
        theme=APP_THEME,
        head=theme.head_html(),
        footer_links=[],
    )


if __name__ == "__main__":
    launch_app(inbrowser=False)
