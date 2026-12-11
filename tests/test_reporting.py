"""Test hồi quy cho reporting.get_summary() với schema results/reports thật.

Mọi fixture được ghi vào tmp_path và monkeypatch config.RESULTS_DIR; test
không đọc/ghi results/ hay data/ thật, không cần training lại.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
import reporting  # noqa: E402

EXPECTED_LABELS = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange",
]

CARD_KEYS = {
    "total_epochs",
    "head_epochs",
    "finetune_epochs",
    "best_epoch",
    "train_count",
    "val_count",
    "test_count",
    "num_classes",
    "test_accuracy",
    "test_macro_f1",
}

# Class counts from the authoritative 2026-12-03 run (total 13,599).
TRAIN_COUNTS = {
    "fresh_apple": 1458,
    "fresh_banana": 1377,
    "fresh_orange": 1296,
    "rotten_apple": 2061,
    "rotten_banana": 1926,
    "rotten_orange": 1395,
}
VAL_COUNTS = {
    "fresh_apple": 315,
    "fresh_banana": 288,
    "fresh_orange": 279,
    "rotten_apple": 441,
    "rotten_banana": 414,
    "rotten_orange": 306,
}
TEST_COUNTS = {
    "fresh_apple": 315,
    "fresh_banana": 297,
    "fresh_orange": 279,
    "rotten_apple": 441,
    "rotten_banana": 414,
    "rotten_orange": 297,
}

HISTORY_COLUMNS = (
    "stage,stage_epoch,global_epoch,train_loss,train_acc,val_loss,val_acc,"
    "val_macro_f1,learning_rate_backbone,learning_rate_classifier,"
    "epoch_seconds,recorded_at_utc"
)


def _training_summary() -> dict:
    """Đúng schema training_summary.json thật của bộ training 50 epoch."""
    return {
        "total_epochs_completed": 50,
        "classifier_epochs": 10,
        "fine_tune_epochs": 40,
        "best_global_epoch": 10,
        "best_validation_macro_f1": 0.9838722918461528,
        "total_epoch_time_seconds": 6211.843393356001,
        "train_images": 9513,
        "validation_images": 2043,
        "test_images": 2043,
        "best_model_path": "models/best_model.pth",
    }


def _test_metrics() -> dict:
    """Đúng schema test_metrics.json thật."""
    return {
        "n_test": 2043,
        "accuracy": 0.9853157121879589,
        "precision_macro": 0.9847963133857288,
        "recall_macro": 0.9850297281940907,
        "f1_macro": 0.9847644815798233,
        "best_global_epoch": 10,
        "best_stage": "head",
        "best_validation_macro_f1": 0.9838722918461528,
        "mean_inference_seconds_per_image": 0.00830608014292708,
    }


def _dataset_summary() -> dict:
    """Đúng schema dataset_summary.json thật với counts lồng theo split/lớp."""
    return {
        "n_images": 13599,
        "n_classes": 6,
        "counts": {
            "train": dict(TRAIN_COUNTS),
            "val": dict(VAL_COUNTS),
            "test": dict(TEST_COUNTS),
        },
        "note": "Source-group-disjoint split with SHA-256 dedup.",
    }


def _prepare_reports(tmp_path: Path, monkeypatch) -> Path:
    results = tmp_path / "results"
    reports = results / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    return reports


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _touch_remaining_evidence(results: Path) -> None:
    """Tạo đủ file bằng chứng còn lại để missing_files rỗng."""
    for filename in reporting.CHARTS.values():
        path = results / "charts" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    for filename in reporting.PREDICTION_FILES.values():
        path = results / "predictions" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    (results / "reports" / "model_comparison.csv").write_text(
        "model,test_accuracy\nMobileNetV2,0.9\n", encoding="utf-8"
    )
    (results / "reports" / "classification_report.csv").write_text(
        "class,precision\nfresh_apple,0.9\n", encoding="utf-8"
    )


def _write_history(
    path: Path, stages=None, epochs=None, stage: str = "head"
) -> None:
    """Ghi training_history.csv tối thiểu với đủ cột như file thật."""
    if stages is None:
        stages = [stage] * (len(epochs) if epochs is not None else 0)
    if epochs is None:
        epochs = list(range(1, len(stages) + 1))
    lines = [HISTORY_COLUMNS]
    for index, epoch in enumerate(epochs):
        row_stage = stages[index] if index < len(stages) else stage
        lines.append(
            f"{row_stage},{index + 1},{epoch},0.1,0.9,0.1,0.9,0.9,0.0,0.001,"
            "10.0,2026-01-01T00:00:00+00:00"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _valid_stages() -> list:
    return ["head"] * 10 + ["finetune"] * 40


# ---------------------------------------------------------------------------
# 1..3: đọc đủ file thật, đúng số epoch và số ảnh, fallback tổng per-class
# ---------------------------------------------------------------------------


def test_real_schema_cards_and_class_counts(tmp_path, monkeypatch):
    """Schema thật: đủ 10 thẻ, 6 dòng lớp đúng thứ tự, tổng khớp n_images."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(reports / "training_summary.json", _training_summary())
    _write_json(reports / "test_metrics.json", _test_metrics())
    _write_json(reports / "dataset_summary.json", _dataset_summary())
    _touch_remaining_evidence(reports.parent)

    summary = reporting.get_summary()
    cards = summary["cards"]

    assert set(cards) == CARD_KEYS
    assert cards["total_epochs"] == 50
    assert cards["head_epochs"] == 10
    assert cards["finetune_epochs"] == 40
    assert cards["best_epoch"] == 10
    assert cards["train_count"] == 9513
    assert cards["val_count"] == 2043
    assert cards["test_count"] == 2043
    assert cards["num_classes"] == 6
    assert cards["test_accuracy"] == pytest.approx(0.9853157121879589)
    assert cards["test_macro_f1"] == pytest.approx(0.9847644815798233)

    rows = summary["class_counts"]
    assert [row["label"] for row in rows] == EXPECTED_LABELS
    assert rows[0] == {"label": "fresh_apple", "train": 1458, "val": 315, "test": 315}
    assert rows[-1] == {
        "label": "rotten_orange",
        "train": 1395,
        "val": 306,
        "test": 297,
    }
    assert sum(row["train"] for row in rows) == 9513
    assert sum(row["val"] for row in rows) == 2043
    assert sum(row["test"] for row in rows) == 2043

    assert summary["warnings"] == []
    assert summary["file_status"] == {
        "training_summary": "ok",
        "test_metrics": "ok",
        "dataset_summary": "ok",
    }
    assert summary["missing_fields"] == []
    assert summary["missing_files"] == []
    assert summary["missing_messages"] == []
    assert summary["raw"]["training_summary"]["total_epochs_completed"] == 50
    assert summary["raw"]["test_metrics"]["accuracy"] == pytest.approx(
        0.9853157121879589
    )
    assert summary["raw"]["dataset_summary"]["n_images"] == 13599


def test_missing_training_summary_uses_dataset_sums_and_history(tmp_path, monkeypatch):
    """Thiếu training_summary: tổng ảnh cộng từ counts, epoch từ log hợp lệ."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(reports / "test_metrics.json", _test_metrics())
    _write_json(reports / "dataset_summary.json", _dataset_summary())
    _write_history(reports / "training_history.csv", stages=_valid_stages())

    summary = reporting.get_summary()
    cards = summary["cards"]

    assert cards["train_count"] == 9513
    assert cards["val_count"] == 2043
    assert cards["test_count"] == 2043
    assert cards["best_epoch"] == 10  # fallback từ test_metrics.json
    assert cards["total_epochs"] == 50
    assert cards["head_epochs"] == 10
    assert cards["finetune_epochs"] == 40
    assert cards["num_classes"] == 6
    assert summary["file_status"]["training_summary"] == "missing"
    assert any(
        path.replace("\\", "/").endswith("reports/training_summary.json")
        for path in summary["missing_files"]
    )
    # Không lặp lại thông báo thiếu file trong missing_fields.
    assert summary["missing_fields"] == []
    assert summary["warnings"] == []
    assert len(summary["class_counts"]) == 6


def test_dataset_class_sums_win_over_legacy_top_level_totals(tmp_path, monkeypatch):
    """Tổng per-class của counts thắng tổng cấp 1 cũ trong dataset_summary."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    dataset = _dataset_summary()
    dataset.update({"train_count": 18000, "val_count": 3000, "test_count": 5000})
    _write_json(reports / "dataset_summary.json", dataset)

    summary = reporting.get_summary()
    assert summary["cards"]["train_count"] == 9513
    assert summary["cards"]["val_count"] == 2043
    assert summary["cards"]["test_count"] == 2043
    # Bảng theo lớp và tổng đều là số thật của bảng counts.
    assert sum(row["train"] for row in summary["class_counts"]) == 9513
    assert sum(row["val"] for row in summary["class_counts"]) == 2043
    assert sum(row["test"] for row in summary["class_counts"]) == 2043
    assert summary["warnings"] == []


def test_dataset_top_level_totals_used_when_class_counts_unavailable(tmp_path, monkeypatch):
    """Dữ liệu cũ không có bảng per-class: tổng cấp 1 vẫn dùng được (last resort)."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(
        reports / "dataset_summary.json",
        {"n_images": 150, "train_count": 100, "val_count": 20, "test_count": 30},
    )

    summary = reporting.get_summary()
    assert summary["cards"]["train_count"] == 100
    assert summary["cards"]["val_count"] == 20
    assert summary["cards"]["test_count"] == 30
    assert summary["class_counts"] == []
    assert summary["warnings"] == []


# ---------------------------------------------------------------------------
# 4: thiếu file này nhưng file khác vẫn đọc được
# ---------------------------------------------------------------------------


def test_training_summary_counts_win_over_conflicting_dataset_sums(tmp_path, monkeypatch):
    """Ưu tiên (a): số ảnh cấp 1 trong training_summary thắng tổng per-class."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    training = _training_summary()
    training.update({"train_images": 100, "validation_images": 20, "test_images": 30})
    _write_json(reports / "training_summary.json", training)
    dataset = _dataset_summary()
    dataset.pop("n_images")  # tránh cảnh báo nhất quán ngoài phạm vi test này
    _write_json(reports / "dataset_summary.json", dataset)

    summary = reporting.get_summary()
    assert summary["cards"]["train_count"] == 100
    assert summary["cards"]["val_count"] == 20
    assert summary["cards"]["test_count"] == 30
    assert sum(row["train"] for row in summary["class_counts"]) == 9513
    assert summary["missing_fields"] == []


# ---------------------------------------------------------------------------
# 5: JSON hỏng/rỗng/sai kiểu không làm crash
# ---------------------------------------------------------------------------


def test_corrupt_and_empty_json_reported_invalid(tmp_path, monkeypatch):
    """JSON lỗi/không phải object: file_status invalid, không exception."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    (reports / "training_summary.json").write_text("{not json", encoding="utf-8")
    (reports / "test_metrics.json").write_text("[]", encoding="utf-8")
    (reports / "dataset_summary.json").write_text("", encoding="utf-8")

    summary = reporting.get_summary()
    assert summary["file_status"] == {
        "training_summary": "invalid",
        "test_metrics": "invalid",
        "dataset_summary": "invalid",
    }
    for key in CARD_KEYS - {"num_classes"}:
        assert summary["cards"][key] is None
    assert summary["cards"]["num_classes"] == 6
    assert summary["class_counts"] == []
    assert summary["warnings"] == []
    # Không có file nguồn nào đọc được -> không sinh thông báo thiếu trường.
    assert summary["missing_fields"] == []
    assert not any(
        "training_summary.json" in path or "test_metrics.json" in path
        for path in summary["missing_files"]
    )


def test_readable_values_survive_corrupt_training_summary(tmp_path, monkeypatch):
    """training_summary hỏng: chỉ số test và best epoch từ file đọc được vẫn hiện."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    (reports / "training_summary.json").write_text("{not json", encoding="utf-8")
    _write_json(reports / "test_metrics.json", _test_metrics())

    summary = reporting.get_summary()
    assert summary["file_status"]["training_summary"] == "invalid"
    assert summary["file_status"]["dataset_summary"] == "missing"
    assert summary["cards"]["test_accuracy"] == pytest.approx(0.9853157121879589)
    assert summary["cards"]["test_macro_f1"] == pytest.approx(0.9847644815798233)
    assert summary["cards"]["best_epoch"] == 10
    assert summary["cards"]["total_epochs"] is None
    assert summary["cards"]["train_count"] is None
    assert summary["class_counts"] == []


def test_wrong_types_become_none(tmp_path, monkeypatch):
    """bool/âm/NaN/inf/float lẻ/chuỗi rác đều bị từ chối, không bịa số."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(
        reports / "training_summary.json",
        {
            "total_epochs_completed": True,
            "classifier_epochs": -10,
            "fine_tune_epochs": 40.5,
            "best_global_epoch": "không rõ",
            "train_images": float("nan"),
            "validation_images": float("inf"),
            "test_images": "-2043",
        },
    )

    summary = reporting.get_summary()
    for key in (
        "total_epochs",
        "head_epochs",
        "finetune_epochs",
        "best_epoch",
        "train_count",
        "val_count",
        "test_count",
    ):
        assert summary["cards"][key] is None
    assert summary["cards"]["num_classes"] == 6
    assert summary["warnings"] == []
    assert summary["file_status"]["training_summary"] == "ok"
    # training_summary.json đọc được nhưng không có trường hợp lệ -> báo thiếu trường.
    assert len(summary["missing_fields"]) == 7
    joined = " ".join(summary["missing_fields"])
    for key in (
        "total_epochs",
        "head_epochs",
        "finetune_epochs",
        "best_epoch",
        "train_count",
        "val_count",
        "test_count",
    ):
        assert f"'{key}'" in joined
    assert "training_summary.json" in joined
    # Thông báo nêu đúng tên khóa JSON thật, không chỉ tên thẻ UI.
    for alias in (
        "total_epochs_completed",
        "classifier_epochs",
        "fine_tune_epochs",
        "best_global_epoch",
        "train_images",
        "validation_images",
        "test_images",
    ):
        assert alias in joined
    assert all(
        message.startswith("Could not read the field for card ")
        for message in summary["missing_fields"]
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"accuracy": -0.5, "f1_macro": 150.0},
        {"accuracy": "150%", "f1_macro": "-20%"},
        {"accuracy": float("nan"), "f1_macro": float("inf")},
        {"accuracy": "nan", "f1_macro": "inf"},
    ],
)
def test_test_metrics_out_of_range_rejected(tmp_path, monkeypatch, payload):
    """Chỉ số âm/>1/NaN/inf hoặc chia % hai lần -> None, không hiển thị số sai."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(reports / "test_metrics.json", payload)

    summary = reporting.get_summary()
    assert summary["cards"]["test_accuracy"] is None
    assert summary["cards"]["test_macro_f1"] is None
    metrics = reporting.test_metrics_summary()
    assert metrics["accuracy"] is None
    assert metrics["macro_f1"] is None


def test_test_metrics_percent_normalization_happens_once(tmp_path, monkeypatch):
    """Chuỗi "95%" chỉ chia 100 một lần; "150%" không thành 0.015."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(
        reports / "test_metrics.json",
        {"accuracy": "95%", "f1_macro": "150%"},
    )

    summary = reporting.get_summary()
    assert summary["cards"]["test_accuracy"] == pytest.approx(0.95)
    assert summary["cards"]["test_macro_f1"] is None


def test_integer_strings_reject_ambiguous_comma_separators(tmp_path, monkeypatch):
    """Chuỗi số: nhóm nghìn hợp lệ được nhận, "50,0"/"1,2,3" -> None."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(
        reports / "training_summary.json",
        {
            "total_epochs_completed": "50",
            "classifier_epochs": "50,0",
            "fine_tune_epochs": "1,2,3",
            "best_global_epoch": "10",
            "train_images": "9,513",
            "validation_images": "2,043",
            "test_images": "2043",
        },
    )

    summary = reporting.get_summary()
    cards = summary["cards"]
    assert cards["total_epochs"] == 50
    assert cards["head_epochs"] is None
    assert cards["finetune_epochs"] is None
    assert cards["best_epoch"] == 10
    assert cards["train_count"] == 9513
    assert cards["val_count"] == 2043
    assert cards["test_count"] == 2043


def test_training_config_epochs_are_ignored(tmp_path, monkeypatch):
    """training_config.json là cấu hình dự kiến, không phải epoch đã chạy."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(reports / "training_config.json", {"total_epochs": 999})

    summary = reporting.get_summary()
    assert summary["cards"]["total_epochs"] is None
    assert summary["cards"]["head_epochs"] is None
    assert summary["cards"]["finetune_epochs"] is None
    assert summary["cards"]["num_classes"] == 6
    assert not any(
        Path(path).name == "training_config.json"
        for path in reporting.missing_evidence()
    )


# ---------------------------------------------------------------------------
# 5b: file đọc được nhưng thiếu một trường
# ---------------------------------------------------------------------------


def test_missing_single_field_only_that_card_is_none(tmp_path, monkeypatch):
    """Thiếu classifier_epochs: chỉ head_epochs None, các số khác giữ nguyên."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    training = _training_summary()
    training.pop("classifier_epochs")
    _write_json(reports / "training_summary.json", training)
    _write_json(reports / "test_metrics.json", _test_metrics())
    _write_json(reports / "dataset_summary.json", _dataset_summary())

    summary = reporting.get_summary()
    cards = summary["cards"]
    assert cards["head_epochs"] is None
    assert cards["total_epochs"] == 50
    assert cards["finetune_epochs"] == 40
    assert cards["best_epoch"] == 10
    assert cards["train_count"] == 9513
    assert cards["val_count"] == 2043
    assert cards["test_count"] == 2043
    assert cards["test_accuracy"] == pytest.approx(0.9853157121879589)
    assert len(summary["missing_fields"]) == 1
    message = summary["missing_fields"][0]
    assert "head_epochs" in message
    assert "classifier_epochs" in message
    assert "training_summary.json" in message
    # Không cảnh báo nhất quán vì chỉ thiếu dữ liệu, không mâu thuẫn.
    assert summary["warnings"] == []


def test_empty_summary_object_reports_each_epoch_card(tmp_path, monkeypatch):
    """training_summary là {}: báo thiếu đúng 3 thẻ epoch, best epoch lấy từ test."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(reports / "training_summary.json", {})
    _write_json(reports / "test_metrics.json", _test_metrics())
    _write_json(reports / "dataset_summary.json", _dataset_summary())

    summary = reporting.get_summary()
    assert summary["cards"]["total_epochs"] is None
    assert summary["cards"]["head_epochs"] is None
    assert summary["cards"]["finetune_epochs"] is None
    assert summary["cards"]["best_epoch"] == 10
    assert summary["cards"]["train_count"] == 9513
    assert len(summary["missing_fields"]) == 3
    expected_aliases = {
        "total_epochs": "total_epochs_completed",
        "head_epochs": "classifier_epochs",
        "finetune_epochs": "fine_tune_epochs",
    }
    for key, alias in expected_aliases.items():
        matching = [message for message in summary["missing_fields"] if f"'{key}'" in message]
        assert len(matching) == 1
        assert alias in matching[0]
        assert "training_summary.json" in matching[0]


def test_missing_counts_field_names_dataset_counts_alias(tmp_path, monkeypatch):
    """Thiếu val per-class: missing_fields nêu counts.val và dataset_summary.json."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    dataset = {"counts": {"train": dict(TRAIN_COUNTS), "test": dict(TEST_COUNTS)}}
    _write_json(reports / "dataset_summary.json", dataset)

    summary = reporting.get_summary()
    assert summary["cards"]["train_count"] == 9513
    assert summary["cards"]["test_count"] == 2043
    assert summary["cards"]["val_count"] is None
    matching = [
        message
        for message in summary["missing_fields"]
        if "'val_count'" in message
    ]
    assert len(matching) == 1
    assert "counts.val" in matching[0]
    assert "dataset_summary.json" in matching[0]
    # training_summary.json thiếu hẳn nên không bị báo trùng ở đây.
    assert "training_summary.json" not in matching[0]


# ---------------------------------------------------------------------------
# 4 (epoch): fallback training_history.csv chỉ khi log kiểm chứng được
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["missing", "empty", "duplicate", "gap", "junk"])
def test_invalid_history_log_keeps_epochs_none(tmp_path, monkeypatch, variant):
    """Log thiếu/rỗng/trùng/không nguyên -> epoch None, không crash."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(reports / "dataset_summary.json", _dataset_summary())
    history = reports / "training_history.csv"
    if variant == "empty":
        history.write_text("", encoding="utf-8")
    elif variant == "duplicate":
        epochs = list(range(1, 51)) + [50]
        _write_history(history, stages=_valid_stages() + ["finetune"], epochs=epochs)
    elif variant == "gap":
        epochs = [value for value in range(1, 51) if value != 25]
        _write_history(history, stages=_valid_stages()[:49], epochs=epochs)
    elif variant == "junk":
        epochs = list(range(1, 50)) + ["không phải số"]
        _write_history(history, stages=_valid_stages(), epochs=epochs)

    summary = reporting.get_summary()
    assert summary["cards"]["total_epochs"] is None
    assert summary["cards"]["head_epochs"] is None
    assert summary["cards"]["finetune_epochs"] is None
    # Số ảnh vẫn đọc được từ dataset_summary.
    assert summary["cards"]["train_count"] == 9513
    assert summary["cards"]["val_count"] == 2043
    assert summary["cards"]["test_count"] == 2043


def test_history_stage_counts_used_only_when_sum_matches(tmp_path, monkeypatch):
    """global_epoch hợp lệ nhưng stage lạ: chỉ total, không đoán head/finetune."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    stages = ["head"] * 10 + ["finetune"] * 39 + ["unknown"]
    _write_history(reports / "training_history.csv", stages=stages)

    summary = reporting.get_summary()
    assert summary["cards"]["total_epochs"] == 50
    assert summary["cards"]["head_epochs"] is None
    assert summary["cards"]["finetune_epochs"] is None


def test_key_aliases_match_exactly_and_case_insensitively(tmp_path, monkeypatch):
    """Tên trường thật so khớp đúng tên, không phân biệt hoa thường, không khớp chuỗi con."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(
        reports / "training_summary.json",
        {
            "TOTAL_EPOCHS_COMPLETED": 50,
            "Classifier_Epochs": 10,
            "FINE_TUNE_EPOCHS": 40,
            "Best_Global_Epoch": 10,
            "Train_Images": 9513,
            "Validation_Images": 2043,
            "Test_Images": 2043,
            # Không phải alias chính xác, phải bị bỏ qua.
            "my_total_epochs_completed": 999,
        },
    )

    summary = reporting.get_summary()
    cards = summary["cards"]
    assert cards["total_epochs"] == 50
    assert cards["head_epochs"] == 10
    assert cards["finetune_epochs"] == 40
    assert cards["best_epoch"] == 10
    assert cards["train_count"] == 9513
    assert cards["val_count"] == 2043
    assert cards["test_count"] == 2043


# ---------------------------------------------------------------------------
# 6: cảnh báo nhất quán, không tự sửa số
# ---------------------------------------------------------------------------


def test_consistency_warnings_without_autocorrect(tmp_path, monkeypatch):
    """head+fine != total và tổng ảnh != n_images -> 2 cảnh báo, số giữ nguyên."""
    reports = _prepare_reports(tmp_path, monkeypatch)
    training = _training_summary()
    training.update(
        {
            "fine_tune_epochs": 30,
            "train_images": 100,
            "validation_images": 20,
            "test_images": 30,
        }
    )
    _write_json(reports / "training_summary.json", training)
    _write_json(reports / "dataset_summary.json", _dataset_summary())

    summary = reporting.get_summary()
    cards = summary["cards"]
    assert cards["total_epochs"] == 50
    assert cards["head_epochs"] == 10
    assert cards["finetune_epochs"] == 30  # không bị sửa thành 40
    assert cards["train_count"] == 100
    assert cards["val_count"] == 20
    assert cards["test_count"] == 30
    assert len(summary["warnings"]) == 2
    assert all(
        warning.startswith("Inconsistent:") for warning in summary["warnings"]
    )
    joined = " ".join(summary["warnings"])
    assert "head_epochs" in joined and "total_epochs" in joined
    assert "n_images" in joined


# ---------------------------------------------------------------------------
# results/ trống + static guard
# ---------------------------------------------------------------------------


def test_empty_results_no_invented_numbers_and_no_noise(tmp_path, monkeypatch):
    """results/ trống: mọi thẻ None trừ num_classes, không cảnh báo trùng lặp."""
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(config, "RESULTS_DIR", results)

    summary = reporting.get_summary()
    for key in CARD_KEYS - {"num_classes"}:
        assert summary["cards"][key] is None
    assert summary["cards"]["num_classes"] == 6
    assert summary["class_counts"] == []
    assert summary["warnings"] == []
    assert summary["missing_fields"] == []
    assert summary["file_status"] == {
        "training_summary": "missing",
        "test_metrics": "missing",
        "dataset_summary": "missing",
    }
    assert summary["missing_files"]
    assert all(
        message.startswith(reporting.MISSING_PREFIX)
        for message in summary["missing_messages"]
    )
    # training_history.csv không nằm trong danh sách bằng chứng dự kiến.
    assert not any("training_history" in path for path in reporting.missing_evidence())


def test_reporting_source_has_no_hardcoded_result_values():
    """Không hardcode số liệu kết quả thật vào reporting.py."""
    source = (PROJECT_ROOT / "reporting.py").read_text(encoding="utf-8")
    for literal in ("9513", "2043", "13599", "0.985315"):
        assert literal not in source


# ---------------------------------------------------------------------------
# Extended evidence accessors
# ---------------------------------------------------------------------------


def test_extended_metrics_reader(tmp_path, monkeypatch):
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_json(reports / "test_metrics.json", _test_metrics())
    (reports / "classification_report.csv").write_text(
        "class,precision,recall,f1-score,support\n"
        "fresh_apple,0.98,0.99,0.985,315\n"
        "weighted avg,0.98,0.98,0.984,2043\n",
        encoding="utf-8",
    )
    extended = reporting.extended_test_metrics()
    assert extended["accuracy"] == pytest.approx(0.9853157121879589)
    assert extended["macro_f1"] == pytest.approx(0.9847644815798233)
    assert extended["macro_precision"] == pytest.approx(0.9847963133857288)
    assert extended["macro_recall"] == pytest.approx(0.9850297281940907)
    assert extended["weighted_f1"] == pytest.approx(0.984)
    assert extended["n_test"] == 2043
    assert extended["mean_inference_seconds"] == pytest.approx(0.00830608014292708)
    assert extended["best_epoch"] == 10
    assert extended["best_stage"] == "head"


def test_confusion_matrix_from_prediction_log(tmp_path, monkeypatch):
    reports = _prepare_reports(tmp_path, monkeypatch)
    rows = [
        "relative_path,true_label,pred_label,confidence,correct",
        "a.png,fresh_apple,fresh_apple,0.99,True",
        "b.png,fresh_apple,rotten_apple,0.60,False",
        "c.png,rotten_orange,rotten_orange,0.95,True",
    ]
    (reports / "test_predictions.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    matrix = reporting.confusion_matrix()
    assert matrix is not None
    assert matrix["n"] == 3
    labels = matrix["labels"]
    assert labels == EXPECTED_LABELS
    assert matrix["matrix"][labels.index("fresh_apple")][labels.index("fresh_apple")] == 1
    assert matrix["matrix"][labels.index("fresh_apple")][labels.index("rotten_apple")] == 1
    assert matrix["matrix"][labels.index("rotten_orange")][labels.index("rotten_orange")] == 1


def test_confusion_matrix_invalid_labels_returns_none(tmp_path, monkeypatch):
    reports = _prepare_reports(tmp_path, monkeypatch)
    (reports / "test_predictions.csv").write_text(
        "relative_path,true_label,pred_label\na.png,fresh_apple,dragon_fruit\n",
        encoding="utf-8",
    )
    assert reporting.confusion_matrix() is None


def test_training_history_and_config_readers(tmp_path, monkeypatch):
    reports = _prepare_reports(tmp_path, monkeypatch)
    _write_history(reports / "training_history.csv", stages=_valid_stages())
    frame = reporting.read_training_history()
    assert frame is not None and len(frame) == 50
    _write_json(reports / "training_config.json", {"optimizer": "AdamW", "batch_size": 32})
    assert reporting.read_training_config()["optimizer"] == "AdamW"
    assert reporting.read_training_history() is not None


def test_artifact_sizes_read_real_model_files():
    artifacts = reporting.artifact_sizes()
    by_name = {item["filename"]: item for item in artifacts}
    assert "mobilenetv2.onnx" in by_name
    assert by_name["mobilenetv2.onnx"]["bytes"] > 0
    assert by_name["baseline_knn.joblib"]["bytes"] > 0
    assert by_name["baseline_linear_svm.joblib"]["bytes"] > 0


def test_extra_chart_paths_only_return_existing_pngs(tmp_path, monkeypatch):
    results = tmp_path / "results"
    charts = results / "charts"
    charts.mkdir(parents=True)
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    assert reporting.extra_chart_paths() == {}

    (charts / "model_sizes.png").write_bytes(b"png")
    found = reporting.extra_chart_paths()
    assert "model_sizes" in found
    assert found["model_sizes"].endswith("model_sizes.png")


def test_real_exported_figures_are_valid_pngs():
    paths = reporting.extra_chart_paths()
    assert {"model_sizes", "original_vs_augmented", "confidence_distribution", "epoch_runtime"} <= set(paths)
    from PIL import Image
    for path in paths.values():
        with Image.open(path) as image:
            assert image.size[0] > 100 and image.size[1] > 100
