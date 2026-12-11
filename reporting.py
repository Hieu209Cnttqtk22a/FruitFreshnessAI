"""Đọc bằng chứng kết quả training thật trong results/.

Không tự vẽ biểu đồ, không sinh số liệu thay thế: file nào thiếu thì trả
None/rỗng và được liệt kê trong ``missing_files``.
"""

import json
import math
import re
from pathlib import Path

import pandas as pd

import config

CHARTS = {
    "accuracy_curve": "accuracy_curve.png",
    "loss_curve": "loss_curve.png",
    "f1_curve": "f1_curve.png",
    "confusion_matrix": "confusion_matrix.png",
    "class_distribution": "class_distribution.png",
    "per_class_metrics": "per_class_metrics.png",
    "model_comparison_chart": "model_comparison.png",
}

REPORT_FILES = {
    "training_summary": "training_summary.json",
    "test_metrics": "test_metrics.json",
    "dataset_summary": "dataset_summary.json",
    "model_comparison": "model_comparison.csv",
    "classification_report": "classification_report.csv",
}

PREDICTION_FILES = {
    "correct": "correct_predictions.png",
    "incorrect": "incorrect_predictions.png",
}

# Optional real figures copied from the training bundle (not redrawn by the app).
EXTRA_CHARTS = {
    "model_sizes": "model_sizes.png",
    "original_vs_augmented": "original_vs_augmented.png",
    "confidence_distribution": "confidence_distribution.png",
    "epoch_runtime": "epoch_runtime.png",
}

# Log epoch thật; chỉ dùng để suy ra epoch đã chạy khi training_summary thiếu.
HISTORY_FILE = "training_history.csv"

MISSING_PREFIX = "Missing evidence file"

_COUNT_SUBKEYS = ("count", "n", "num", "size", "total", "samples", "images", "number")

# Chuỗi số nguyên hợp lệ: "12345" hoặc "12,345" (đúng nhóm nghìn).
# Dạng nhập nhằng như "50,0" hay "1,2,3" bị từ chối, không đoán dấu phân cách.
_PLAIN_INT_RE = re.compile(r"[+-]?\d+")
_THOUSANDS_INT_RE = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+")

# Khóa chỉ số test trong test_metrics.json (so khớp không phân biệt hoa thường).
_TEST_ACCURACY_KEYS = ("test_accuracy", "accuracy", "test_acc", "acc")
_TEST_MACRO_F1_KEYS = ("test_macro_f1", "macro_f1", "macro_f1_score", "f1_macro", "test_f1")

# Các tên split có thể gặp trong dataset_summary.json.
_SPLIT_ALIASES = {
    "train": ("train", "training"),
    "val": ("val", "validation"),
    "test": ("test", "testing"),
}
_CLASS_LIST_KEYS = ("per_class", "class_counts", "class_distribution", "classes")
_CLASS_NAME_KEYS = ("class", "label", "name")
# Khóa bọc bảng split trong dataset_summary.json thật (counts.train.<class>).
_COUNT_CONTAINER_KEYS = ("counts",)
_CLASS_ROW_SKIP_KEYS = tuple(_CLASS_LIST_KEYS) + _COUNT_CONTAINER_KEYS


def _project_root() -> Path:
    return Path(getattr(config, "ROOT", Path(__file__).resolve().parent))


def _results_dir() -> Path:
    return Path(getattr(config, "RESULTS_DIR", _project_root() / "results"))


def _charts_dir() -> Path:
    return _results_dir() / "charts"


def _reports_dir() -> Path:
    return _results_dir() / "reports"


def _predictions_dir() -> Path:
    return _results_dir() / "predictions"


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(_project_root().resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _read_csv(path: Path):
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return None
    if frame.empty or frame.dropna(how="all").empty:
        return None
    return frame


STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_INVALID = "invalid"


def _read_json_status(path: Path):
    """Đọc JSON object và phân biệt ba trạng thái: ok / missing / invalid.

    ``invalid`` = file tồn tại nhưng không đọc được hoặc không phải JSON object.
    """
    if not path.is_file():
        return None, STATUS_MISSING
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None, STATUS_INVALID
    if not isinstance(data, dict):
        return None, STATUS_INVALID
    return data, STATUS_OK


def _read_json(path: Path):
    data, _status = _read_json_status(path)
    return data


def _iter_pairs(mapping):
    """Duyệt key của dict, key nông trước rồi mới đệ quy vào dict con."""
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        yield str(key), value
    for value in mapping.values():
        if isinstance(value, dict):
            yield from _iter_pairs(value)


def _as_int(value):
    """Chuyển giá trị về int không âm; bool/NaN/inf/chuỗi rác -> None.

    Không chấp nhận số âm vì epoch và số ảnh không thể âm.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        number = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if _THOUSANDS_INT_RE.fullmatch(text) is not None:
            number = int(text.replace(",", ""))
        elif _PLAIN_INT_RE.fullmatch(text) is not None:
            number = int(text)
        else:
            return None
    else:
        return None
    return number if number >= 0 else None


def _coerce_count(value):
    direct = _as_int(value)
    if direct is not None:
        return direct
    if isinstance(value, dict):
        lowered = {str(key).strip().lower(): item for key, item in value.items()}
        for key in _COUNT_SUBKEYS:
            if key in lowered:
                direct = _as_int(lowered[key])
                if direct is not None:
                    return direct
    return None


# Tên trường thật của training_summary.json được ưu tiên trước alias cũ.
_TOTAL_EPOCH_KEYS = (
    "total_epochs_completed",
    "total_epochs",
    "epochs",
    "num_epochs",
    "n_epochs",
    "total_epoch",
)
_HEAD_EPOCH_KEYS = (
    "classifier_epochs",
    "head_epochs",
    "head_epoch",
    "num_head_epochs",
    "train_head_epochs",
)
_FINETUNE_EPOCH_KEYS = (
    "fine_tune_epochs",
    "finetune_epochs",
    "finetuning_epochs",
    "fine_tuning_epochs",
    "num_finetune_epochs",
)
_BEST_EPOCH_KEYS = (
    "best_global_epoch",
    "best_epoch",
    "best_epoch_index",
    "best_epoch_number",
)


def _find_top_level_int(sources, keys):
    """Đọc khóa cấp 1 của dict, so khớp chính xác và không phân biệt hoa thường.

    Ưu tiên nguồn đứng trước; trong mỗi nguồn, alias đứng trước thắng để tên
    trường thật của bộ training hiện tại được ưu tiên hơn alias cũ. Không đệ
    quy vào dict con để count từng lớp không bị lấy nhầm làm tổng của split.
    """
    aliases = [str(key).strip().casefold() for key in keys]
    for source in sources:
        if not isinstance(source, dict):
            continue
        lowered = {str(key).strip().casefold(): value for key, value in source.items()}
        for alias in aliases:
            if alias not in lowered:
                continue
            number = _coerce_count(lowered[alias])
            if number is not None:
                return number
    return None


_SPLIT_TOTAL_KEYS = {
    "train": ("train_images", "train_count", "train_size", "num_train", "n_train", "train"),
    "val": (
        "validation_images",
        "val_images",
        "val_count",
        "validation_count",
        "val_size",
        "num_val",
        "n_val",
        "validation",
        "val",
    ),
    "test": ("test_images", "test_count", "test_size", "num_test", "n_test", "test"),
}


def _sum_class_split(class_rows, split):
    """Tổng một split từ class_rows; None nếu thiếu số ở bất kỳ lớp nào."""
    if not class_rows:
        return None
    total = 0
    for row in class_rows:
        if not isinstance(row, dict):
            return None
        value = row.get(split)
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        total += value
    return total


def _split_total(split, dataset_summary, training_summary, class_rows):
    """Tổng split theo thứ tự ưu tiên của kế hoạch (Bước 2, quy tắc fallback).

    1. Giá trị cấp 1 trong training_summary.json (số liệu thật của bộ train).
    2. Cộng số ảnh từng lớp từ dataset_summary["counts"][split].
    3. Tổng cấp 1 trong dataset_summary.json — chỉ còn dùng cho dữ liệu cũ
       không có bảng per-class.
    """
    keys = _SPLIT_TOTAL_KEYS[split]
    explicit = _find_top_level_int([training_summary], keys)
    if explicit is not None:
        return explicit
    summed = _sum_class_split(class_rows, split)
    if summed is not None:
        return summed
    return _find_top_level_int([dataset_summary], keys)


def _epochs_from_history() -> dict:
    """Suy ra epoch đã chạy từ training_history.csv sau khi kiểm chứng log.

    Chỉ tin khi ``global_epoch`` là số nguyên duy nhất và phủ đúng dãy 1..N;
    log thiếu epoch, trùng epoch, epoch không nguyên hoặc file rỗng đều bị coi
    là không kiểm chứng được. Không suy ra best epoch từ file này.
    """
    unknown = {"total": None, "head": None, "finetune": None}
    frame = _read_csv(_reports_dir() / HISTORY_FILE)
    if frame is None or "global_epoch" not in frame.columns:
        return unknown
    series = pd.to_numeric(frame["global_epoch"], errors="coerce")
    if series.isna().any() or not (series % 1 == 0).all():
        return unknown
    epochs = sorted({int(value) for value in series})
    total = len(series)
    if len(epochs) != total or epochs != list(range(1, total + 1)):
        return unknown

    result = {"total": total, "head": None, "finetune": None}
    if "stage" not in frame.columns:
        return result
    normalized = frame["stage"].astype(str).str.strip().str.casefold()
    head = int((normalized == "head").sum())
    finetune = int(normalized.isin(("finetune", "fine_tune")).sum())
    if head + finetune == total:
        result["head"] = head
        result["finetune"] = finetune
    return result


def _coerce_float(value):
    """Chuyển giá trị chỉ số về float trong [0, 1]; None nếu không hợp lệ.

    Chấp nhận số thực/số nguyên và chuỗi kiểu ``"0.95"``, ``"95%"``,
    ``"0,95"``. Chuỗi có ``%`` chỉ được chia 100 đúng một lần; số không có
    ``%`` mà nằm trong (1, 100] được hiểu là phần trăm. Sau tối đa một lần
    chuẩn hóa, chỉ nhận giá trị hữu hạn trong [0, 1]; còn lại -> None.
    """
    if value is None or isinstance(value, bool):
        return None
    percent = False
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        percent = text.endswith("%")
        if percent:
            text = text[:-1].strip()
        if "," in text and "." not in text:
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(number):
        return None
    if percent:
        number /= 100.0
    elif 1.0 < number <= 100.0:
        number /= 100.0
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _find_float(sources, keys):
    wanted = {key.lower() for key in keys}
    for source in sources:
        for key, value in _iter_pairs(source):
            if key.strip().lower() in wanted:
                number = _coerce_float(value)
                if number is not None:
                    return number
    return None


def _model_config():
    try:
        cfg = config.load_model_config()
    except Exception:
        return None
    return cfg if isinstance(cfg, dict) else None


def _model_class_names():
    cfg = _model_config()
    if not cfg:
        return []
    names = cfg.get("class_names")
    if not isinstance(names, list):
        return []
    return [name.strip() for name in names if isinstance(name, str) and name.strip()]


def _num_classes():
    cfg = _model_config()
    if not cfg:
        return None
    number = _as_int(cfg.get("num_classes"))
    if number is not None and number > 0:
        return number
    names = cfg.get("class_names")
    if isinstance(names, list) and names:
        return len(names)
    return None


def test_metrics_summary() -> dict:
    """Đọc results/reports/test_metrics.json thành chỉ số test chuẩn hóa.

    Trả ``{"accuracy": float|None, "macro_f1": float|None, "raw": dict|None}``;
    accuracy/macro F1 được quy về thang 0..1, thiếu hoặc không hợp lệ -> None.
    """
    data = _read_json(_reports_dir() / REPORT_FILES["test_metrics"])
    return _summarize_test_metrics(data)


def _summarize_test_metrics(data) -> dict:
    if not isinstance(data, dict):
        return {"accuracy": None, "macro_f1": None, "raw": None}
    return {
        "accuracy": _find_float([data], _TEST_ACCURACY_KEYS),
        "macro_f1": _find_float([data], _TEST_MACRO_F1_KEYS),
        "raw": data,
    }


def _split_name(value):
    if not isinstance(value, str):
        return None
    text = value.strip().casefold()
    for split, aliases in _SPLIT_ALIASES.items():
        if text in aliases:
            return split
    return None


def _new_count_row(rows, label):
    return rows.setdefault(label, {"train": None, "val": None, "test": None})


def _merge_split_counts(rows, mapping):
    """Dạng a: ``{"train": {"fresh_apple": 3000}, "val": {...}}``."""
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        split = _split_name(key)
        if split is None or not isinstance(value, dict):
            continue
        for label, raw in value.items():
            text = str(label).strip()
            count = _coerce_count(raw)
            if not text or count is None:
                continue
            _new_count_row(rows, text)[split] = count


def _merge_class_lists(rows, mapping):
    """Dạng b: ``{"per_class": [{"class": "fresh_apple", "train": 3000}]}``."""
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        if str(key).strip().casefold() not in _CLASS_LIST_KEYS or not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            label = ""
            for name_key in _CLASS_NAME_KEYS:
                for item_key, item_value in item.items():
                    if str(item_key).strip().casefold() == name_key:
                        label = str(item_value).strip() if item_value is not None else ""
                        break
                if label:
                    break
            if not label:
                continue
            row = _new_count_row(rows, label)
            for split, aliases in _SPLIT_ALIASES.items():
                for item_key, item_value in item.items():
                    if str(item_key).strip().casefold() in aliases:
                        count = _coerce_count(item_value)
                        if count is not None:
                            row[split] = count
                        break


def _merge_class_mappings(rows, mapping):
    """Dạng c: ``{"fresh_apple": {"train": 3000, "val": 500, "test": 900}}``."""
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        if not isinstance(value, dict):
            continue
        label = str(key).strip()
        if not label or _split_name(label) is not None or label.casefold() in _CLASS_ROW_SKIP_KEYS:
            continue
        found = {}
        for split, aliases in _SPLIT_ALIASES.items():
            for item_key, item_value in value.items():
                if str(item_key).strip().casefold() in aliases:
                    count = _coerce_count(item_value)
                    if count is not None:
                        found[split] = count
                    break
        if not found:
            continue
        row = _new_count_row(rows, label)
        row.update(found)


def _merge_wrapped_shapes(rows, mapping):
    """Dạng lồng một cấp: ``{"counts": {"train": {class: n}, ...}}``.

    dataset_summary.json thật bọc bảng split trong khóa ``counts``; hàm này
    chỉ xử lý dict con của các khóa không phải tên split, nhờ vậy không đổi
    hành vi của các shape cũ đã hỗ trợ.
    """
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        if _split_name(key) is not None or not isinstance(value, dict):
            continue
        _merge_split_counts(rows, value)
        _merge_class_mappings(rows, value)


def _class_row(label, counts) -> dict:
    return {
        "label": label,
        "train": counts.get("train"),
        "val": counts.get("val"),
        "test": counts.get("test"),
    }


def _parse_class_counts(data, class_names) -> list:
    """Suy ra bảng phân bố lớp từ dataset_summary.json; [] nếu không đáng tin."""
    rows = {}
    _merge_split_counts(rows, data)
    _merge_wrapped_shapes(rows, data)
    _merge_class_lists(rows, data)
    _merge_class_mappings(rows, data)
    usable = {
        label: counts
        for label, counts in rows.items()
        if any(count is not None for count in counts.values())
    }
    if not usable:
        return []

    ordered = []
    used = set()
    lookup = {}
    for label in usable:
        lookup.setdefault(label.casefold(), label)
    for name in class_names:
        actual = lookup.get(name.casefold())
        if actual is None or actual in used:
            continue
        used.add(actual)
        ordered.append(actual)
    ordered.extend(sorted((label for label in usable if label not in used), key=str.casefold))
    return [_class_row(label, usable[label]) for label in ordered]


def existing_chart_paths() -> dict:
    """Trả dict chart_key -> đường dẫn tuyệt đối, chỉ gồm file thực sự tồn tại."""
    found = {}
    for key, filename in CHARTS.items():
        path = _charts_dir() / filename
        if path.is_file():
            found[key] = str(path.resolve())
    return found


def read_comparison():
    """Đọc results/reports/model_comparison.csv; None nếu thiếu/rỗng/lỗi."""
    return _read_csv(_reports_dir() / REPORT_FILES["model_comparison"])


def read_classification_report():
    """Đọc results/reports/classification_report.csv; None nếu thiếu/rỗng/lỗi."""
    return _read_csv(_reports_dir() / REPORT_FILES["classification_report"])


def prediction_example_paths() -> dict:
    """Đường dẫn ảnh ví dụ đúng/sai, None cho ảnh chưa được chép."""
    paths = {}
    for key, filename in PREDICTION_FILES.items():
        path = _predictions_dir() / filename
        paths[key] = str(path.resolve()) if path.is_file() else None
    return paths


def _expected_evidence() -> list[Path]:
    files = [
        _reports_dir() / REPORT_FILES["training_summary"],
        _reports_dir() / REPORT_FILES["test_metrics"],
        _reports_dir() / REPORT_FILES["dataset_summary"],
        _reports_dir() / REPORT_FILES["model_comparison"],
        _reports_dir() / REPORT_FILES["classification_report"],
    ]
    files.extend(_charts_dir() / filename for filename in CHARTS.values())
    files.extend(_predictions_dir() / filename for filename in PREDICTION_FILES.values())
    return files


def missing_evidence() -> list[str]:
    """Liệt kê các file bằng chứng dự kiến nhưng chưa có trong results/."""
    return [_display_path(path) for path in _expected_evidence() if not path.is_file()]


def missing_evidence_messages() -> list[str]:
    """Thông báo tiếng Việt cho từng file bằng chứng còn thiếu (để hiện trên UI)."""
    return [f"{MISSING_PREFIX}: {path}" for path in missing_evidence()]


_TOTAL_HEAD_FINETUNE_CARD_KEYS = ("total_epochs", "head_epochs", "finetune_epochs")

# File có thể cung cấp từng thẻ; dùng để báo "thiếu trường" mà không lặp lại
# thông báo "thiếu file" (missing_files đã phụ trách việc đó).
_CARD_SOURCE_FILES = {
    "total_epochs": ("training_summary",),
    "head_epochs": ("training_summary",),
    "finetune_epochs": ("training_summary",),
    "best_epoch": ("training_summary", "test_metrics"),
    "train_count": ("training_summary", "dataset_summary"),
    "val_count": ("training_summary", "dataset_summary"),
    "test_count": ("training_summary", "dataset_summary"),
    "num_classes": (),
    "test_accuracy": ("test_metrics",),
    "test_macro_f1": ("test_metrics",),
}


def _consistency_warnings(cards, dataset_summary) -> list:
    """Cảnh báo khi các số liệu đọc được mâu thuẫn; không tự sửa số."""
    warnings = []
    total = cards.get("total_epochs")
    head = cards.get("head_epochs")
    finetune = cards.get("finetune_epochs")
    if total is not None and head is not None and finetune is not None:
        if head + finetune != total:
            warnings.append(
                "Inconsistent: head_epochs + finetune_epochs = "
                f"{head + finetune} but total_epochs = {total}."
            )

    train = cards.get("train_count")
    val = cards.get("val_count")
    test = cards.get("test_count")
    if train is not None and val is not None and test is not None:
        n_images = _find_top_level_int([dataset_summary], ("n_images",))
        if n_images is not None and train + val + test != n_images:
            warnings.append(
                "Inconsistent: train_count + val_count + test_count = "
                f"{train + val + test} but dataset_summary.json reports "
                f"n_images = {n_images}."
            )
    return warnings


# Tên khóa JSON thật (schema hiện tại) theo từng file nguồn, để thông báo
# "thiếu trường" nêu đúng tên trường chứ không chỉ tên thẻ UI.
_CARD_FIELD_ALIASES = {
    "total_epochs": {"training_summary": ("total_epochs_completed",)},
    "head_epochs": {"training_summary": ("classifier_epochs",)},
    "finetune_epochs": {"training_summary": ("fine_tune_epochs",)},
    "best_epoch": {
        "training_summary": ("best_global_epoch",),
        "test_metrics": ("best_global_epoch",),
    },
    "train_count": {
        "training_summary": ("train_images",),
        "dataset_summary": ("counts.train",),
    },
    "val_count": {
        "training_summary": ("validation_images",),
        "dataset_summary": ("counts.val",),
    },
    "test_count": {
        "training_summary": ("test_images",),
        "dataset_summary": ("counts.test",),
    },
    "test_accuracy": {"test_metrics": ("accuracy", "test_accuracy")},
    "test_macro_f1": {"test_metrics": ("f1_macro", "test_macro_f1")},
}


def _missing_field_messages(cards, file_status) -> list:
    """Báo thẻ nào thiếu trường dù file nguồn của thẻ vẫn đọc được.

    Thông báo nêu cả tên khóa JSON thật (theo file đọc được) để người dùng
    đối chiếu đúng trường, không chỉ tên thẻ hiển thị trên UI.
    """
    messages = []
    for card_key, source_keys in _CARD_SOURCE_FILES.items():
        if cards.get(card_key) is not None:
            continue
        readable = [key for key in source_keys if file_status.get(key) == STATUS_OK]
        if not readable:
            continue
        alias_names = []
        for key in readable:
            for alias in _CARD_FIELD_ALIASES.get(card_key, {}).get(key, ()):
                if alias not in alias_names:
                    alias_names.append(alias)
        alias_text = ", ".join(alias_names) if alias_names else card_key
        paths = ", ".join(
            _display_path(_reports_dir() / REPORT_FILES[key]) for key in readable
        )
        messages.append(
            f"Could not read the field for card '{card_key}' "
            f"(JSON key: {alias_text}) in {paths}."
        )
    return messages


def get_summary() -> dict:
    """Tổng hợp thẻ số liệu, phân bố lớp và raw JSON từ results/reports/.

    Thẻ nào không tìm thấy trường tương ứng trong file thật thì để None;
    ``class_counts`` là [] khi không suy ra được phân bố lớp đáng tin cậy.
    Không sinh số thay thế, không tự sửa số khi các nguồn mâu thuẫn.
    """
    training_summary, training_status = _read_json_status(
        _reports_dir() / REPORT_FILES["training_summary"]
    )
    test_metrics, test_status = _read_json_status(
        _reports_dir() / REPORT_FILES["test_metrics"]
    )
    dataset_summary, dataset_status = _read_json_status(
        _reports_dir() / REPORT_FILES["dataset_summary"]
    )
    file_status = {
        "training_summary": training_status,
        "test_metrics": test_status,
        "dataset_summary": dataset_status,
    }
    metrics = _summarize_test_metrics(test_metrics)
    class_rows = _parse_class_counts(dataset_summary, _model_class_names())

    cards = {
        "total_epochs": _find_top_level_int([training_summary], _TOTAL_EPOCH_KEYS),
        "head_epochs": _find_top_level_int([training_summary], _HEAD_EPOCH_KEYS),
        "finetune_epochs": _find_top_level_int(
            [training_summary], _FINETUNE_EPOCH_KEYS
        ),
        "best_epoch": _find_top_level_int(
            [training_summary, test_metrics], _BEST_EPOCH_KEYS
        ),
        "train_count": _split_total(
            "train", dataset_summary, training_summary, class_rows
        ),
        "val_count": _split_total("val", dataset_summary, training_summary, class_rows),
        "test_count": _split_total(
            "test", dataset_summary, training_summary, class_rows
        ),
        "num_classes": _num_classes(),
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
    }

    # Chỉ khi summary thiếu epoch mới đối chiếu training_history.csv đã kiểm chứng.
    if any(cards[key] is None for key in _TOTAL_HEAD_FINETUNE_CARD_KEYS):
        history_epochs = _epochs_from_history()
        for card_key, history_key in zip(
            _TOTAL_HEAD_FINETUNE_CARD_KEYS, ("total", "head", "finetune")
        ):
            if cards[card_key] is None and history_epochs[history_key] is not None:
                cards[card_key] = history_epochs[history_key]

    missing_files = missing_evidence()
    return {
        "cards": cards,
        "class_counts": class_rows,
        "raw": {
            "training_summary": training_summary,
            "test_metrics": test_metrics,
            "dataset_summary": dataset_summary,
        },
        "missing_files": missing_files,
        "missing_messages": [f"{MISSING_PREFIX}: {path}" for path in missing_files],
        "warnings": _consistency_warnings(cards, dataset_summary),
        "file_status": file_status,
        "missing_fields": _missing_field_messages(cards, file_status),
    }


# ---------------------------------------------------------------------------
# Extended read-only evidence accessors (UI adapters, no derived invention)
# ---------------------------------------------------------------------------

def _weighted_f1_from_report():
    """Support-weighted F1 from the 'weighted avg' row of classification_report.csv."""
    frame = _read_csv(_reports_dir() / REPORT_FILES["classification_report"])
    if frame is None or "class" not in frame.columns or "f1-score" not in frame.columns:
        return None
    for _, row in frame.iterrows():
        name = str(row.get("class") or "").strip().casefold()
        if name in ("weighted avg", "weighted average", "weighted_avg"):
            return _coerce_float(row.get("f1-score"))
    return None


def _as_nonnegative_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _find_scalar(sources, keys):
    wanted = {key.casefold() for key in keys}
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            if str(key).strip().casefold() in wanted:
                number = _as_nonnegative_float(value)
                if number is not None:
                    return number
    return None


def extended_test_metrics() -> dict:
    """Normalized test metrics beyond accuracy/F1, read from test_metrics.json."""
    data = _read_json(_reports_dir() / REPORT_FILES["test_metrics"])
    if not isinstance(data, dict):
        return {
            "accuracy": None,
            "macro_f1": None,
            "macro_precision": None,
            "macro_recall": None,
            "weighted_f1": None,
            "n_test": None,
            "mean_inference_seconds": None,
            "best_epoch": None,
            "best_stage": None,
            "best_validation_macro_f1": None,
        }
    base = _summarize_test_metrics(data)
    return {
        "accuracy": base["accuracy"],
        "macro_f1": base["macro_f1"],
        "macro_precision": _find_float(
            [data], ("precision_macro", "test_precision_macro", "macro_precision")
        ),
        "macro_recall": _find_float(
            [data], ("recall_macro", "test_recall_macro", "macro_recall")
        ),
        "weighted_f1": _weighted_f1_from_report()
        or _find_float([data], ("f1_weighted", "weighted_f1", "test_weighted_f1")),
        "n_test": _find_top_level_int([data], ("n_test", "test_count")),
        "mean_inference_seconds": _find_scalar(
            [data], ("mean_inference_seconds_per_image",)
        ),
        "best_epoch": _find_top_level_int([data], _BEST_EPOCH_KEYS),
        "best_stage": str(data.get("best_stage")) if data.get("best_stage") is not None else None,
        "best_validation_macro_f1": _find_float([data], _BEST_VALIDATION_KEYS),
    }


_BEST_VALIDATION_KEYS = (
    "best_validation_macro_f1",
    "val_macro_f1",
    "validation_macro_f1",
)


def read_training_history():
    """training_history.csv (real epoch log) or None when absent/empty."""
    return _read_csv(_reports_dir() / HISTORY_FILE)


def read_training_config() -> dict | None:
    return _read_json(_reports_dir() / "training_config.json")


def read_test_predictions():
    """Per-image test predictions (test_predictions.csv) or None."""
    return _read_csv(_reports_dir() / "test_predictions.csv")


def read_original_only_metrics() -> dict | None:
    return _read_json(_reports_dir() / "original_only_test_metrics.json")


def read_group_split_audit() -> dict | None:
    return _read_json(_reports_dir() / "group_split_audit.json")


def read_environment() -> dict | None:
    return _read_json(_reports_dir() / "environment.json")


def artifact_sizes() -> list[dict]:
    """Real artifact sizes measured from models/ (no estimates)."""
    entries = [
        ("MobileNetV2 (ONNX)", "mobilenetv2.onnx", "deployment"),
        ("k-NN pipeline", "baseline_knn.joblib", "deployment"),
        ("Linear SVM pipeline", "baseline_linear_svm.joblib", "deployment"),
        ("Best checkpoint (PyTorch)", "best_model.pth", "provenance"),
    ]
    results = []
    model_dir = Path(getattr(config, "MODEL_DIR", _project_root() / "models"))
    for label, filename, role in entries:
        path = model_dir / filename
        if path.is_file():
            results.append(
                {
                    "label": label,
                    "filename": filename,
                    "bytes": path.stat().st_size,
                    "role": role,
                }
            )
    return results


def confusion_matrix() -> dict | None:
    """Confusion matrix computed from the verified per-image test log."""
    frame = read_test_predictions()
    if frame is None or "true_label" not in frame.columns or "pred_label" not in frame.columns:
        return None
    labels = _model_class_names()
    if not labels:
        labels = sorted(
            set(frame["true_label"].astype(str)) | set(frame["pred_label"].astype(str))
        )
    known = set(labels)
    matrix = [[0 for _ in labels] for _ in labels]
    index = {label: position for position, label in enumerate(labels)}
    n = 0
    for true_label, pred_label in zip(frame["true_label"].astype(str), frame["pred_label"].astype(str)):
        if true_label not in known or pred_label not in known:
            return None
        matrix[index[true_label]][index[pred_label]] += 1
        n += 1
    if n == 0:
        return None
    return {"labels": labels, "matrix": matrix, "n": n}


def extra_chart_paths() -> dict:
    """Optional exported figures that may be present in results/charts/."""
    found = {}
    for key, filename in EXTRA_CHARTS.items():
        path = _charts_dir() / filename
        if path.is_file():
            found[key] = str(path.resolve())
    return found
