"""Lịch sử kiểm thử cục bộ: CSV append-only, không lưu ảnh gốc."""

import csv
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

import config

COLUMNS = ["timestamp", "filename", "model", "predicted", "ground_truth", "correct", "latency_ms"]
HISTORY_COLUMNS = COLUMNS

FILTER_ALL = "All"
OUTCOME_CORRECT = "Correct"
OUTCOME_WRONG = "Incorrect"
OUTCOME_UNLABELED = "Unlabeled"
OUTCOMES = [FILTER_ALL, OUTCOME_CORRECT, OUTCOME_WRONG, OUTCOME_UNLABELED]

_EMPTY_DISPLAY = "—"

_UNKNOWN_GROUND_TRUTH = {
    "",
    "không rõ",
    "khong ro",
    "không biết",
    "khong biet",
    "chưa biết",
    "chua biet",
    "không có",
    "khong co",
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "—",
    "-",
}
_EMPTY_VALUES = {"", "nan", "none", "null"}


def _project_root() -> Path:
    return Path(getattr(config, "ROOT", Path(__file__).resolve().parent))


def _history_path() -> Path:
    configured = getattr(config, "HISTORY_PATH", None)
    if configured:
        return Path(configured)
    data_dir = Path(getattr(config, "DATA_DIR", _project_root() / "data"))
    return data_dir / "prediction_history.csv"


def _clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in _EMPTY_VALUES else text


def _basename(value) -> str:
    text = _clean_text(value)
    if not text:
        return ""
    return Path(text.replace("\\", "/")).name


def _format_latency(value) -> str:
    text = _clean_text(value)
    if not text:
        return ""
    try:
        return str(round(float(text), 2))
    except ValueError:
        return ""


def _build_row(filename, model, predicted, ground_truth, latency_ms) -> dict:
    truth = _clean_text(ground_truth)
    if truth.casefold() in _UNKNOWN_GROUND_TRUTH:
        truth = ""
    label = _clean_text(predicted)
    # Chỉ chấm đúng/sai khi có cả nhãn thật và nhãn dự đoán thật.
    correct = str(truth == label) if truth and label else ""
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": _basename(filename),
        "model": _clean_text(model),
        "predicted": label,
        "ground_truth": truth,
        "correct": correct,
        "latency_ms": _format_latency(latency_ms),
    }


def _read_header(path: Path) -> list:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            line = handle.readline()
    except (OSError, ValueError):
        return []
    if not line.strip():
        return []
    return [cell.strip() for cell in next(csv.reader([line]), [])]


def _read_rows(path: Path):
    rows = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                rows.append({column: _clean_text(raw.get(column)) for column in COLUMNS})
    except (OSError, ValueError, csv.Error):
        return None
    return rows


def _write_all(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})
    os.replace(temp_path, path)


def _ensure_trailing_newline(path: Path) -> None:
    try:
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            last = handle.read(1)
    except OSError:
        return
    if last not in (b"\n", b"\r"):
        with path.open("ab") as handle:
            handle.write(b"\n")


def _append_row(path: Path, row: dict) -> None:
    _ensure_trailing_newline(path)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([row[column] for column in COLUMNS])


def _append_aligned(path: Path, header, row: dict) -> None:
    """File có header lạ không đọc được: chỉ ghi các cột quen thuộc, giữ nguyên file."""
    _ensure_trailing_newline(path)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([row.get(column, "") for column in header])


def append_record(filename, model, predicted, ground_truth=None, latency_ms=None) -> dict:
    """Thêm một dòng lịch sử; chỉ đánh giá đúng/sai khi có nhãn thật."""
    row = _build_row(filename, model, predicted, ground_truth, latency_ms)
    path = _history_path()
    header = _read_header(path) if path.is_file() else []

    if header == COLUMNS:
        _append_row(path, row)
    elif not header:
        _write_all(path, [row])
    else:
        rows = _read_rows(path)
        if rows is None:
            _append_aligned(path, header, row)
        else:
            rows.append(row)
            _write_all(path, rows)
    return row


def read_history() -> pd.DataFrame:
    """Đọc lịch sử với đúng COLUMNS; trả DataFrame rỗng nếu chưa có file."""
    path = _history_path()
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return pd.DataFrame(columns=COLUMNS)
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except (OSError, ValueError):
        return pd.DataFrame(columns=COLUMNS)
    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[COLUMNS]


def export_csv_path() -> str:
    """Đảm bảo file CSV tồn tại (tối thiểu có header) và trả đường dẫn dạng str.

    ``gr.File`` của Gradio chỉ nhận chuỗi đường dẫn, không nhận ``pathlib.Path``.
    """
    path = _history_path()
    if not path.is_file() or path.stat().st_size == 0:
        _write_all(path, [])
    return str(path.resolve())


def display_correct(value) -> str:
    """Nhãn hiển thị của cột đúng/sai: Đúng, Sai hoặc Chưa đánh giá."""
    text = _clean_text(value)
    if not text or text == _EMPTY_DISPLAY:
        return OUTCOME_UNLABELED
    lowered = text.casefold()
    if lowered in {"true", "1"}:
        return OUTCOME_CORRECT
    if lowered in {"false", "0"}:
        return OUTCOME_WRONG
    return text


def display_ground_truth(value) -> str:
    """Nhãn thật để hiển thị; nhãn chưa biết/không có -> dấu —."""
    text = _clean_text(value)
    if not text or text.casefold() in _UNKNOWN_GROUND_TRUTH:
        return _EMPTY_DISPLAY
    return text


def filter_records(frame, model=FILTER_ALL, outcome=FILTER_ALL) -> pd.DataFrame:
    """Lọc lịch sử theo model và kết quả đúng/sai.

    Nhận DataFrame (hoặc None); không lỗi khi thiếu cột hoặc bảng rỗng.
    """
    if not isinstance(frame, pd.DataFrame):
        return pd.DataFrame(columns=COLUMNS)
    if frame.empty:
        if all(column in frame.columns for column in COLUMNS):
            return frame.copy()
        return pd.DataFrame(columns=COLUMNS)

    required = []
    if model != FILTER_ALL:
        required.append("model")
    if outcome != FILTER_ALL:
        required.append("correct")
    if any(column not in frame.columns for column in required):
        return pd.DataFrame(columns=COLUMNS)

    mask = pd.Series(True, index=frame.index)
    if model != FILTER_ALL:
        mask = mask & (frame["model"].fillna("").astype(str).str.strip() == str(model).strip())
    if outcome != FILTER_ALL:
        mask = mask & (frame["correct"].map(display_correct) == outcome)
    return frame.loc[mask].copy()


def accuracy_stats(frame) -> dict:
    """Thống kê đúng/sai trên các dòng có nhãn thật (không tính dòng chưa đánh giá)."""
    stats = {"total": 0, "labeled": 0, "correct": 0, "wrong": 0, "accuracy": None}
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return stats

    stats["total"] = int(len(frame))
    if "ground_truth" in frame.columns:
        labeled_mask = frame["ground_truth"].map(display_ground_truth) != _EMPTY_DISPLAY
    else:
        labeled_mask = pd.Series(False, index=frame.index)
    if "correct" in frame.columns:
        outcomes = frame["correct"].map(display_correct)
    else:
        outcomes = pd.Series(OUTCOME_UNLABELED, index=frame.index)

    labeled = int(labeled_mask.sum())
    correct = int((labeled_mask & (outcomes == OUTCOME_CORRECT)).sum())
    wrong = int((labeled_mask & (outcomes == OUTCOME_WRONG)).sum())
    stats["labeled"] = labeled
    stats["correct"] = correct
    stats["wrong"] = wrong
    stats["accuracy"] = (correct / labeled) if labeled > 0 else None
    return stats


def search_records(frame, query):
    """Filter history rows by a case-insensitive substring across every column."""
    if not isinstance(frame, pd.DataFrame):
        return pd.DataFrame(columns=COLUMNS)
    if frame.empty or not str(query or "").strip():
        return frame.copy()
    needle = str(query).strip().casefold()
    matches = pd.Series(False, index=frame.index)
    for column in frame.columns:
        values = frame[column].fillna("").astype(str).str.casefold()
        matches = matches | values.str.contains(needle, regex=False, na=False)
    return frame.loc[matches].copy()


def clear_history() -> int:
    """Delete every saved row (header kept) and return how many rows were removed."""
    frame = read_history()
    removed = int(len(frame))
    _write_all(_history_path(), [])
    return removed
