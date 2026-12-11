# 06. Cấu trúc source và hợp đồng hàm

## 6.1. Cây thư mục hiện tại

```text
FruitFreshnessAI/
├── app.py                     # build_app(): shell 6 trang + callbacks
├── theme.py                   # design tokens, CSS dark/light, head JS (nav/theme/count-up)
├── ui.py                      # renderer HTML/SVG: dashboard, result panel, charts, history
├── config.py                  # đường dẫn + đọc model_config.json
├── features.py                # preprocess_mobilenet + rgb_histogram
├── predict.py                 # nạp 3 model, suy luận, class_scores
├── reporting.py               # đọc bằng chứng trong results/ (JSON/CSV)
├── history.py                 # lưu/tìm/lọc/xóa lịch sử CSV
├── models/                    # ONNX + 2 joblib + model_config.json (KHÔNG sửa)
├── results/                   # charts/, reports/, predictions/
├── data/                      # prediction_history.csv (tự tạo)
├── tests/
│   ├── test_smoke.py          # config/preprocess/predict/history/shell/evidence
│   ├── test_ui.py             # callbacks + renderers
│   └── test_reporting.py      # schema reporting và các reader mới
├── requirements.txt
├── run_app.bat
├── README.md
└── docs/
```

## 6.2. Vai trò từng file Python

| File | Hàm/chức năng chính | Không nên làm |
|---|---|---|
| `config.py` | `load_model_config()`, `missing_model_files()` | Training hoặc xử lý ảnh |
| `features.py` | `preprocess_mobilenet(image, cfg)`, `rgb_histogram(image)` | Tự nạp model |
| `predict.py` | `get_models()`, `model_status()`, `predict_one()`, `predict_all()` | Vẽ giao diện |
| `reporting.py` | `get_summary()`, `extended_test_metrics()`, `confusion_matrix()`, `artifact_sizes()`, `read_training_history()` | Sinh số liệu/biểu đồ giả |
| `history.py` | `append_record()`, `read_history()`, `search_records()`, `filter_records()`, `clear_history()`, `export_csv_path()` | Lưu ảnh gốc |
| `theme.py` | `PAGE_META`, `APP_CSS`, `head_js()`, `head_html()` | Chứa logic ML/business |
| `ui.py` | `kpi_card()`, `analysis_panel_html()`, `training_curves_html()`, `confusion_matrix_html()`, ... | Gọi model hoặc đọc file trực tiếp |
| `app.py` | `build_app()`, `run_classification()`, `run_comparison()`, `run_testing()`, `refresh_evidence()` | Viết lại thuật toán ML |
| `tests/*` | kiểm tra contract, bằng chứng, callback | Ghi vào `data/`/`results/` thật |

## 6.3. Hợp đồng kết quả suy luận

Cả ba model trả cùng một dictionary:

```python
{
  "model": "k-NN",
  "label": "rotten_banana",
  "fruit": "Banana",
  "freshness": "Rotten",
  "score": 0.71,
  "score_type": "vote_fraction",
  "class_scores": [0.02, 0.03, 0.04, 0.08, 0.71, 0.12],
  "latency_ms": 10.4,
  "error": None
}
```

- `class_scores` là output thật của model:
  - MobileNetV2: softmax 6 logits (chưa hiệu chuẩn).
  - k-NN: `predict_proba` của pipeline (neighbour vote share).
  - Linear SVM: `decision_function` 6 margins có dấu — **không phải phần trăm**.
- Khi lỗi: `label=None`, `error` mô tả lỗi bằng tiếng Anh; không bịa nhãn thay thế.
- UI không so sánh trực tiếp ba thang điểm và không chuyển margin thành %.

## 6.4. Luồng UI chính

```python
with gr.Blocks(title="FruitFreshnessAI — Fruit Quality Intelligence") as demo:
    with gr.Row(elem_id="ff-app"):
        with gr.Column(elem_id="ff-sidebar"):
            gr.HTML(ui.sidebar_html(predict.model_status()))
        with gr.Column(elem_id="ff-main"):
            gr.HTML(ui.topbar_html(predict.model_status()))
            with gr.Tabs(elem_id="ff-tabs", selected="dashboard"):
                with gr.Tab("Dashboard", id="dashboard"): ...
                with gr.Tab("Fruit Classification", id="classification"):
                    shared_image = gr.Image(type="filepath", sources=["upload", "clipboard"])
                    ...
                with gr.Tab("Model Comparison", id="comparison"): ...
                with gr.Tab("Training Analytics", id="training"): ...
                with gr.Tab("Architecture & Methodology", id="architecture"): ...
                with gr.Tab("Testing & History", id="testing"): ...
```

- Chỉ có **một** `gr.Image` tương tác, nằm trong trang Classification; Comparison/Testing dùng lại qua callback `shared_image.change`.
- Tab nav gốc được ẩn bằng CSS; sidebar link gọi `.click()` trên tab tương ứng (client-side, không server roundtrip).
- `gr.HTML` chỉ nhận chuỗi đã render từ `ui.py`; mọi giá trị động được HTML-escape.

## 6.5. Quy tắc đường dẫn và dữ liệu

- Không hardcode đường dẫn tuyệt đối; dùng `Path(__file__).resolve().parent` trong `config.py`.
- `models/` chỉ chứa artifact suy luận; `results/` chỉ chứa bằng chứng training.
- `data/prediction_history.csv` là dữ liệu local, chỉ lưu tên file + metadata, không lưu ảnh.
- App không ghi đè `results/`, không sửa checkpoint, không train lại.
