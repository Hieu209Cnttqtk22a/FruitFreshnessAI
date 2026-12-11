# 07. Hướng dẫn lập trình đơn giản từ đầu đến cuối

## Bước 1 — Tạo cây project

Bạn đã có bốn file trong `models/`. Tạo thêm thư mục `results/charts/`, `results/reports/`, `results/predictions/`, `data/`, `tests/` và các file `.py` theo [06](06_CAU_TRUC_CODE.md). **Không đổi tên model**.

## Bước 2 — Khai báo dependencies

File `requirements.txt` dự kiến:

```text
gradio
onnxruntime
numpy
Pillow
scikit-learn==1.6.1
joblib
pandas
```

`scikit-learn==1.6.1` theo `reports/environment.json` của lần training: điều này giúp giảm nguy cơ không tương thích khi `joblib.load`. Phiên bản Python và các package khác vẫn cần thử thực tế trên laptop; nếu có lỗi cài đặt, ghi lại môi trường đang hoạt động. Không yêu cầu `torch`/`torchvision` cho phiên bản chỉ suy luận ONNX CPU.

## Bước 3 — Đọc cấu hình, không nhúng class map lung tung

```python
# config.py — ví dụ nhỏ
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

def load_config():
    with (MODEL_DIR / "model_config.json").open(encoding="utf-8") as f:
        cfg = json.load(f)
    assert len(cfg["class_names"]) == cfg["num_classes"] == 6
    return cfg
```

## Bước 4 — Viết `features.py`

Chép và kiểm thử hai hàm từ [04](04_MODEL_VA_TIEN_XU_LY.md): `preprocess_mobilenet()` cho ONNX; `rgb_histogram()` cho k-NN và SVM. Đảm bảo đầu ra lần lượt `(1,3,224,224)` và `(96,)`.

## Bước 5 — Viết `predict.py`

Chia rõ ba thao tác:

1. **Load model một lần** ở khi mở app hoặc bằng cache.
2. **Preprocess theo tên model**.
3. **Predict và giải mã** về 1/6 nhãn + thời gian.

Mẫu ngắn **minh họa API**, không thay thế kiểm thử:

```python
# predict.py — các ý chính, không phải toàn bộ file
import joblib
import numpy as np
import onnxruntime as ort
from config import MODEL_DIR, load_config
from features import preprocess_mobilenet, rgb_histogram

cfg = load_config()
labels = cfg["class_names"]
onnx = ort.InferenceSession(str(MODEL_DIR / "mobilenetv2.onnx"),
                            providers=["CPUExecutionProvider"])
knn = joblib.load(MODEL_DIR / "baseline_knn.joblib")
svm = joblib.load(MODEL_DIR / "baseline_linear_svm.joblib")

def infer_label(image, model_name):
    if model_name == "MobileNetV2":
        x = preprocess_mobilenet(image, cfg)
        scores = onnx.run(None, {onnx.get_inputs()[0].name: x})[0][0]
        return labels[int(np.argmax(scores))]
    vector = rgb_histogram(image).reshape(1, -1)
    estimator = knn if model_name == "k-NN" else svm
    return labels[int(estimator.predict(vector)[0])]
```

Ở code chính thức cần thêm: validate tên model, bắt lỗi, kiểm tra đầu ra, xử lý score đúng loại, đo latency, và đảm bảo không dùng lại kết quả cũ khi request thất bại.

## Bước 6 — Viết `reporting.py`

Dùng `pandas.read_csv` và `json.load` đọc file nguồn; cho đường dẫn PNG vào component `gr.Image`. Nếu file thiếu, tạo thông báo `Chưa có file kết quả`, không tự vẽ biểu đồ giả.

## Bước 7 — Viết `history.py`

Dùng `csv.DictWriter` hoặc pandas append để ghi lịch sử cục bộ. Chỉ tính `correct` nếu có `ground_truth`. Nếu không có, lưu rỗng. Tạo thư mục `data/` nếu chưa tồn tại. Nếu muốn tab lịch sử đơn giản hơn, chỉ ghi khi bấm nút “Lưu kiểm thử”, không lưu mỗi lần upload.

## Bước 8 — Xây `app.py` với 6 trang

Mở Gradio Blocks; mỗi nút gọi callback `predict_one`, `predict_all`, `get_summary` hoặc `append_record`. Không viết toán ML trong callback của giao diện. Mỗi callback chỉ đổi dữ liệu thành định dạng UI cần hiển thị.

## Bước 9 — Kiểm tra thật trước khi demo

- Dùng ảnh biết rõ nhãn, chạy lần lượt 3 model.
- Thử ảnh hỏng không decode được.
- Thử mở app khi tạm đổi tên file model (rồi đổi lại) để xem thông báo lỗi.
- So kết quả ONNX và file code dự đoán gốc trên ít nhất vài ảnh cố định.
- Thử tắt/chạy lại ứng dụng và mở trên trình duyệt.

## Bước 10 — Chép bằng chứng Chương 3

Đưa PNG/CSV/JSON đã có từ lần training 50 epochs vào `results/` theo [08](08_KET_QUA_VA_BAO_CAO.md). Kiểm tra Training Analytics hiển thị được các file **thật** và có chú thích hạn chế dataset.

## Điều tuyệt đối tránh

- Không gọi `knn.fit()` hoặc `svm.fit()` trong app: hai file joblib đã fit.
- Không chạy lại MobileNetV2 training.
- Không tự chuyển SVM margin thành phần trăm.
- Không thay đổi resize/normalization so với lúc train.
- Không viết demo nhận diện nhiều quả hay vẽ bounding box nếu không có detector.
