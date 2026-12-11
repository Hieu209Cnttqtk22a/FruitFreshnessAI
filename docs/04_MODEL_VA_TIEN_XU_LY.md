# 04. Ba model và preprocessing đúng theo training

> Đây là tài liệu quan trọng nhất về **tính đúng kỹ thuật**. Các thông số dưới đây được đối chiếu với notebook và `model_config.json` trong ZIP kết quả đã cung cấp. Không tự thay thông số theo cảm tính.

## 4.1. File đầu vào

```text
FruitFreshnessAI/models/
├── mobilenetv2.onnx
├── baseline_knn.joblib
├── baseline_linear_svm.joblib
└── model_config.json
```

| File | Đọc bằng | Chứa gì? |
|---|---|---|
| `mobilenetv2.onnx` | `onnxruntime.InferenceSession` | Mạng CNN đã học |
| `baseline_knn.joblib` | `joblib.load` | `Pipeline(StandardScaler, KNeighborsClassifier)` |
| `baseline_linear_svm.joblib` | `joblib.load` | `Pipeline(StandardScaler, LinearSVC)` |
| `model_config.json` | `json.load` | class order, size, mean/std, output logits |

Hai file `joblib` đã có cả scaler — không tạo `StandardScaler()` mới khi dự đoán.

## 4.2. Thứ tự nhãn cố định

Đọc key `class_names` từ JSON. Tại thời điểm training, dữ liệu có thứ tự:

```python
[
    "fresh_apple", "fresh_banana", "fresh_orange",
    "rotten_apple", "rotten_banana", "rotten_orange"
]
```

Các dự đoán của ba model được giải mã về cùng danh sách này. Không hardcode thứ tự khác, không nhầm nhãn `fresh_banana` với `rotten_banana`.

## 4.3. Preprocessing MobileNetV2 / ONNX

Theo `model_config.json`:

| Thuộc tính | Giá trị |
|---|---|
| `rgb` | `true` |
| `resize_shorter_side` | 232 |
| `center_crop` / `image_size` | 224 × 224 |
| `resize_interpolation` | bilinear |
| `mean` | `[0.485, 0.456, 0.406]` |
| `std` | `[0.229, 0.224, 0.225]` |
| Tensor | `float32`, layout `NCHW`, batch 1 |
| ONNX output | `logits`, 6 điểm (chưa softmax) |

Ví dụ **minh họa đơn giản** cho hàm preprocessing, cần so kết quả với notebook đã train khi triển khai:

```python
import numpy as np
from PIL import ImageOps, Image

def preprocess_mobilenet(image, cfg):
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    short = cfg["resize_shorter_side"]
    # Giữ tỉ lệ ảnh, đưa cạnh ngắn về 232.
    new_w, new_h = int(short * w / min(w, h)), int(short * h / min(w, h))
    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    s = cfg["center_crop"]
    left, top = (new_w - s) // 2, (new_h - s) // 2
    image = image.crop((left, top, left + s, top + s))
    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - np.array(cfg["mean"], dtype=np.float32)) / np.array(cfg["std"], dtype=np.float32)
    return np.transpose(x, (2, 0, 1))[None].astype(np.float32)
```

**Lưu ý:** Phải kiểm chứng phần resize với phép biến đổi gốc của `torchvision.transforms.Resize` trên vài ảnh đại diện; sự khác biệt nhỏ giữa Pillow/torchvision có thể gây sai lệch điểm dự đoán. Không kết luận “tương đương 100%” chỉ từ code nhìn giống nhau.

## 4.4. Preprocessing k-NN / SVM

Notebook đã huấn luyện hai baseline trên **RGB Color Histogram**, không phải trực tiếp dùng pixels 224 × 224.

1. `ImageOps.exif_transpose()` để xử lý hướng ảnh EXIF.
2. `.convert('RGB')`.
3. `.resize((128, 128))` theo cách Pillow trong notebook.
4. Tính histogram **32 bins** trong dải `[0,256)` cho mỗi kênh R/G/B.
5. Chuẩn hóa từng histogram bằng tổng số pixel của kênh.
6. Nối 3 histogram: **96 giá trị float32**, đưa vào pipeline joblib.

```python
import numpy as np
from PIL import ImageOps

def rgb_histogram(image):
    arr = np.asarray(
        ImageOps.exif_transpose(image).convert("RGB").resize((128, 128)),
        dtype=np.uint8
    )
    vectors = []
    for channel in range(3):
        h = np.histogram(arr[:, :, channel], bins=32, range=(0, 256))[0]
        h = h.astype(np.float32)
        vectors.append(h / max(1.0, float(h.sum())))
    return np.concatenate(vectors).astype(np.float32)  # shape (96,)
```

Lúc dự đoán: `model.predict(histogram[None, :])[0]`. Không tính lại scaler bên ngoài pipeline.

## 4.5. Đầu ra và cách hiển thị score

| Mô hình | Lấy nhãn | Điểm số hiển thị |
|---|---|---|
| MobileNetV2 | `argmax(logits)` | Có thể hiển thị `softmax(logits)`, ghi rõ là *model score*, chưa hiệu chuẩn |
| k-NN | `.predict()` | Nếu dùng `.predict_proba()`, ghi là **tỷ lệ phiếu có trọng số**, không gọi xác suất chính xác tuyệt đối |
| Linear SVM | `.predict()` | `.decision_function()` là **margin**, **không phải phần trăm confidence** |

Tốt nhất ở giao diện: có cột **Nhãn dự đoán**, **Loại điểm**, **Giá trị**, **Thời gian xử lý**; chỗ không có điểm phù hợp có thể để `—`.

## 4.6. Thông số baseline đã xác nhận

- k-NN được chọn từ các `k` = 3, 5, 7; cấu hình thắng trong lần chạy hiện tại: **k=7, weights=distance**.
- Linear SVM được chọn từ các `C` = 0.1, 1, 10; cấu hình thắng: **C=1**, `class_weight='balanced'`.
- Hai baseline được fit trên **8.000 ảnh train** (lấy mẫu phân tầng), không phải toàn bộ 9.513 ảnh của MobileNetV2.
- Môi trường huấn luyện ghi nhận scikit-learn **1.6.1**. Nếu joblib lỗi khi load trên máy khác, thử môi trường tương thích trước; không train lại một cách âm thầm.

## 4.7. Kiểm tra an toàn khi chạy

- Đọc cấu hình và kiểm tra có đúng 6 nhãn duy nhất.
- Kiểm tra tensor ONNX `1×3×224×224` và đầu ra 6 điểm.
- Với k-NN/SVM, kiểm tra vector có 96 chiều; đối chiếu `classes_` với các index 0..5.
- Từ một ảnh cố định, thử dự đoán lặp lại hai lần; nhãn không được thay đổi.
- **Bảo mật:** `joblib.load()` chỉ dùng cho file nhóm tự huấn luyện, không cho người dùng upload model `.pkl`/`.joblib` tùy ý.
