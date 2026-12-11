# 03. Kiến trúc hệ thống

## 3.1. Nguyên tắc thiết kế

Xây một ứng dụng **Gradio local duy nhất**, không microservice, không database, không GPU bắt buộc. Giao diện và model được chia thành ba phần logic để dễ giải thích:

1. **UI:** nhận ảnh, chọn mô hình, hiển thị kết quả.
2. **Inference:** tiền xử lý ảnh, chạy model và giải mã kết quả.
3. **Evidence:** đọc biểu đồ/báo cáo đã lưu trong quá trình training.

## 3.2. Sơ đồ xử lý

```mermaid
flowchart TD
    A[Người dùng chọn ảnh] --> B[Đọc ảnh và kiểm tra]
    B --> C{Chọn model}
    C -->|MobileNetV2| D[Resize 232 và crop 224\nChuẩn hóa ImageNet]
    C -->|k-NN / Linear SVM| E[Resize 128 x 128\nHistogram RGB 96 chiều]
    D --> F[ONNX Runtime]
    E --> G[k-NN .joblib]
    E --> H[Linear SVM .joblib]
    F --> I[Giải mã index theo model_config.json]
    G --> I
    H --> I
    I --> J[Hiển thị nhãn và latency]
    K[reports + charts] --> L[Tab Training & Evaluation]
    M[Thử nghiệm có nhãn thật] --> N[Lịch sử CSV cục bộ]
```

## 3.3. Phân biệt hai luồng

**Luồng lịch sử (chạy trên Colab trước đây):** Dataset → train MobileNetV2 50 epochs; baseline k-NN/SVM → xuất `.onnx`, `.joblib`, `.csv`, `.png`.

**Luồng ứng dụng hiện tại:** Ảnh từ người dùng → đọc model **đã học** → predict. Hai luồng này không trộn nhau. Ứng dụng tuyệt đối không gọi lại notebook, không `fit()` model và không cần dataset 13.599 ảnh.

## 3.4. Các thành phần file

- `app.py`: build shell Gradio 6 trang, callback và wiring sự kiện.
- `theme.py`: design tokens, CSS Dark/Light, JS cho sidebar/theme/count-up.
- `ui.py`: renderer HTML/SVG (dashboard, result panel, charts, history, evidence).
- `config.py`: đường dẫn, đọc cấu hình 6 lớp.
- `features.py`: preprocessing của hai nhánh.
- `predict.py`: nạp model một lần, predict một hoặc cả ba.
- `reporting.py`: đọc evidence JSON/CSV (metrics, confusion matrix, artifact sizes).
- `history.py`: ghi/đọc/tìm/lọc/xóa lịch sử CSV.

Cách chia trên nhỏ hơn cách tách hàng chục module, nhưng vẫn đủ tách UI khỏi xử lý ảnh và model.

## 3.5. Nguyên tắc tránh lỗi tích hợp

- Không dùng chung preprocessing MobileNetV2 với k-NN/SVM.
- Không sắp xếp nhãn ở UI theo ý thích; phải lấy **ordered labels** từ JSON.
- ONNX trả về `logits`: softmax là bước xử lý sau model nếu muốn hiển thị điểm.
- k-NN dựa vào histogram và lân cận; Linear SVM dựa vào decision margin.
- Hai model joblib đã chứa `StandardScaler` trong pipeline: **không scale thêm một lần nữa**.
- Nạp `.joblib` chỉ từ file đáng tin cậy của nhóm, không upload model joblib từ người dùng.
- Dự đoán lần đầu có thể chậm hơn vì khởi tạo model; latency báo cáo nên đo sau khi load.

## 3.6. Thiết kế đo thời gian

Sử dụng `time.perf_counter()` quanh đoạn: preprocess + inference + decode. Không tính thời gian upload file từ trình duyệt hoặc thời gian người dùng nhìn kết quả. Dùng cùng nguyên tắc đo cho ba model; khi cần, có thể hiển thị riêng thời gian model-only.
