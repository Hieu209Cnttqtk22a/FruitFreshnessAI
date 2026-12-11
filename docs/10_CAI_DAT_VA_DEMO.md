# 10. Cài đặt và chạy demo trên laptop

## 10.1. Điều kiện chuẩn bị

- Python tương thích với các thư viện trong `requirements.txt`.
- Bốn file model/config trong thư mục `models/`.
- File source ứng dụng **sau khi được lập trình** (xem [06](06_CAU_TRUC_CODE.md)).
- Kết quả training trong `results/` nếu muốn hiển thị Training Analytics.
- Không cần Google Colab, GPU T4, ZIP dataset gốc hoặc kết nối Drive khi dự đoán.

## 10.2. Cài trên Windows (PowerShell trong VS Code)

```powershell
cd đường_dẫn_đến\FruitFreshnessAI
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Nếu PowerShell chặn activation, có thể dùng trực tiếp `\.venv\Scripts\python.exe app.py` sau khi cài dependency cho đúng interpreter, hoặc mở CMD và dùng `\.venv\Scripts\activate.bat`.

Ví dụ địa chỉ Gradio thường là `http://127.0.0.1:7860`, nhưng đọc địa chỉ chính xác từ dòng terminal khi chạy. Đóng app bằng `Ctrl+C`.

## 10.3. Quy trình kiểm tra trước giờ trình bày

1. Khởi động laptop, mở VS Code vào **đúng thư mục project**.
2. Bật virtual environment, chạy `python app.py`.
3. Test một ảnh đã biết nhãn với MobileNetV2.
4. Test cùng ảnh bằng k-NN/SVM.
5. Kiểm tra Training Analytics hiển thị biểu đồ không thiếu file.
6. Dùng ảnh khác chưa có trong dataset để kiểm thử Testing & History.
7. Tắt và mở lại ứng dụng một lần.
8. Chuẩn bị bản dự phòng: ZIP project (không có `.venv`, không cần dataset), ảnh demo và hướng dẫn cài đặt.

## 10.4. Kịch bản demo 5–7 phút (không cần training)

**Phút đầu — mục tiêu:** “Ứng dụng phân loại ảnh táo/chuối/cam tươi hoặc hỏng bằng MobileNetV2; có baseline k-NN và SVM để so sánh”.

**Tiếp theo — Fruit Classification:** tải một ảnh chính, chọn MobileNetV2, bấm Run classification; trình bày verdict, phân bố lớp và ghi chú score chưa hiệu chuẩn.

**Model Comparison:** cùng ảnh đó, chạy cả ba model, đọc ba kết quả, latency đo thật và banner đồng thuận/khác biệt.

**Training Analytics:** mở gallery ảnh gốc 50 epochs (accuracy, loss, F1, confusion, runtime) và ảnh dự đoán; chỉ ra best checkpoint epoch 10 và nêu hạn chế dữ liệu test.

**Architecture & Methodology:** giải thích ONNX là file model, histogram dùng cho k-NN/SVM; chỉ ra `theme.py`/`ui.py` cho giao diện và `preprocess_mobilenet`/`rgb_histogram` cho pipeline.

**Testing & History:** thử một ảnh mới và nhãn tham chiếu, lưu CSV; demo search/filter và xóa có xác nhận.

## 10.5. Các câu nói cần chuẩn bị

- “Đây là **image classification**, không phát hiện nhiều quả cùng lúc.”
- “Code demo chỉ **suy luận** trên các model đã train, không training lại.”
- “ONNX là định dạng triển khai MobileNetV2; k-NN/SVM lưu dạng joblib.”
- “Điểm test hiện tại là 98,53% trên bộ test nhóm-nguồn tách rời, nhưng vẫn chưa phải kiểm chứng trên quả vật lý/ảnh thực địa độc lập.”

## 10.6. Xử lý sự cố nhanh

| Lỗi | Kiểm tra |
|---|---|
| `ModuleNotFoundError` | Đúng venv chưa? `pip install -r requirements.txt` chưa? |
| `No such file` | Vị trí `models/` và đường dẫn qua `Path(__file__)` |
| `joblib`/sklearn lỗi phiên bản | Thử scikit-learn 1.6.1 như lúc training |
| ONNX Runtime không chạy | Cài `onnxruntime` bản CPU và kiểm tra môi trường Python |
| Bảng kết quả trống | Đã chép CSV/JSON vào `results/reports/`? |
| Dự đoán nhãn sai bất thường | Kiểm tra preprocessing, thứ tự class, điều kiện ảnh mới |
