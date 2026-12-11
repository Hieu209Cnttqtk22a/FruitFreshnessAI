# 02. Yêu cầu chức năng và phi chức năng

## 2.1. Danh sách chức năng (ưu tiên từ cao xuống thấp)

| ID | Mức | Yêu cầu | Tiêu chí đạt |
|---|---|---|---|
| FR-01 | Bắt buộc | Nạp model từ `models/` | Kiểm tra đủ 4 file khi mở ứng dụng; lỗi thiếu file rõ ràng |
| FR-02 | Bắt buộc | Upload ảnh JPG/PNG/WebP | Hiển thị preview; file hỏng được từ chối |
| FR-03 | Bắt buộc | Chọn model bất kỳ | Có MobileNetV2 / k-NN / Linear SVM; chạy đúng model đã chọn |
| FR-04 | Bắt buộc | Dự đoán một ảnh | Hiển thị fruit, Fresh/Rotten, tên nhãn gốc |
| FR-05 | Bắt buộc | So sánh ba model | Dùng một ảnh, trả ba nhãn thật, latency riêng từng model |
| FR-06 | Bắt buộc | Xem kết quả thực nghiệm | Đọc file có sẵn trong `results/`, không tự sinh số giả |
| FR-07 | Bắt buộc | Xem thông tin phương pháp | Mô tả 3 model, 2 pipeline preprocessing, thông số 6 lớp |
| FR-08 | Nên có | Kiểm thử có nhãn thật | Nhập nhãn do người kiểm thử cung cấp, tính đúng/sai |
| FR-09 | Nên có | Lưu lịch sử | Lưu CSV gồm ngày giờ, model, nhãn dự đoán, nhãn thật (nếu có) |
| FR-10 | Nên có | Xuất lịch sử | Nút tải file CSV về máy |
| FR-11 | Bắt buộc | Thông báo giới hạn | Nêu rõ: một trái cây chính / ảnh; không phát hiện nhiều quả |
| FR-12 | Bắt buộc | Không chạy training | Code ứng dụng không chứa `fit`, `backward` hoặc vòng epoch |

## 2.2. Quy tắc nhập và xuất

**Đầu vào hợp lệ:** ảnh đọc được bằng Pillow, chuyển được về RGB, chứa một trái cây chính. Người dùng có thể đưa ảnh khác vào nhưng phải cảnh báo model **chỉ được huấn luyện với sáu nhãn**.

**Đầu ra chuẩn (một lần inference):**

```python
{
    "model": "MobileNetV2",              # hoặc "k-NN", "Linear SVM"
    "label": "fresh_apple",              # luôn là 1/6 nhãn thật
    "fruit": "Apple",                    # tách từ nhãn
    "freshness": "Fresh",                # tách từ nhãn
    "score": 0.94,                       # có thể None nếu không phù hợp
    "score_type": "softmax",            # "vote_fraction" / "margin" / None
    "latency_ms": 12.3                   # đo thực tế, không số mẫu
}
```

`score` không bắt buộc. Nếu model không cung cấp xác suất đã hiệu chuẩn, giao diện không được tự gắn chữ **99% tin cậy** cho mọi chỉ số. Kết quả ví dụ ở trên chỉ minh họa cấu trúc, không phải dự đoán thật.

## 2.3. Phi chức năng

- **Dễ đọc:** tối đa khoảng 6 file Python nghiệp vụ; các hàm ngắn, đặt tên rõ.
- **Khởi động ổn định:** đọc model một lần, dùng lại cho các lần predict.
- **Offline:** sau khi cài thư viện và chép model, không cần Drive, Colab, internet hay GPU.
- **Trung thực:** không sinh confidence giả; không tuyên bố test dataset hiện tại độc lập tuyệt đối.
- **Có thể kiểm tra lại:** lưu cấu hình phiên bản và nguồn số liệu trong docs và trang Training Analytics.
- **Xử lý lỗi:** lỗi mở ảnh, file thiếu, class map không khớp, thiếu dependencies phải có thông báo.
- **Tối giản dữ liệu cá nhân:** chỉ lưu thông tin kiểm thử cần thiết; không lưu ảnh gốc mặc định.

## 2.4. Hành vi khi lỗi

| Tình huống | Hành vi mong muốn |
|---|---|
| Chưa upload ảnh | Yêu cầu chọn ảnh; không dự đoán |
| File không đọc được | Hiển thị thông báo, xóa kết quả cũ |
| File ONNX thiếu | Cảnh báo đường dẫn, không tự tải một model khác |
| File joblib thiếu / lỗi load | Cảnh báo, không hiển thị kết quả giả |
| Output model không phải 6 phần tử | Dừng suy luận và báo lỗi cấu hình |
| Thư mục `results/` chưa có dữ liệu | Training Analytics hiện “chưa chép file”, app vẫn chạy được |
| Ảnh có nhiều quả | Hiển thị nhắc nhở về giới hạn; không gọi đó là detection |

## 2.5. Tiêu chí nghiệm thu tóm tắt

Đủ ba model, đúng preprocessing, 6 trang, xử lý ảnh lỗi, xem được biểu đồ gốc, không train, chạy lại được sau khi tắt app. Chi tiết test ở [09](09_KIEM_THU_NGHIEM_THU.md).
