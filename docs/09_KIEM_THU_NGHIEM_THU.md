# 09. Kiểm thử sản phẩm và tiêu chí nghiệm thu

## 9.1. Kiểm thử ở mức hàm

| Test ID | Đầu vào | Kết quả mong đợi |
|---|---|---|
| UT-01 | `load_model_config()` | Có đúng 6 nhãn, đúng thứ tự, `output=logits` |
| UT-02 | Ảnh PIL RGB hợp lệ | `preprocess_mobilenet` trả `(1,3,224,224)` float32 |
| UT-03 | Ảnh PIL RGB hợp lệ | `rgb_histogram` trả `(96,)` float32, tổng mỗi nhóm 32 bins ≈ 1 |
| UT-04 | Ảnh táo/chuối/cam | Mỗi model trả label thuộc 6 nhãn + `class_scores` thật (softmax/vote/margin) |
| UT-05 | Cùng ảnh, cùng model, hai lần | Nhãn giống nhau, không phụ thuộc random augmentation |
| UT-06 | SVM | Ghi `margin`, không hiển thị phần trăm từ margin |
| UT-07 | Thiếu `model_config.json` | `ConfigError` với thông báo tiếng Anh nêu rõ file |
| UT-08 | ONNX output sai số lớp | `ValueError` nêu cần 6 giá trị, không index nhãn sai |

## 9.2. Kiểm thử giao diện

| Test ID | Hành động | Kết quả mong đợi |
|---|---|---|
| UI-01 | Mở app | Dashboard mới với 6 trang, sidebar + System Status, không lỗi tải module |
| UI-02 | Upload ảnh hợp lệ trong Fruit Classification | Preview + metadata file; nút Run classification hoạt động |
| UI-03 | Đổi model giữa 3 lựa chọn | Kết quả cũ bị xóa; lần chạy mới dùng đúng model |
| UI-04 | Model Comparison | 3 model cards + charts từ CSV; chạy 3 model trên cùng ảnh |
| UI-05 | Đổi ảnh sau một dự đoán | Xóa kết quả cũ ở Classification/Comparison/Testing |
| UI-06 | File ảnh hỏng | Giao diện hiện lỗi rõ ràng, không crash |
| UI-07 | Training Analytics khi thiếu PNG/CSV | Hiện thông báo đúng file thiếu, không giả dữ liệu |
| UI-08 | Testing & History không có nhãn thật | Ghi Unlabeled, không tính labeled accuracy |
| UI-09 | Testing & History có nhãn thật | Tính Correct/Incorrect và thêm dòng vào CSV |
| UI-10 | Dark/Light toggle | Theme đổi tức thì, ghi nhớ lựa chọn |
| UI-10b | Sidebar hamburger/pin | Mặc định ẩn; ghim giữ sidebar cố định khi cuộn; bỏ ghim ẩn lại |
| UI-10c | Model Comparison | 6 hình PNG thật hiển thị; không có label đè lên hình |
| UI-11 | History search/filter/row select | Lọc đúng, xem chi tiết bản ghi |
| UI-12 | Clear history | Yêu cầu tick xác nhận; chỉ xóa dòng CSV, giữ header |
| UI-13 | Refresh evidence | Đọc lại results/, không train lại |
| UI-14 | Tắt app rồi khởi động lại | Load lại model, lịch sử CSV vẫn còn |

## 9.3. Kiểm thử suy luận với ảnh ngoài dataset

Cần tự chuẩn bị ảnh chụp mới của **táo, chuối, cam** ở cả hai tình trạng, ưu tiên nhiều nền/ánh sáng khác nhau. Ghi nhãn thật trước khi xem AI dự đoán để tránh thiên lệch đánh giá. Nếu ảnh có tình trạng khó phân biệt, đánh dấu “nhãn chưa chắc” và không dùng làm mẫu đánh giá dứt khoát.

**Biểu mẫu lưu kiểm thử:** `sample_id,filename,ground_truth,model,predicted_label,correct,latency_ms,notes`.

- Không sử dụng lại ảnh có biến thể trong train làm minh chứng cho dữ liệu độc lập.
- Không chỉ chọn ảnh dễ/mô hình đoán đúng để báo cáo.
- Với ảnh có nhiều quả, ghi “ngoài phạm vi” thay vì chấm nhãn từng quả.

## 9.4. Kiểm tra hiệu năng

- Đo thời gian tải model lúc khởi động **riêng** với thời gian mỗi lần suy luận.
- Chạy một số lượt để làm ấm model trước khi so sánh latency.
- Dùng cùng ảnh và cùng cách đo khi so sánh model.
- Ghi rõ thiết bị (ví dụ CPU laptop) và phiên bản môi trường.

## 9.5. Điều kiện chấp nhận trước ngày bảo vệ

- [ ] Bốn file trong `models/` nạp được.
- [ ] Chạy được một ảnh hợp lệ qua MobileNetV2.
- [ ] k-NN và SVM chạy được với vector 96 chiều.
- [ ] Model Comparison hiển thị 3 kết quả model thật cho cùng một ảnh.
- [ ] Không nhầm class index 0–5.
- [ ] Training Analytics hiển thị đúng ảnh PNG gốc (kể cả epoch runtime); không vẽ lại chart.
- [ ] Ảnh hỏng, thiếu file và model unavailable được xử lý rõ ràng.
- [ ] Testing & History lưu được kiểm thử có/không nhãn và xuất CSV; xóa lịch sử có xác nhận.
- [ ] Sidebar điều hướng đúng 6 trang; Dark/Light và responsive hoạt động.
- [ ] `pytest tests -q` pass toàn bộ.
- [ ] Lệnh chạy và thư viện trong README chính xác với laptop thực tế.
- [ ] Có ảnh mới để trình diễn và biết giới hạn dữ liệu test cũ.
