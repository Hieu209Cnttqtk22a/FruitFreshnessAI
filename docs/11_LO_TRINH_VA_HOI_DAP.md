# 11. Lộ trình triển khai và câu hỏi bảo vệ

## 11.1. Thứ tự làm việc phù hợp với code đơn giản

### Giai đoạn A — Lõi suy luận (bắt buộc đầu tiên)

- [ ] Tạo `config.py`, `features.py`, `predict.py`.
- [ ] Load được cả ONNX và hai joblib.
- [ ] Thử 3 model trên ảnh cố định, trả đúng format chung.
- [ ] Kiểm tra thứ tự class và shape input.

**Kết quả đầu ra:** chạy dự đoán bằng Python thuần (chưa cần UI).

### Giai đoạn B — Giao diện thực hiện chức năng

- [ ] Fruit Classification: Upload → chọn model → dự đoán.
- [ ] Model Comparison: Một ảnh → ba model → bảng.
- [ ] Xử lý ảnh lỗi, thiếu ảnh, model lỗi.

**Kết quả:** ứng dụng đã demo được bài toán chính.

### Giai đoạn C — Tài liệu kết quả

- [ ] Chép PNG/CSV/JSON vào `results/`.
- [ ] `reporting.py` đọc biểu đồ, chỉ số, bảng so sánh.
- [ ] Training Analytics và Architecture & Methodology hoạt động, ghi chú trung thực về nhóm nguồn và giới hạn dữ liệu.

**Kết quả:** minh họa được Chương 1–3 và quá trình training.

### Giai đoạn D — Kiểm thử và hoàn thiện

- [ ] Testing & History ghi history CSV có nhãn tham chiếu.
- [ ] `tests/test_smoke.py` chạy thành công.
- [ ] README có hướng dẫn cài/chạy thật, có kịch bản demo.
- [ ] Test lại sau khi tắt mở ứng dụng.

**Kết quả:** sản phẩm đầy đủ, dễ bảo vệ và dễ giao cho thành viên khác.

## 11.2. Ai cần hiểu phần code nào?

Đây là **gợi ý phân công** phù hợp với báo cáo, không phải quy định bắt buộc:

- **Người triển khai MobileNetV2:** ONNX Runtime, class map, normalization, inference.
- **Người triển khai baseline:** RGB Histogram, k-NN, Linear SVM, sự khác nhau giữa các score.
- **Người làm UI/đánh giá:** Gradio, đọc biểu đồ/CSV/JSON, xử lý lỗi, lịch sử kiểm thử.

Mọi thành viên đều nên hiểu sơ đồ chung và có thể giải thích tại sao một ảnh chỉ trả một nhãn.

## 11.3. Các câu hỏi giảng viên có thể hỏi

**Hỏi: Nhóm có bao nhiêu mô hình?**  
Đáp: 3 mô hình phân loại: MobileNetV2, k-NN và Linear SVM. ONNX không phải một mô hình thứ tư.

**Hỏi: Vì sao có Color Histogram?**  
Đáp: Đưa ảnh thành vector 96 giá trị phân bố màu, làm đầu vào cho k-NN và SVM; MobileNetV2 tự học đặc trưng hình ảnh.

**Hỏi: Model có được training lại khi bấm Predict?**  
Đáp: Không. Ứng dụng chỉ load `.onnx`/`.joblib` và chạy suy luận.

**Hỏi: Vì sao không vẽ bounding box?**  
Đáp: Đây là image classification cho một trái cây chính trong ảnh; detection nhiều quả là bài toán khác, cần detector và nhãn tọa độ.

**Hỏi: Tại sao MobileNetV2 không cần GPU lúc demo?**  
Đáp: ONNX Runtime có thể chạy suy luận bằng CPU với model nhỏ; GPU chủ yếu hữu ích khi training.

**Hỏi: Vì sao MobileNetV2 là mô hình chính?**  
Đáp: CNN khai thác đặc trưng không gian/texture bên cạnh màu, trong khi histogram toàn ảnh làm mất thông tin vị trí.

**Hỏi: Tại sao k-NN và SVM không training 50 epochs?**  
Đáp: Chúng là thuật toán ML truyền thống; notebook đã fit baseline và lưu pipeline `.joblib`, không tối ưu CNN qua epoch.

**Hỏi: Giá trị 98,53% có đáng tin hoàn toàn không?**  
Đáp: Đó là số liệu trên test hiện tại (đã khử trùng lặp nội dung và chia theo nhóm nguồn); vẫn chưa phải kiểm chứng trên quả vật lý/ảnh thực địa độc lập và baseline có quy mô train khác nhau, nên cần đánh giá bổ sung trên ảnh độc lập.

**Hỏi: Score của Linear SVM có phải confidence 98%?**  
Đáp: Không, đó là decision margin; chưa thể biến trực tiếp thành xác suất tin cậy.

**Hỏi: Nếu đưa ảnh nhiều loại quả vào thì sao?**  
Đáp: Model vẫn tạo một nhãn cho toàn ảnh, nên kết quả có thể không phù hợp; ứng dụng ghi rõ giới hạn này.

## 11.4. Ranh giới giữa “hoàn thành” và “mở rộng”

**Hoàn thành phiên bản đầu:** 3 model suy luận thật, 6 trang ổn định, kết quả training thật, test ảnh mới và code giải thích được.

**Mở rộng sau:** model 16 lớp đã huấn luyện thật, bộ dữ liệu kiểm thử độc lập đã rà soát, bộ ảnh mới phong phú hơn, khả năng inference batch hoặc webcam. Không đưa những mục chưa làm vào mô tả chức năng đang có.
