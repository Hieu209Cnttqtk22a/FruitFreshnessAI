# 01. Tổng quan, mục tiêu và phạm vi

## 1.1. Bài toán

**Tên:** Fruit Freshness Classification for Post-Harvest Quality Grading (đề tài số 19).

**Đầu vào:** một tệp ảnh có **một đối tượng trái cây chính** thuộc táo, chuối hoặc cam. Ảnh có thể chụp từ điện thoại hoặc lấy từ tập ảnh kiểm thử mới, nhưng cần nhìn rõ trái cây.

**Đầu ra:** một trong 6 nhãn cố định, thông tin loại quả và tình trạng (`Fresh` hoặc `Rotten`), kèm điểm dự đoán **khi phù hợp** và thời gian xử lý.

**Sáu nhãn:**

1. `fresh_apple`
2. `fresh_banana`
3. `fresh_orange`
4. `rotten_apple`
5. `rotten_banana`
6. `rotten_orange`

Thứ tự trên **phải lấy và xác nhận từ `models/model_config.json` lúc chạy**, không tạo một thứ tự khác trong giao diện.

## 1.2. Mục tiêu sản phẩm

- Chạy được với **ba mô hình thực**: MobileNetV2, k-NN, Linear SVM.
- So sánh ba mô hình trên **cùng một ảnh**, hiển thị sự khác biệt có thể giải thích được.
- Cho giảng viên xem kết quả training có nguồn gốc: đường cong Accuracy/Loss/F1, Confusion Matrix, bảng đánh giá.
- Trình bày pipeline: RGB → CNN hoặc Color Histogram → k-NN/SVM.
- Cung cấp giao diện dễ dùng và mã nguồn dễ đọc khi bảo vệ.
- Có chức năng kiểm thử và lịch sử đơn giản, lưu ra CSV trên **máy cục bộ**.

## 1.3. Phạm vi bắt buộc và ngoài phạm vi

| Có trong bản đầu | Không nằm trong bản đầu |
|---|---|
| Upload một ảnh, chọn một model | Bounding box và YOLO |
| So sánh 3 mô hình | Phát hiện nhiều quả trong cùng ảnh |
| Hiển thị bằng chứng 50 epochs | Phân đoạn chính xác vết hỏng |
| Giải thích kiến trúc và code | Huấn luyện lại MobileNetV2 |
| Ghi lịch sử kiểm thử có nhãn tham chiếu | Chuyển thành app điện thoại native |
| Chạy offline sau khi cài thư viện | CSDL, tài khoản người dùng, API cloud |
| 6 nhãn thật | Tuyên bố đã có model 16 lớp |

**Lưu ý thực tế:** Mô hình không thể xác nhận an toàn thực phẩm hoặc hư hỏng bên trong chỉ bằng ảnh chụp. Đầu ra là nhãn theo dấu hiệu bề mặt trong dữ liệu huấn luyện.

## 1.4. Vai trò ba mô hình

| Mô hình | Loại | Vai trò |
|---|---|---|
| MobileNetV2 | CNN / Deep Learning | Mô hình chính, xuất ONNX để chạy ứng dụng |
| k-NN | Machine Learning truyền thống | Baseline 1, dùng histogram màu RGB |
| Linear SVM | Machine Learning truyền thống | Baseline 2, dùng cùng histogram màu RGB |

Color Histogram là **đặc trưng**, Transfer Learning là **cách huấn luyện**, ONNX là **định dạng model** và Gradio là **công cụ giao diện**.

## 1.5. Người dùng và luồng sử dụng

- **Sinh viên thuyết trình:** tải ảnh mới lên, chọn model, kiểm tra và giải thích.
- **Giảng viên:** yêu cầu thay ảnh/model, xem biểu đồ, mở mã nguồn, đối chiếu số liệu.
- **Người thử nghiệm:** nhập nhãn tham chiếu của ảnh để kiểm tra trường hợp đúng/sai, lưu CSV.

## 1.6. Điều kiện thành công

Sản phẩm được xem là đạt khi: mở được từ thư mục project trên laptop; nạp đủ ba model; cùng ảnh có thể cho kết quả thực tế từ từng model; kết quả đúng thứ tự nhãn; không training; biểu đồ là file thật; ảnh lỗi không làm crash; có tài liệu và kịch bản demo.
