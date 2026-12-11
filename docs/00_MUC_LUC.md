# 00. Mục lục tài liệu dự án

## Cách sử dụng

Tài liệu này là *spec* để xây dựng sản phẩm, không phải mô tả một ứng dụng đã chạy xong. Người lập trình có thể triển khai từng giai đoạn, đánh dấu các bước kiểm thử và đối chiếu trực tiếp với báo cáo môn học.

| Mã | File | Nội dung chính |
|---|---|---|
| 01 | `01_TONG_QUAN_PHAM_VI.md` | Bài toán, người dùng, ranh giới đề tài |
| 02 | `02_YEU_CAU_CHUC_NANG.md` | Chức năng, phi chức năng, điều kiện chấp nhận |
| 03 | `03_KIEN_TRUC_HE_THONG.md` | Các thành phần và luồng dữ liệu |
| 04 | `04_MODEL_VA_TIEN_XU_LY.md` | File `.onnx`/`.joblib`, preprocessing chính xác |
| 05 | `05_GIAO_DIEN_5_TAB.md` | Từng tab, nút và kết quả giao diện |
| 06 | `06_CAU_TRUC_CODE.md` | Cây thư mục và các hàm Python dự kiến |
| 07 | `07_HUONG_DAN_LAP_TRINH.md` | Triển khai theo thứ tự, ví dụ code ngắn |
| 08 | `08_KET_QUA_VA_BAO_CAO.md` | Chỉ số 50 epochs, biểu đồ, hạn chế nghiên cứu |
| 09 | `09_KIEM_THU_NGHIEM_THU.md` | Test case, kiểm tra demo, tiêu chí xong |
| 10 | `10_CAI_DAT_VA_DEMO.md` | Setup và kịch bản trình diễn |
| 11 | `11_LO_TRINH_VA_HOI_DAP.md` | Kế hoạch làm việc, câu hỏi giảng viên |

## Các thuật ngữ

- **Classification:** một ảnh đầu vào → một nhãn phân loại.
- **Inference:** chạy model đã học để đưa ra dự đoán; **không training**.
- **Preprocessing:** xử lý đầu vào trước khi đưa vào model.
- **Baseline:** mô hình đối chứng dùng để so sánh với mô hình chính.
- **ONNX:** định dạng chứa mô hình MobileNetV2 đã huấn luyện, không phải thuật toán AI thứ tư.
- **Gradio:** framework hiển thị giao diện demo, không phải mô hình AI.
- **Confidence:** điểm số của model; cần phân biệt xác suất softmax với khoảng cách và decision margin.
