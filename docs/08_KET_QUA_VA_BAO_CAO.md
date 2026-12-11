# 08. Kết quả training, file bằng chứng và cách trình bày trung thực

## 8.1. Nguồn dữ liệu

Các số liệu dưới đây được đối chiếu với ZIP kết quả 50 epochs đã cung cấp, đặc biệt là:

- `reports/training_summary.json`
- `reports/test_metrics.json`
- `reports/model_comparison.csv`
- `reports/training_history.csv`
- `reports/dataset_summary.json`

Chúng là **số liệu ghi nhận ở lần thí nghiệm hiện tại**, không phải cam kết hiệu năng trong môi trường thực tế.

Training Analytics của ứng dụng đọc ba file JSON trên **theo từng trường** qua `reporting.get_summary()`: `training_summary.json` (epochs, best epoch, số ảnh train/validation/test), `test_metrics.json` (accuracy, Macro F1) và `dataset_summary.json` (phân bố lớp). Nút **Làm mới dữ liệu bằng chứng** chỉ đọc lại file và cập nhật thẻ/bảng/biểu đồ, **không huấn luyện lại**.

## 8.2. Những con số đã ghi nhận

| Hạng mục | Giá trị |
|---|---:|
| Số ảnh được ghi trong manifest | 13.599 |
| Train | 9.513 |
| Validation | 2.043 |
| Test | 2.043 |
| Tổng epoch MobileNetV2 | 50 |
| Train head | 10 |
| Fine-tuning | 40 |
| Best epoch | 10 |
| MobileNetV2 test accuracy | 98,5316% |
| MobileNetV2 test Macro F1 | 98,4764% |
| k-NN test accuracy | 78,6588% |
| Linear SVM test accuracy | 73,7641% |

**Khi đưa lên UI:** có thể làm tròn hai chữ số thập phân nhưng nên ghi “theo bộ test hiện tại”, không ghi “độ chính xác ngoài thực tế 98,53%”.

## 8.3. Hai lưu ý nghiên cứu bắt buộc hiển thị

### Trùng lặp nội dung và nhóm nguồn

Lần chạy hiện tại áp dụng chính sách **one-canonical-tree + khử trùng lặp SHA256 nội dung + chia 70/15/15 theo nhóm nguồn suy luận từ tên ảnh** (`data_policy` trong `training_summary.json`). Audit `group_split_audit.json` ghi nhận validation và test **tách nhóm nguồn** (`group_disjoint_validation_and_test = true`), nên giảm hẳn nguy cơ trùng ảnh giữa các tập so với bộ số cũ. Tuy vậy đây vẫn **chưa phải** kiểm chứng trên quả vật lý độc lập hoặc ảnh chụp thực địa mới.

**Vì vậy:** trang Training Analytics vẫn có cảnh báo ngắn, nêu giới hạn; ảnh thử chụp mới ở Testing & History nên được phân tích riêng, không gộp vào điểm test cũ.

### Điều kiện so sánh chưa hoàn toàn giống nhau

Hai baseline k-NN/SVM được fit trên 8.000 ảnh train, còn MobileNetV2 fit trên 9.513 ảnh. Cả ba có `n_test_used=2043` theo bảng đã xuất, nhưng số ảnh train khác nhau. Khi giải thích “mô hình nào tốt hơn” cần nói rõ sự khác biệt này. Baseline cũng chọn siêu tham số mới trên bộ dữ liệu dedup: k-NN **k=7, weights=distance**; Linear SVM **C=1, class_weight='balanced'**.

## 8.4. Chép file từ ZIP training sang project

| File nguồn (trong thư mục Drive) | Đích trong project | Dùng cho |
|---|---|---|
| `charts/accuracy_curve.png` | `results/charts/accuracy_curve.png` | Training Analytics |
| `charts/loss_curve.png` | `results/charts/loss_curve.png` | Training Analytics |
| `charts/f1_curve.png` | `results/charts/f1_curve.png` | Training Analytics |
| `charts/confusion_matrix.png` | `results/charts/confusion_matrix.png` | Training Analytics |
| `charts/class_distribution.png` | `results/charts/class_distribution.png` | Training Analytics |
| `reports/training_history.csv` | `results/reports/training_history.csv` | Lịch sử 50 epoch |
| `reports/model_comparison.csv` | `results/reports/model_comparison.csv` | Bảng so sánh |
| `reports/test_metrics.json` | `results/reports/test_metrics.json` | Test của MobileNetV2 |
| `reports/training_summary.json` | `results/reports/training_summary.json` | Best epoch, số epoch |
| `reports/classification_report.csv` | `results/reports/classification_report.csv` | Precision/Recall/F1 từng lớp (nguồn số liệu) |
| `reports/dataset_summary.json` | `results/reports/dataset_summary.json` | Phân bố lớp |
| `reports/training_config.json` | `results/reports/training_config.json` | Thông số train |
| `chapter3_figures/Figure_3_6__three_model_comparison.png` | `results/charts/model_comparison.png` | Training Analytics: hình so sánh 3 mô hình |
| `chapter3_extra_figures/Extra_3_3_4__per_class_precision_recall_f1.png` | `results/charts/per_class_metrics.png` | Training Analytics + Model Comparison: hình precision/recall/F1 từng lớp |
| `chapter3_extra_figures/Extra_3_5_4__serialized_model_sizes.png` | `results/charts/model_sizes.png` | Model Comparison: hình dung lượng artifact thật |
| `chapter3_extra_figures/Extra_3_6_4__full_original_augmented_comparison.png` | `results/charts/original_vs_augmented.png` | Model Comparison: so sánh full test / original-only / augmented |
| `chapter3_figures/Figure_3_10__confidence_distribution.png` | `results/charts/confidence_distribution.png` | Model Comparison: phân bố confidence đúng/sai |
| `chapter3_figures/Figure_3_7__epoch_runtime.png` | `results/charts/epoch_runtime.png` | Training Analytics: thời gian mỗi epoch (ảnh gốc) |
| `predictions/correct_predictions.png` | `results/predictions/correct_predictions.png` | Ví dụ dự đoán đúng |
| `predictions/incorrect_predictions.png` | `results/predictions/incorrect_predictions.png` | Ví dụ dự đoán sai |

Có thể chép thêm `reports/environment.json`, `reports/test_predictions.csv`, `reports/group_split_audit.json` để kiểm tra nguồn, thiết bị và audit nhóm. **Không cần** đưa dataset vào app; `best_model.pth`/`last_checkpoint.pth` chỉ lưu trong `models/` làm artifact — app chỉ dùng `mobilenetv2.onnx`, 2 pipeline `.joblib` và `models/model_config.json`.

Trên UI, các giá trị hiện tại hiển thị theo định dạng Việt Nam: **50 epochs = 10 head + 40 fine-tune**, **Best epoch 10**, **9.513 Train · 2.043 Validation · 2.043 Test**, **Test Accuracy 98,53% / Macro F1 98,48%** (làm tròn từ 0,985315…/0,984764… trên tập test hiện tại). File thiếu, file JSON lỗi/không phải JSON object, trường thiếu hoặc dữ liệu mâu thuẫn được nêu đúng tên trên UI (kèm cảnh báo **Không nhất quán dữ liệu**); chỉ chỉ số không đọc được mới ghi **Chưa có** — app không suy diễn hay điền số thay thế.

## 8.5. Liên hệ với báo cáo môn học

| Phần báo cáo | Tài liệu ứng dụng tương ứng |
|---|---|
| Chương 1 — ML/DL lý thuyết | Architecture & Methodology: kiến trúc, Color Histogram, MobileNetV2 |
| 2.4 — k-NN/SVM | `features.py`, `predict.py` (baseline joblib) |
| 2.5 — Training/Fine-tuning | Training Analytics: lịch sử 50 epochs |
| 2.6 — Evaluation | Training Analytics: chỉ số, confusion matrix |
| 2.7 — ONNX/Gradio | `predict.py` và `app.py` |
| 3.2/3.3/3.5 | Training Analytics: kết quả 3 mô hình, hội tụ và so sánh |
| 3.6 — External testing | Testing & History: ảnh ngoài dataset + nhãn tham chiếu |
| 3.7 — Demo & verification | Fruit Classification, Model Comparison và kiểm thử mở app |

## 8.6. Phạm vi 16 lớp

Trong **mục lục báo cáo mới nhất** có phần mở rộng 16 lớp ở mục 3.4. Nhưng bộ model được cung cấp hiện có **6 đầu ra**, không phải 16. Không để ứng dụng ghi rằng đã huấn luyện thành công 16 lớp. Nếu nhóm không thực hiện mở rộng thì cần sửa Chương 3.4 thành giới hạn/hướng phát triển hoặc ghi rõ chưa có thí nghiệm.

## 8.7. Những nội dung còn sai trong bản báo cáo cũ

`Conclusion` và `References` của bản DOCX mới nhất còn dấu vết đề tài **Orange Data Mining / ung thư phổi** từ mẫu cũ. Những đoạn đó phải được viết lại trước khi nộp; không đưa chúng vào UI của dự án trái cây.
