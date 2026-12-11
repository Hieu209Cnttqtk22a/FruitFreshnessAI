# FruitFreshnessAI — AI-Powered Fruit Quality Intelligence

> **Đề tài 19:** Fruit Freshness Classification for Post-Harvest Quality Grading
> **Ứng dụng:** Python + Gradio, chạy local trên laptop. Dùng **ba mô hình đã huấn luyện** (MobileNetV2, k-NN, Linear SVM) để phân loại **một trái cây chính trong một ảnh** thành một trong 6 nhãn: `fresh_apple`, `fresh_banana`, `fresh_orange`, `rotten_apple`, `rotten_banana`, `rotten_orange`.
>
> Giao diện người dùng được thiết kế lại theo hướng **AI Research Console** và hiển thị **tiếng Anh** theo yêu cầu thiết kế; tài liệu và README vẫn bằng tiếng Việt phục vụ báo cáo.

## Trạng thái project

- Giao diện mới gồm **6 trang** trong một research console: Dashboard, Fruit Classification, Model Comparison, Training Analytics, Architecture & Methodology, Testing & History.
- Bốn file model trong `models/` đã có sẵn và **không được huấn luyện lại** trong lúc chạy.
- Ứng dụng chỉ **suy luận** trên model đã học: không `fit()`, không vòng epoch, không cần dataset ZIP.
- `results/` chỉ chứa **bằng chứng training**; app không sinh số liệu/biểu đồ giả. Training Analytics hiển thị **ảnh PNG gốc** của lần chạy; không vẽ lại chart từ CSV.
- Giao diện có **Dark/Light Mode**, sidebar ẩn mặc định + nút ghim, sơ đồ pipeline SVG, trạng thái scanning khi suy luận và bố cục responsive.
- Ảnh dùng chung nằm trong **Fruit Classification → Image workspace**; Model Comparison và Testing & History dùng lại chính ảnh đó. App **không tự chạy model** khi đổi ảnh.

## Chạy ứng dụng (Windows)

```powershell
cd FruitFreshnessAI
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Hoặc nhấp đôi `run_app.bat` (dùng `.venv` nếu có, tự mở trình duyệt). Địa chỉ mặc định thường là `http://127.0.0.1:7860`; đọc địa chỉ chính xác trên terminal. Dừng ứng dụng bằng `Ctrl+C`.

**Môi trường đã cài đặt thử:** Python 3.14 trên Windows với các phiên bản trong `requirements.txt`. Lần training dùng scikit-learn 1.6.1; môi trường chạy hiện tại pin scikit-learn 1.7.2 vì Python 3.14 chưa có wheel cho 1.6.1. Khi load joblib có thể xuất hiện `InconsistentVersionWarning` — đây là cảnh báo phiên bản, app vẫn chạy suy luận bình thường.

## Sáu trang của research console

| Trang | Chức năng |
|---|---|
| **Dashboard** | Hero giới thiệu, KPI thật (test accuracy, macro F1/precision/recall, weighted F1, best epoch, dataset, model size, inference), model health lấy từ artifact thật, research notes và trạng thái evidence |
| **Fruit Classification** | Image workspace dùng chung (drag & drop, metadata, xóa ảnh), model selector, hiệu ứng scanning khi chạy, Analysis Panel với verdict Fresh/Rotten, phân bố 6 lớp và technical details |
| **Model Comparison** | Thư viện **6 hình PNG thật** xuất từ training (so sánh 3 model, per-class, confusion matrix, model sizes, original-vs-augmented, confidence distribution) — nguồn benchmark duy nhất, không vẽ lại; model cards tóm tắt; chạy 3 model trên **cùng ảnh** với banner đồng thuận/khác biệt |
| **Training Analytics** | KPI huấn luyện, gallery **ảnh PNG gốc** (accuracy, loss, F1, confusion matrix, class distribution, per-class, model comparison, epoch runtime, ví dụ dự đoán), research findings, bảng số dataset, evidence status và nút **Refresh evidence**. Không vẽ lại chart trùng ảnh gốc |
| **Architecture & Methodology** | Sơ đồ pipeline hai nhánh đúng theo code, mô tả 3 model, class map, preprocessing, dataset/split audit, training config, export ONNX, giới hạn và disclaimer |
| **Testing & History** | Test ảnh dùng chung với nhãn thật tùy chọn, lưu lịch sử CSV, tìm kiếm/lọc, xem chi tiết bản ghi, xóa lịch sử có xác nhận, tải CSV |

Ảnh chụp giao diện thật ở 1366px (dark + light) nằm trong [docs/screenshots](docs/screenshots/).

### Sidebar, Dark/Light Mode và điều hướng

- Sidebar **mặc định ẩn** trên desktop để ưu tiên nội dung; nút hamburger mở nhanh dạng drawer.
- Nút **ghim (pin)** trong sidebar giữ sidebar cố định, luôn theo khi cuộn trang; trạng thái ghim được ghi nhớ. Bỏ ghim để quay lại chế độ ẩn.
- **Topbar luôn cố định** trên đầu trang, nên dù đã cuộn xuống vẫn mở được sidebar bằng nút hamburger.
- Trên tablet/mobile sidebar luôn là drawer với hamburger; nút ghim ẩn để tránh xung đột.
- Theme mặc định là Dark; nút theme ở sidebar và top bar chuyển Light/Dark và ghi nhớ lựa chọn trong `localStorage`.
- Toàn bộ hiệu ứng tôn trọng `prefers-reduced-motion`; không dùng polling, không animation nặng.

## Cách đọc kết quả trung thực

- **Test metrics (Accuracy 98.53% / Macro F1 98.48%)** là kết quả trên **tập test 2.043 ảnh** của lần training 50 epoch, không phải điểm của ảnh đang tải.
- **Softmax (MobileNetV2)** là model score chưa hiệu chuẩn; không phải xác suất đúng hay độ chính xác.
- **vote_fraction (k-NN)** là tỷ lệ phiếu có trọng số của 7 láng giềng; không phải xác suất đã hiệu chuẩn.
- **margin (Linear SVM)** là khoảng cách có dấu tới siêu phẳng quyết định; **không phải phần trăm** và không được nhân 100 thành confidence.
- Ba thang điểm không so sánh/xếp hạng trực tiếp. Đồng thuận 3/3 giữa các model **không phải** độ chính xác.
- **Visual freshness classification ≠ food safety certification.** Kết quả chỉ phản ánh bề mặt trong ảnh, không xác nhận an toàn thực phẩm hay chất lượng bên trong.

## Bằng chứng training và nút Refresh

Các trang Dashboard/Comparison/Training đọc trực tiếp từ `results/`:

```text
results/
├── charts/        accuracy_curve.png, loss_curve.png, f1_curve.png,
│                  confusion_matrix.png, class_distribution.png,
│                  per_class_metrics.png, model_comparison.png
├── reports/       training_summary.json, dataset_summary.json, test_metrics.json,
│                  model_comparison.csv, classification_report.csv,
│                  training_history.csv, training_config.json,
│                  group_split_audit.json, original_only_test_metrics.json,
│                  test_predictions.csv, environment.json
└── predictions/   correct_predictions.png, incorrect_predictions.png
```

- **Refresh evidence from disk** đọc lại toàn bộ file và cập nhật KPI, biểu đồ, evidence status; **không huấn luyện lại**.
- File thiếu/JSON hỏng/trường thiếu/mâu thuẫn được báo đúng đường dẫn và tên trường; app không điền số thay thế.
- Biểu đồ PNG gốc được hiển thị trong gallery và là nguồn duy nhất; app không vẽ lại biểu đồ từ CSV.

### Số liệu hiện tại (lần chạy 2026-12-03)

- 50 epochs = 10 head + 40 fine-tune; **best checkpoint ở epoch 10** theo validation macro F1 98.39%. Fine-tuning stage 2 **không vượt** checkpoint này (best stage 2: 98.31% ở epoch 44; epoch 50: 98.21%).
- Dataset sau khử trùng lặp SHA-256: **13.599 ảnh** = 9.513 train / 2.043 validation / 2.043 test, chia theo **1.511 nhóm nguồn** (group-disjoint).
- Test: **Accuracy 98.53%**, **Macro F1 98.48%**, macro precision 98.48%, macro recall 98.50%, weighted F1 98.54%.
- Sanity check original-only: 99.12% accuracy trên 227 ảnh gốc (một ảnh/nhóm, không phải ảnh thực địa mới).
- Baseline: k-NN `k=7, weights=distance` và Linear SVM `C=1, class_weight='balanced'`, fit trên 8.000 ảnh train; MobileNetV2 dùng 9.513 ảnh → so sánh minh bạch nhưng chưa cân bằng ngân sách huấn luyện.

## Kiểm thử và lịch sử

- Lịch sử lưu tại `data/prediction_history.csv` với 7 cột: `timestamp, filename, model, predicted, ground_truth, correct, latency_ms`. **Không lưu ảnh gốc**, chỉ lưu tên file và thông tin dự đoán.
- Nhãn thật là tùy chọn: chọn **Unknown** thì bản ghi vẫn được lưu nhưng cột Outcome ghi **Unlabeled**, không cộng vào labeled accuracy.
- Có thể tìm kiếm theo tên file/model/nhãn, lọc theo model và outcome, chọn một dòng để xem chi tiết, tải CSV và xóa lịch sử **có bước xác nhận** (chỉ xóa các dòng, giữ header).
- Lịch sử là file local, phạm vi một người dùng trên máy; không có cơ chế tài khoản đa người dùng.

## Kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Bộ test hiện tại gồm **98 test** trong 3 file (`tests/test_smoke.py`, `tests/test_ui.py`, `tests/test_reporting.py`), kiểm tra:

- Cấu hình 6 nhãn, preprocessing MobileNetV2, histogram 96 chiều, contract dự đoán của 3 model (kèm `class_scores` thật), tính lặp lại và cách hiển thị margin không thành phần trăm.
- Đọc bằng chứng: JSON/CSV thật, các dạng `dataset_summary.json`, extended metrics, confusion matrix từ `test_predictions.csv`, artifact sizes, training history/config, cảnh báo mất nhất quán.
- Lịch sử: ghi/đọc/xuất CSV, tìm kiếm, lọc, thống kê labeled, xóa có/không xác nhận, không ghi vào `data/` thật.
- Giao diện: build đủ 6 trang, đúng một uploader dùng chung nằm trong trang Classification, dashboard dùng số liệu thật (98.53% / 13.599 / epoch 10), không còn số liệu cũ, các callback inference/comparison/testing/refresh chạy thật với ảnh tổng hợp.
- Static guard: không có `fit()`/vòng epoch/optimizer/import torch-tensorflow-keras trong module ứng dụng; pin `requirements.txt` khớp môi trường.

Toàn bộ test dùng ảnh tổng hợp, thư mục tạm và không gọi `launch()`.

## Cấu trúc project

```text
FruitFreshnessAI/
├── app.py                     # Build 6-page Gradio console + callbacks
├── theme.py                   # Design tokens, CSS palette, head JS (theme/nav/count-up)
├── ui.py                      # HTML/SVG renderers, formatting, tables, charts
├── config.py                  # Đường dẫn, đọc model_config.json
├── features.py                # Preprocessing MobileNetV2 và histogram RGB
├── predict.py                 # Nạp model một lần, suy luận, class scores
├── reporting.py               # Đọc bằng chứng training trong results/
├── history.py                 # Ghi/đọc/tìm/lọc/xóa lịch sử CSV
├── models/                    # mobilenetv2.onnx, 2 file joblib, model_config.json
├── results/                   # charts/, reports/, predictions/
├── data/                      # Tự tạo prediction_history.csv khi lưu kiểm thử
├── tests/                     # test_smoke.py, test_ui.py, test_reporting.py
├── requirements.txt
├── run_app.bat
├── README.md
└── docs/                      # Bộ tài liệu đặc tả và hướng dẫn
```

## Phạm vi và giới hạn

- Bài toán là **image classification cho một trái cây chính**: không phát hiện nhiều quả, không bounding box, không webcam real-time.
- Model chỉ biết 6 nhãn của táo/chuối/cam. Ảnh loại quả khác hoặc nhiều quả có thể cho kết quả không phù hợp.
- Không tuyên bố an toàn thực phẩm hoặc hư hỏng bên trong chỉ từ ảnh bề mặt.
- Dataset chia theo nhóm nguồn suy ra từ tên file, chưa phải kiểm chứng trên quả vật lý độc lập; tập test có chứa biến thể offline-augmented.
- Không có Grad-CAM/feature attribution trong bản này; app không mô phỏng heatmap.
- Không đổi thứ tự nhãn trong `models/model_config.json`, không sửa preprocessing hay checkpoint.

## Tài liệu

| Tài liệu | Dùng khi nào? |
|---|---|
| [00 — Mục lục](docs/00_MUC_LUC.md) | Tra cứu toàn bộ bộ tài liệu |
| [01 — Tổng quan và phạm vi](docs/01_TONG_QUAN_PHAM_VI.md) | Chốt bài toán, tránh mở rộng sai |
| [02 — Yêu cầu chức năng](docs/02_YEU_CAU_CHUC_NANG.md) | Xác định hệ thống phải làm được gì |
| [03 — Kiến trúc hệ thống](docs/03_KIEN_TRUC_HE_THONG.md) | Hiểu luồng ảnh → model → giao diện |
| [04 — Model và preprocessing](docs/04_MODEL_VA_TIEN_XU_LY.md) | Tích hợp **đúng** 3 model đã train |
| [05 — Giao diện Research Console](docs/05_GIAO_DIEN_5_TAB.md) | Thiết kế UI 6 trang và các nút/đầu ra |
| [06 — Cấu trúc source và hợp đồng hàm](docs/06_CAU_TRUC_CODE.md) | Phân công/lập trình Python |
| [07 — Hướng dẫn lập trình từng bước](docs/07_HUONG_DAN_LAP_TRINH.md) | Bắt đầu code, không lạc hướng |
| [08 — Kết quả training & trung thực số liệu](docs/08_KET_QUA_VA_BAO_CAO.md) | Xây trang đánh giá, bảo vệ Chương 3 |
| [09 — Kiểm thử & tiêu chí nghiệm thu](docs/09_KIEM_THU_NGHIEM_THU.md) | Biết khi nào sản phẩm thật sự hoàn tất |
| [10 — Cài đặt, chạy và demo](docs/10_CAI_DAT_VA_DEMO.md) | Chạy trực tiếp trên laptop |
| [11 — Lộ trình & câu hỏi giảng viên](docs/11_LO_TRINH_VA_HOI_DAP.md) | Hoàn thiện và chuẩn bị bảo vệ |
