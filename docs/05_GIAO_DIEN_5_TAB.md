# 05. Giao diện Research Console (6 trang, Gradio)

> Ảnh chụp giao diện thật: `docs/screenshots/` (dashboard, classification, comparison, training, architecture, testing, light mode).
>
> Tài liệu này thay thế mô tả "giao diện 5 tab" trước đây. Ứng dụng vẫn giữ nguyên toàn bộ chức năng cũ nhưng được tổ chức lại thành một research console 6 trang, giao diện **tiếng Anh**, có Dark/Light Mode và responsive.

## Nguyên tắc chung

- Giao diện người dùng dùng **tiếng Anh**; tài liệu và README bằng tiếng Việt.
- Một ảnh chỉ cho **một nhãn** từ model phân loại; không vẽ bounding box, không phát hiện nhiều quả.
- Không có số liệu, biểu đồ, prediction hay heatmap giả. File nào thiếu thì hiển thị đúng trạng thái thiếu.
- Ba model dùng ba thang điểm khác nhau; không so sánh/xếp hạng trực tiếp, không đổi margin thành phần trăm.
- Visual freshness classification **không phải** chứng nhận an toàn thực phẩm.

## Shell dùng chung

### Sidebar

- Logo + **FruitFreshnessAI** + subtitle **Fruit Quality Intelligence**.
- Điều hướng 6 trang: Dashboard, Fruit Classification, Model Comparison, Training Analytics, Architecture & Methodology, Testing & History.
- Khối **System Status** hiển thị trạng thái thật của MobileNetV2 / k-NN / Linear SVM, lấy từ `predict.model_status()` sau khi nạp artifact.
- Nút chuyển Dark/Light; trạng thái được ghi nhớ trong `localStorage`.
- Desktop: sidebar **mặc định ẩn**; nút hamburger mở drawer. Nút **ghim** (`Pin sidebar`) giữ sidebar cố định và luôn theo khi cuộn; trạng thái ghim lưu trong `localStorage`. Bỏ ghim → sidebar ẩn lại.
- Tablet/mobile: drawer với hamburger, có backdrop; nút ghim ẩn.
- Topbar được cố định (`position: fixed`) nên khi cuộn xuống vẫn mở được sidebar; khi sidebar ghim, topbar tự dịch sang phải theo bề rộng sidebar.

### Top bar

- Breadcrumb "Research Console / <trang>", tiêu đề trang hiện tại (cập nhật bằng JS khi đổi trang).
- Pill trạng thái model (3/3 ready hoặc cảnh báo), nút theme, nút "New analysis" nhảy nhanh tới trang Classification.

## Trang 1 — Dashboard

- Hero "Fruit Intelligence, Powered by AI." với minh họa neural network bằng SVG/CSS (tôn trọng `prefers-reduced-motion`).
- KPI thật: Test Accuracy, Macro F1, Macro Precision, Macro Recall, Weighted F1, Best checkpoint (epoch 10), Dataset images (13.599), Mean test inference, Deployed ONNX size.
- Model health: trạng thái load thật của 3 model + artifact size + test F1 + cách đọc score.
- Research notes: best checkpoint, group-disjoint evidence, benchmark fairness (8.000 vs 9.513 ảnh), score semantics.
- Evidence chips: đủ/thiếu file bằng chứng.

## Trang 2 — Fruit Classification

### Image workspace (ảnh dùng chung)

- `gr.Image(type="filepath")`, một uploader duy nhất cho toàn app; nằm trong trang này, không lặp lại ở các trang khác.
- Drag & drop hoặc click upload; hỗ trợ JPG/PNG/WebP; hiển thị **tên file, định dạng, độ phân giải, dung lượng**; có nút **Remove image** và **Clear results**.
- Đổi/xóa ảnh sẽ xóa kết quả cũ ở Classification, Comparison, Testing; app **không tự chạy model**.

### Model selector & analysis

- Segmented control chọn MobileNetV2 / k-NN / Linear SVM; kèm 3 model cards tóm tắt (dòng thuật toán, test accuracy/F1 thật, score semantics).
- Khi chạy: UI hiện trạng thái **Analyzing image…** với scan line/overlay trên thumbnail thật; sau khi inference xong mới hiện kết quả.
- Analysis Panel: verdict Fresh/Rotten (emerald/coral), tên quả + raw class, model, latency, score + loại score.
- Phân bố 6 lớp:
  - MobileNetV2: softmax (ghi rõ *uncalibrated*).
  - k-NN: neighbour vote share (k=7, distance-weighted).
  - Linear SVM: signed decision margins, **không phần trăm**.
- Technical details: raw label, thứ tự 6 nhãn từ `model_config.json`, loại/giá trị điểm, latency, metadata ảnh.
- Không có Grad-CAM trong bản này; không hiển thị heatmap giả.

## Trang 3 — Model Comparison (Benchmark Laboratory)

- **Comparative overview**: 3 model cards từ `model_comparison.csv`; badge "Best macro F1" tính từ CSV, không hardcode.
- **Verified experiment figures**: 6 hình PNG **thật** xuất từ training, không vẽ lại/không AI-generated:
  `model_comparison.png`, `per_class_metrics.png`, `confusion_matrix.png`, `model_sizes.png`,
  `original_vs_augmented.png`, `confidence_distribution.png`.
  Ba hình cuối được chép từ `drive-download-20261211T005517Z-1-001` (chapter3 figures/extra figures).
- Các hình PNG gốc ở trên là **nguồn benchmark duy nhất**; app không vẽ lại grouped/radar chart, confusion matrix HTML, per-class bars hay artifact bars trùng lặp. Các số liệu dẫn xuất vẫn có trong `results/reports/` để đối chiếu.
- **Same-image comparison**: dùng lại ảnh dùng chung; chạy cả 3 model; hiển thị verdict, class, score type/value, latency; banner đồng thuận/khác biệt; bảng raw score trong accordion.
- Nhấn mạnh: ba thang điểm không so sánh được; đồng thuận không phải độ chính xác.

## Trang 4 — Training Analytics

- KPI: Test accuracy/F1, best checkpoint, dataset, epochs (10 head + 40 fine-tune).
- Gallery **ảnh gốc** (`results/charts/*.png`) đặt ngay sau KPI: accuracy, loss, validation macro F1, confusion matrix, class distribution, per-class metrics, model comparison, **epoch runtime** và ảnh dự đoán đúng/sai. Không vẽ lại các chart này bằng SVG/HTML.
- Research findings: checkpoint tốt nhất là epoch 10; stage 2 không vượt stage 1; nêu rõ epoch 50 không phải checkpoint tốt nhất.
- Dataset class counts: bảng số chính xác theo lớp/split; không vẽ stacked bar trùng với `class_distribution.png`.
- Evidence status + nút **Refresh evidence from disk** (đọc lại file, không train lại).
- Transparency notes: group-disjoint theo tên file, test có offline-augmented variants, baseline 8.000 vs 9.513 ảnh, score chưa hiệu chuẩn.

## Trang 5 — Architecture & Methodology

- Sơ đồ pipeline hai nhánh bằng SVG: ảnh → histogram 96-D → k-NN/SVM; ảnh → resize/crop/normalize → MobileNetV2 ONNX → 6 logits.
- Thông số lấy từ `model_config.json` (232 px short side, crop 224, mean/std ImageNet, k=7, C=1).
- Model cards mô tả đúng input/method/output/strength/trade-off.
- Accordions: class map, preprocessing, dataset & group split audit, training config (`training_config.json`), metric definitions/score semantics, export ONNX + môi trường training.
- Limitations: 6 lớp, bề mặt, group-disjoint chưa phải kiểm chứng vật lý, baseline chưa cân bằng ngân sách, không Grad-CAM.

## Trang 6 — Testing & History

- **Testing workspace**: preview ảnh dùng chung; chọn 1 model hoặc cả 3; chọn nhãn thật (optional, mặc định Unknown); **Test & save to history**.
- Outcome: `Correct` / `Incorrect` / `Unlabeled`; chỉ dòng có nhãn thật mới vào **labeled accuracy**.
- **Analysis history**:
  - Bảng lịch sử 7 cột; tìm kiếm (file/model/nhãn/outcome), lọc theo model và outcome.
  - Chọn dòng để xem chi tiết bản ghi.
  - Empty state khi chưa có lịch sử.
  - Tải CSV (`gr.File`).
  - **Danger zone**: xóa toàn bộ lịch sử local, yêu cầu tick xác nhận; chỉ xóa dòng CSV, giữ header, không đụng model/results/ảnh.
- Lịch sử lưu ở `data/prediction_history.csv`, chỉ lưu tên file + metadata, không lưu ảnh; phạm vi local một người dùng.

## Trạng thái UI bắt buộc

| Trạng thái | Hiển thị |
|---|---|
| Chưa có ảnh | Empty state hướng dẫn upload + CTA |
| Ảnh hợp lệ | Metadata file + preview + model cards |
| Ảnh không hợp lệ | Callout lỗi rõ ràng, không gán nhãn |
| Đang inference | Panel "Analyzing image…" + scan line, chặn kết quả cũ |
| Inference thành công | Verdict + class + score + phân bố (nếu có) |
| Inference lỗi / model unavailable | "Analysis unavailable" + lỗi + hướng dẫn kiểm tra `models/` |
| Chưa có lịch sử | Empty state, bảng ẩn |
| Có lịch sử | Bảng + stats + chi tiết + export |

## Tiêu chí nghiệm thu giao diện

1. Build app trả đúng 6 trang; chỉ có **một** uploader ảnh tương tác.
2. Sidebar/top bar chuyển trang đúng, tiêu đề cập nhật, theme Dark/Light hoạt động và ghi nhớ.
3. KPI/chart không dùng số giả; thiếu file thì hiện cảnh báo đúng đường dẫn.
4. Classification, Comparison, Testing đều dùng đúng ảnh dùng chung; đổi ảnh xóa kết quả cũ.
5. Scores hiển thị đúng semantics: softmax/vote share/margin; không biến margin thành %.
6. History search/filter/details/clear-with-confirmation/export hoạt động; không ghi ảnh vào CSV.
7. Sidebar ẩn mặc định, hamburger mở drawer; nút ghim hoạt động, sidebar ghim cố định khi cuộn và ghi nhớ trạng thái.
8. Responsive ở desktop/tablet/mobile; keyboard focus rõ ràng; tôn trọng `prefers-reduced-motion`.
9. Trang Compare và Training chỉ hiển thị hình PNG thật từ training; không vẽ lại chart.
10. `pytest tests -q` pass toàn bộ.
