# Kịch bản demo 5–7 phút và vấn đáp giai đoạn 2 (Mốc ngày 3)

Tài liệu dùng trực tiếp cho buổi trình bày và vấn đáp 3 học phần (**Python**, **Hệ chuyên gia**, **Học máy**) ở mốc bàn giao cuối ngày 3. Mọi con số dưới đây đều đối chiếu trực tiếp từ mã nguồn và artifact đã kiểm định. [Đặc tả V2](SPEC.md) · [Công việc](TASKS.md) · [Phiếu nghiệm thu](REVIEW.md) · [Trạng thái](STATUS.md)

---

## 1. Chuẩn bị trước khi trình bày (chỉ dùng DB tạm)

Chạy từ thư mục gốc repo. Không chạm tệp `medical_history.db` của repo.

```bash
# 1) Tạo thư mục DB tạm cố định cho cả lượt chạy lẫn lượt khởi động lại
export DEMO_DB_DIR=$(mktemp -d)
export DEMO_DB="$DEMO_DB_DIR/history.sqlite"

# 2) (Tùy chọn) Kiểm tra nhanh trước giờ lên trình bày
MEDICAL_HISTORY_DB="$DEMO_DB_DIR/test.sqlite" .venv/bin/python -B -m unittest discover -s tests -q
node --check medical_expert/web/static/workspace.js
node --check medical_expert/web/static/assistant.js

# 3) Khởi động website demo với mô hình V1 đã khóa và DB tạm
MEDICAL_HISTORY_DB="$DEMO_DB" \
  MEDICAL_MODEL_RUN=results/t06-cv-seed42 \
  .venv/bin/python -B -m flask --app app run --host 127.0.0.1 --port 5000
```

Mở trình duyệt tại `http://127.0.0.1:5000` (trên màn hình rộng `1280px` hoặc thu hẹp `390px` khi cần kiểm responsive).

Khi demo từ bản checkout mới, trỏ `MEDICAL_MODEL_RUN` tới thư mục T06 đã huấn luyện có `models.json`. Git theo dõi mã và biểu đồ, còn artifact mô hình được tạo khi chạy [quy trình huấn luyện T06](../tasks/T06_TRAINING.md). Bộ kiểm thử có fixture riêng khi thiếu artifact. Dùng mô hình T06 để đối chiếu các điểm số của ca mẫu trong kịch bản.

> **Lệnh tái tạo 3 biểu đồ Matplotlib (nếu giảng viên yêu cầu chạy lại tại chỗ):**
>
> ```bash
> .venv/bin/python -B -m scripts.v2_build_charts
> ```
>
> Chạy hoàn toàn cục bộ bằng `pandas==3.1.1` và `matplotlib==3.11.2`, ghi 3 PNG vào `medical_expert/web/static/charts/` và cập nhật [v2_charts_manifest.json](artifacts/v2_charts_manifest.json).

---

## 2. Lộ trình demo trực tiếp 5–7 phút

| Mốc thời gian | Màn hình | Người dẫn chính | Điểm bắt buộc phải chỉ ra trên màn hình |
|---|---|---|---|
| **0:00–0:45** | **Trang chủ** (`#home`) | Bạn | Hai CTA nổi bật **“Xem ca minh họa”** và **“Xem lịch chuyên gia”**; hộp tuyên bố rõ đây là **sản phẩm học tập** (không phải chẩn đoán lâm sàng) và **danh sách chuyên gia / lịch hẹn là dữ liệu demo SQLite cục bộ**. |
| **0:45–1:30** | **Kiến thức** (`#knowledge`) | Bạn | Hai mục ngắn có **5 đường dẫn nguồn gốc** mở được: (1) cách đọc tên phép đo trên phiếu khám — nhấn mạnh Pima `plas` là **glucose huyết tương hai giờ OGTT** kèm chú thích **đơn vị nguồn chưa được xác minh** (tránh nhầm đường huyết lúc đói); (2) cách đọc điểm hỗ trợ 0–100% chưa hiệu chỉnh, cách xử lý `null` và giới hạn quần thể (768 phụ nữ gốc Pima ≥ 21 tuổi; cỡ mẫu nhỏ). |
| **1:30–3:15** | **Suy luận** (`#workspace`) | Bạn (đổi Partner ở 1 ca) | Chạy lần lượt **Pima Ca 5**, **Cleveland Ca 2 (thiếu dữ kiện)** và **Cleveland Ca 6 (ngoài miền)**; mở **Chi tiết kỹ thuật** đối chiếu `trace`; lướt nhanh **Gan (`ilpd`)** và **Thận (`ckd`, `bp=80`)** chạy **Chỉ ML**. |
| **3:15–5:00** | **Thực nghiệm** (`#models`) | Partner (đổi Bạn ở 1 bảng) | Chỉ **3 biểu đồ Matplotlib** + lệnh tái tạo 1 dòng + tra ngược ít nhất 1 con số/hình từ CSV nguồn; phân tích đủ cả **kết quả bất lợi** (Pima V1 `FP 19 → 31`; Cleveland V2 `4W/1L/0T`, Fold 5 `−0,0836`, `thalach` cần nghiệm pháp gắng sức). |
| **5:00–6:30** | **Chuyên gia & lịch** (`#experts`) + **Lịch sử** (`#history`) | Bạn | Chọn **Chuyên gia #5** thấy trạng thái hết giờ (`[]`); chọn **Chuyên gia #1** đặt lịch nhận mã `LH-...`; chạy lệnh **đua đồng thời 201/409**; **khởi động lại Flask trên cùng `$DEMO_DB`** rồi tra lại mã hẹn (`200`) và mở **Lịch sử** xác nhận dữ liệu còn nguyên. |

---

## 3. Ba ca trọng tâm ở mục Suy luận & ranh giới V1 vs hiện hành

### 3.1. Ca 5 Pima (`glucose = 90`, `bmi = 26`, `age = 45`) — Bắt buộc tách bạch 3 mốc số

Bấm **“Xem ca minh họa”** từ Trang chủ để nạp sẵn Ca 5 rồi bấm **Chạy suy luận** *(lưu ý: nếu chọn **Ca 5 · ML thấp + luật nhẹ** trong menu `Đổi ca`, ứng dụng sẽ **tự chạy ngay** — không cần bấm chạy lại để tránh ghi trùng dòng lịch sử)*, sau đó mở **Chi tiết kỹ thuật**:

| Phiên bản / Ngữ cảnh | ML (KNN `k=7`) | Hệ luật (`PIMA_TARGET_01`) | Điểm kết hợp (`C_new`) | Nhãn (ngưỡng ≥ 0,5) | Lưu ý khi trình bày |
|---|---:|---:|---:|---:|---|
| **Ứng dụng hiện hành** *(mờ liên tục sau `5022057`, `base_cf = 0,35`, `bmi_elevated = [25, 32]`)* | `1/7 ≈ 14,3%` (`0,1429`) | `μ_bmi = (26−25)/(32−25) = 1/7 ≈ 14,3%`, `α = min(1, 1/7) = 1/7` → `CF = 0,35 × 1/7 = 0,05` (**5,0%**) | `0,05 + (1/7)×(1 − 0,05) = 13/70 ≈` **18,6%** (`0,1857`) | `0` | Đây là con số đang chạy trực tiếp trên web và trong [rules.py](../../medical_expert/expert/rules.py). Luật mờ nhẹ bổ trợ mà không phủ quyết ML âm mạnh. |
| **Bản khóa V1** *(commit `b24a03c`, cắt boolean `μ > 50%`, `bmi_elevated = [23, 27]`, `CF = 0,50`)* | `1/7 ≈ 14,3%` (`0,1429`) | `μ_bmi = (26−23)/(27−23) = 75% > 50%` → **50,0%** (`0,50`) | `0,50 + (1/7)×(1 − 0,50) = 4/7 ≈` **57,1%** (`0,5714`) | `1` | Mốc tham chiếu cũ trong [T13_DEMO.md](../tasks/T13_DEMO.md) và [REVIEW.md](REVIEW.md) *(trước khi `5022057` gộp thành 1 luật mờ liên tục `[25, 32]`)*. |
| **Holdout Pima V1 đã công bố** *(T10, `n = 154`)* | `F1 = 0,495`, `FN = 30`, `FP = 19` | Luật khớp `50/154` ca | `F1 = 0,640`, **`FN 30 → 14` (−16)**, **`FP 19 → 31` (+12)** | `0` ca đổi nhãn giữa gộp cũ & gộp mới | Chỉ gắn với bản V1 đã khóa ([v2_pima_v1_holdout_counts.csv](artifacts/v2_pima_v1_holdout_counts.csv), [docs/REVIEW.md](../REVIEW.md)); **không** gán nhầm cho động cơ mờ liên tục hiện hành. |

### 3.2. Ca 2 Cleveland — Thiếu dữ kiện (`age = 60`, `bp = 135`, `chol = null`)

- Chọn **Ca 2 · Thiếu cholesterol** trong `Đổi ca` (tự động chạy ngay; hoặc bấm nút **Chưa biết** ở ô Cholesterol rồi bấm **Chạy suy luận**).
- **Hành vi khác nhau giữa 2 bộ phận:**
  - **ML (`Gaussian Naive Bayes`):** [`RuntimeModel.score`](../../medical_expert/ml/runtime.py) dùng `Preprocessor.transform` tự điền `chol` bằng **trung vị học từ tập train (`243 mg/dL`)** nên vẫn trả điểm hữu hạn (`55,4%`, `0,5543`).
  - **Hệ luật:** [`evaluate_rules`](../../medical_expert/expert/rules.py) giữ `chol_elevated` ở trạng thái **Chưa biết** (`value = null`, `membership = null`, `value_boolean = null`), không suy đoán thay → `fired_rules = []`, `rule_status = "no_matching_target_rule"`, điểm kết hợp bằng đúng điểm ML (`55,4%`).

### 3.3. Ca 6 Cleveland — Ngoài miền nhập (`age = 60`, `bp = 135`, `chol = 900`) & 2 nhóm Chỉ ML

- Chọn **Ca 6 · Ngoài miền nhập** trong `Đổi ca` (tự động gửi và báo lỗi ngay): [`validate_diagnosis_fields`](../../medical_expert/web/app.py) trả **HTTP 400** với khóa lỗi `inputs.chol` (miền hợp lệ `150–400 mg/dL`). Giao diện báo lỗi ngay dưới ô cholesterol, ẩn khung kết quả và **không ghi thêm dòng vào bảng `history` trong SQLite**.
- Chuyển tab sang **Gan (`ilpd`)** và **Thận (`ckd`, `bp = 80` nằm trong miền `50–200 mmHg`)** rồi bấm **Chạy suy luận**: cả hai trả HTTP 200 với `has_target_rules = False` (**Chỉ ML**, `rule_status = "no_matching_target_rule"`, giá trị mặc định cho `60,9%` trên Gan và `15,2%` trên Thận), thể hiện rõ phạm vi 4 nhóm bệnh thay vì ngộ nhận nhóm nào cũng có luật.

---

## 4. Đọc 3 biểu đồ Thực nghiệm & đối chiếu số liệu CSV nguồn

Chuyển sang mục **Thực nghiệm (`#models`)**, cuộn xuống khối **Bằng chứng thực nghiệm V1 & đối chứng Cleveland V2**:

1. **Hình 1 · Chọn mô hình V1 trên Pima** (`5-fold CV`, `n = 614` mẫu train, seed 42) — nguồn [v2_pima_v1_cv_models.csv](artifacts/v2_pima_v1_cv_models.csv):
   - **K-Nearest Neighbors (`k = 7`)** dẫn đầu với **`F1 = 0,6655 ± 0,0644`** (Fold 1–5: `0,7250`, `0,6265`, `0,5570`, `0,7045`, `0,7143`; OOF `TP=138, FP=62, FN=76, TN=338`) và được chọn cho V1.
   - Đứng sau: Decision Tree (ID3) `0,6552 ± 0,1022`, Ensemble Voting `0,6531 ± 0,0783`, Gaussian NB `0,6328 ± 0,0841`, Logistic Regression `0,6289 ± 0,0730`.
   - **Baseline lớp phổ biến = `0,0000`** vì trên 614 ca train có `400` ca âm / `214` ca dương nên luôn dự đoán `0` (`TP = 0`).
2. **Hình 2 · Tác động của luật trên Pima V1** (`Holdout T10 đã công bố`, `n = 154`: 54 dương, 100 âm) — nguồn [v2_pima_v1_holdout_counts.csv](artifacts/v2_pima_v1_holdout_counts.csv) và [docs/REVIEW.md](../REVIEW.md):
   - Chuyển từ **Chỉ ML (KNN, V1)** sang **Kết hợp mới (ML + Luật V1)**: **FN giảm `30 → 14` (−16 ca bỏ sót)**, **TP tăng `24 → 40` (+16)**, F1 tăng `0,495 → 0,640`, Recall tăng `0,444 → 0,741`.
   - **Đánh đổi bắt buộc phải nêu:** **FP tăng `19 → 31` (+12 ca dương giả)**, TN giảm `81 → 69` (−12). So riêng công thức gộp cũ và gộp mới có **`0` ca đổi nhãn** trên 154 ca holdout V1.
3. **Hình 3 · Mở rộng Cleveland V2 (`+thalach`)** (`5-fold CV`, `n = 242` mẫu train, seed 42, Gaussian NB, ngưỡng ≥ 0,5; **không chạm holdout T10**) — nguồn [v2_cleveland_ab_folds.csv](artifacts/v2_cleveland_ab_folds.csv) và [v2_cleveland_ab_summary.json](artifacts/v2_cleveland_ab_summary.json):
   - **Variant A** (`age, bp, chol`): `F1 = 0,5868 ± 0,0263` (**khớp mốc T06 `0,5868464868`, `max_abs_diff = 0,0`**), recall trung bình `0,5589`, OOF `TP=62, FP=38, FN=49, TN=93`.
   - **Variant B** (`age, bp, chol, thalach`): `F1 = 0,6164 ± 0,0768`, recall trung bình `0,6036`, OOF `TP=67, FP=38, FN=44, TN=93` (`TP +5`, `FN −5`, `FP +0`).
   - **Chênh lệch ghép cặp `B − A = +0,0296` với `4W/1L/0T`:**
     - Fold 1: `0,6364 → 0,7111` (`+0,0747`) · Fold 2: `0,5714 → 0,6512` (`+0,0797`) · Fold 3: `0,5909 → 0,6531` (`+0,0622`) · Fold 4: `0,5641 → 0,5789` (`+0,0148`).
     - **Chiều bất lợi ở Fold 5:** **`0,5714 → 0,4878` (`−0,0836`)**, recall tụt `0,5455 → 0,4545`, FN tăng `10 → 12`, FP tăng `8 → 9`; độ lệch chuẩn F1 tăng gần 3× (`0,0263 → 0,0768`).
   - **Kết luận khoa học:** Không đưa Variant B vào luồng suy luận website vì (a) hiệu quả không nhất quán giữa các fold, (b) `thalach` yêu cầu **kết quả nghiệm pháp gắng sức** (không sẵn có trên phiếu khám thường quy), và (c) thí nghiệm chỉ chạy trên 242 ca train/CV, chưa có vòng đánh giá độc lập.
4. **Bảng tham chiếu V2-01 (trước điền thiếu trên train)** — [v2_train_labels.csv](artifacts/v2_train_labels.csv), [v2_train_missing.csv](artifacts/v2_train_missing.csv), [v2_train_summary.json](artifacts/v2_train_summary.json):
   - Cleveland train: `242` ca (`131` âm / `111` dương), `0` missing trên cả 4 biến `age, bp, chol, thalach`.
   - Pima train: `614` ca (`400` âm / `214` dương), thiếu trước điền thiếu gồm `glucose` `4/614` (`0,65%`), `bmi` `10/614` (`1,63%`) — toàn bộ đến từ sentinel `0` (`n_native_missing = 0`) — và `age` `0/614`.

---

## 5. Đặt lịch trực tiếp, kiểm thử đua 201/409 và khởi động lại ứng dụng

1. **Thao tác trực tiếp trên UI (`#experts`):**
   - Bấm **Chuyên gia #5 (`TS. BS. Đặng Thảo Vy`)** → xác nhận trạng thái **Hiện chưa có khung giờ trống** (`GET /api/experts/5/slots` trả `[]`).
   - Bấm **Chuyên gia #1 (`BS. Nguyễn Minh Khang · Tim mạch`)**, chọn 1 khung giờ (hiển thị **giờ Việt Nam UTC+7**, ISO 8601 `+07:00`), rà soát khung **3. Kiểm tra & xác nhận đặt lịch**, bấm **Xác nhận đặt lịch** → nhận mã hẹn duy nhất `LH-...` (`201`). Giờ vừa đặt lập tức biến mất khỏi danh sách trống.
2. **Thử trực tiếp 2 yêu cầu đồng thời cho cùng một `slot_id` (`201` / `409`) và minh họa `409` trên UI:**
   - *(Mẹo minh họa luôn `409` trên giao diện)*: Trước khi chạy lệnh dưới, bấm chọn **khung giờ trống đầu tiên còn lại** của Chuyên gia #1 để khung **3. Kiểm tra & xác nhận đặt lịch** mở sẵn trạng thái **Chờ xác nhận** nhưng **chưa bấm xác nhận**.
   - Mở terminal thứ 2 (khi Flask demo vẫn đang chạy; nếu đổi cổng khác `5000`, thêm `DEMO_URL=http://127.0.0.1:<port>` ở đầu lệnh) và chạy:

   ```bash
   .venv/bin/python -B -c "
   import json, os, threading, urllib.request, urllib.error

   base = os.environ.get('DEMO_URL', 'http://127.0.0.1:5000')
   slots = json.loads(urllib.request.urlopen(f'{base}/api/experts/1/slots').read())
   assert slots, 'Chuyên gia #1 đã hết giờ trống (hãy đổi expert_id hoặc tạo DB tạm mới).'
   slot_id = slots[0]['id']
   barrier = threading.Barrier(2)
   lock = threading.Lock()
   out = []

   def book():
       req = urllib.request.Request(
           f'{base}/api/appointments',
           data=json.dumps({'slot_id': slot_id}).encode(),
           headers={'Content-Type': 'application/json'},
       )
       barrier.wait(timeout=5)
       try:
           with urllib.request.urlopen(req) as resp:
               item = (resp.status, json.loads(resp.read()))
       except urllib.error.HTTPError as err:
           item = (err.code, json.loads(err.read()))
       with lock:
           out.append(item)

   threads = [threading.Thread(target=book) for _ in range(2)]
   for t in threads: t.start()
   for t in threads: t.join()
   print('slot_id:', slot_id, 'statuses:', sorted(s for s, _ in out))
   for status, body in out:
       print(status, body)
   "
   ```

   Kết quả bắt buộc: `statuses: [201, 409]` — đúng **1 mã hẹn** được tạo trong giao dịch `BEGIN IMMEDIATE` với ràng buộc `UNIQUE(slot_id)` tại [`create_appointment`](../../medical_expert/web/appointments.py). Quay lại trình duyệt bấm **Xác nhận đặt lịch** trên khung giờ đã mở sẵn ở bước trên: giao diện nhận `409`, hiện cảnh báo xung đột và tự tải lại danh sách giờ trống.

3. **Khởi động lại Flask trên cùng DB tạm (`$DEMO_DB`):**
   - Ở terminal chạy Flask, bấm `Ctrl+C` rồi chạy lại đúng **bước 3** của mục 1 với **cùng `$DEMO_DB`** *(không chạy lại dòng `mktemp -d` kẻo tạo DB rỗng mới)*.
   - Tải lại trình duyệt, vào **Chuyên gia & lịch** → nhập mã `LH-...` vào mục **4. Tra cứu lịch bằng mã hẹn** → trả HTTP `200` đúng chuyên gia và giờ hẹn; khung giờ đã đặt vẫn không hiện lại trong danh sách trống.
   - Chuyển sang **Lịch sử (`#history`)** → toàn bộ các lượt suy luận hợp lệ đã chạy trước khi khởi động lại đều còn nguyên (và Ca 6 ngoài miền không có trong lịch sử).

---

## 6. Kịch bản đổi vai 2 người & bảng vấn đáp 4 chủ đề

Khi tập và khi bảo vệ, hai thành viên **đổi vai ít nhất một lượt**:
- **Bạn** (phụ trách hệ chuyên gia, giao diện, lịch hẹn) giải thích trực tiếp **Hình 3 (Cleveland V2 A/B)** hoặc **Hình 1 (Pima 5-fold CV)** và chỉ đúng file CSV nguồn.
- **Partner** (phụ trách Python/pandas, ML, đồ thị) tự thao tác giải thích **Ca 5 Pima / Ca 2 thiếu dữ kiện** và giải thích giao dịch **201/409** trong SQLite.

| Học phần | Câu hỏi trọng tâm của giảng viên | Trả lời chuẩn ngắn gọn & file cần mở chứng minh |
|---|---|---|
| **Python** | *Nếu thay một dòng hợp lệ trong bảng CSV nguồn, vì sao hình vẽ tự đổi?* | [`scripts/v2_build_charts.py`](../../scripts/v2_build_charts.py) đọc CSV bằng `pandas.read_csv` (`load_pima_cv_dataframe`, `load_pima_holdout_dataframe`, `load_cleveland_ab_dataframe`), kiểm tra kiểu số/hữu hạn, tính lại thứ hạng chọn mô hình (`_select_and_sort_pima_cv`) cùng hiệu `delta_f1 = f1_b − f1_a`, rồi vẽ trực tiếp bằng Matplotlib (`plot_pima_v1_model_selection`, `plot_pima_v1_rule_impact`, `plot_cleveland_v2_ab_folds`). **Lưu ý khi demo sửa thử:** chạy mặc định ưu tiên đọc `results/t06-cv-seed42/metrics.csv` & `results/t10-test-seed42/metrics.csv` cho Hình 1–2; muốn thử một bản CSV đã sửa trên thư mục tạm mà không ghi đè artifact gốc, truyền `--pima-cv-csv`, `--pima-holdout-csv` hoặc `--cleveland-folds` kèm `--charts-dir <tmp> --artifacts-dir <tmp>` (đã chứng minh tự động tại `test_modifying_source_csv_row_changes_manifest_and_rendered_png` trong [`tests/test_v2_charts.py`](../../tests/test_v2_charts.py)). Dẫn chứng 1 điểm: KNN `0,6655` từ [v2_pima_v1_cv_models.csv](artifacts/v2_pima_v1_cv_models.csv) hoặc Fold 5 `−0,0836` từ [v2_cleveland_ab_folds.csv](artifacts/v2_cleveland_ab_folds.csv). |
| **Python** | *Hai người bấm đặt cùng một khung giờ thì chuyện gì xảy ra?* | [`create_appointment`](../../medical_expert/web/appointments.py) mở giao dịch `BEGIN IMMEDIATE` (khóa ghi SQLite, `busy_timeout = 10000 ms`) kết hợp ràng buộc `UNIQUE(slot_id)` trên bảng `appointments`. Kết nối đến trước `COMMIT` trả `201` kèm mã `LH-...`; kết nối thứ hai bắt `SlotAlreadyBookedError` và [`api_create_appointment`](../../medical_expert/web/app.py) trả `409`. Kiểm chứng tự động tại [`tests/test_v2_integration_e2e.py`](../../tests/test_v2_integration_e2e.py) và [`tests/test_v2_appointments.py`](../../tests/test_v2_appointments.py). |
| **Hệ chuyên gia** | *Vì sao Ca 5 hiện 18,6% trên web còn tài liệu V1 ghi 57,1%? Ô trống ảnh hưởng ML và luật khác nhau ra sao?* | Chỉ rõ hai mốc trong [rules.py](../../medical_expert/expert/rules.py) & [fusion.py](../../medical_expert/expert/fusion.py): V1 khóa (`b24a03c`) dùng `bmi_elevated = [23, 27]` với cắt boolean `μ > 50%` (`bmi = 26` cho `μ = 75% > 50%`, `CF = 0,50`) → `0,50 + (1/7)(1 − 0,50) = 57,1%`; bản hiện hành (`5022057`) gộp thành mờ liên tục `[25, 32]` với `CF = 0,35 × μ`, nên `bmi = 26` cho `μ = 1/7` → `CF = 5,0%` → `0,05 + (1/7)(1 − 0,05) = 18,6%`. Với ô trống (`null` như Ca 2): ML điền trung vị train ([runtime.py](../../medical_expert/ml/runtime.py)), còn luật giữ `Chưa biết` (`None`) và không kích hoạt. Gan & Thận chưa có luật đích nên chạy Chỉ ML. |
| **Học máy** | *Quần thể Pima là ai? Vì sao chọn KNN? F1 trung bình Cleveland V2 tăng `+0,0296` có đủ đưa vào ứng dụng không?* | OpenML #37 gồm **768 phụ nữ gốc Pima ≥ 21 tuổi** gần Phoenix, Arizona — không khái quát trực tiếp sang dân số chung. Trên cùng 5 fold train (614 ca), KNN đạt `0,6655` cao nhất (vượt Tree `0,6552`, Logistic `0,6289`, Baseline `0,0000`). Với Cleveland V2 (`+thalach`), **không đủ** để triển khai: chỉ chạy train/CV 242 ca (holdout T10 chưa chạm), kết quả `4W/1L/0T` (Fold 5 giảm `−0,0836`, std tăng `0,0263 → 0,0768`), và `thalach` cần nghiệm pháp gắng sức. Xem [v2_cleveland_ab.py](../../scripts/v2_cleveland_ab.py) và [T06_TRAINING.md](../tasks/T06_TRAINING.md). |
| **Đối chứng** | *Thêm luật đã sửa lỗi nào và gây thêm lỗi nào? Đổi công thức gộp tác động ra sao?* | Trên 154 ca holdout Pima V1 ([docs/REVIEW.md](../REVIEW.md), [T10_HOLDOUT.md](../tasks/T10_HOLDOUT.md), [T12_ERROR_ANALYSIS.md](../tasks/T12_ERROR_ANALYSIS.md)): thêm luật giảm bỏ sót dương **FN `30 → 14` (−16 ca)** nhưng tăng dương giả **FP `19 → 31` (+12 ca)** (`F1 0,495 → 0,640`). Gộp mới chỉ cộng bằng chứng ML đúng 1 lần; so với gộp cũ có **`0` ca đổi nhãn** trên holdout V1 vì mỗi luật đích V1 vốn có `CF ≥ 0,5`. Nhắc thêm nhược điểm F1 lớp dương trên ILPD (`F1 = 0,834` nhưng chỉ nhận đúng `5/33` ca âm, `28 FP`). |

---

## 7. Danh sách tự kiểm bắt buộc do hai sinh viên hoàn tất trước khi chốt V2-06

> **Lưu ý trung thực:** Các kiểm thử tự động ([test_v2_integration_e2e.py](../../tests/test_v2_integration_e2e.py)) và lượt chạy thử giao diện chỉ xác nhận phần kỹ thuật. Hai hạng mục con người dưới đây **không được điền thay** — hai thành viên cần tự thực hiện rồi cập nhật kết quả thực tế vào [REVIEW.md](REVIEW.md) và [STATUS.md](STATUS.md).

- [ ] **Tập chạy demo trực tiếp 5–7 phút và đổi vai 2 người** (ghi ngày tập, thời lượng thực tế, người dẫn từng phần, ca suy luận và bảng thực nghiệm đã đổi vai giải thích).
- [ ] **Ghi nhận số giờ công thực tế** của từng thành viên cho từng ngày (so với ước lượng 5–6 giờ/người/ngày trong [STATUS.md](STATUS.md)).
- [ ] **Chốt danh sách lỗi còn mở và quyết định phần ngày 4 (`V2-07` trợ lý)** vào cuối [REVIEW.md](REVIEW.md) và [STATUS.md](STATUS.md).

## 8. Lượt tập có trợ lý ngày 4

Tạo DB tạm mới bằng mục 1 để chuyên gia số 1 còn đủ giờ cho các bước đặt lịch và thử xung đột. Mở tab **Network** trong DevTools để xem phản hồi của hai lần gửi ca 5.

1. Chạy form **Suy luận** cho **Tiểu đường** với glucose `90`, BMI `26` và tuổi `45`. Giữ lại `trace` trong phản hồi `POST /api/diagnose`. Từ trang chủ chọn **Mở trợ lý hội thoại**, bấm **Nhập chỉ số & Suy luận** và chọn **Tiểu đường**. Nhập glucose `90`, BMI `25` và tuổi `45,5`. Khi trợ lý yêu cầu tuổi nguyên, nhập `45`, gõ `sửa BMI 26`, kiểm tra bản tóm tắt rồi bấm **Chạy suy luận**. So toàn bộ `trace` của hai phản hồi, gồm luật `PIMA_TARGET_01` và các điểm ML `14,3%`, luật `5,0%`, kết hợp `18,6%`. Bấm **Xem chi tiết đầy đủ trong Suy luận** và kiểm tra lịch sử vẫn có 2 dòng.
2. Quay lại **Trợ lý** và chọn **Suy luận nhóm bệnh khác** rồi chọn **Tim mạch**. Nhập tuổi `60`, huyết áp `135`, rồi thử cholesterol `900`. Trợ lý hỏi lại cholesterol. Bấm **Chưa biết**, chạy suy luận và mở chi tiết để thấy fact luật **Chưa biết**. Nhánh ML dùng trung vị train `243 mg/dL` đã đối chiếu trong [kiểm thử tích hợp](../../tests/test_v2_integration_e2e.py). Quay lại **Trợ lý**, gõ `Glucose OGTT là gì?` và mở liên kết tới mục kiến thức về phép đo.
3. Quay lại **Trợ lý** và chọn **Đặt lịch chuyên gia mẫu**, chuyên gia số 1 và giờ trống đầu tiên. Kiểm tra tên người và giờ UTC+7. Gõ `Hướng dẫn tôi cách xác nhận`, kiểm tra trợ lý vẫn chờ xác nhận rồi bấm **Đổi ý / Hủy**. Bấm **Xem lại giờ trống** để kiểm tra giờ đó vẫn còn. Chọn lại giờ đó, bấm **Xác nhận đặt lịch** để nhận một mã `LH-…`, rồi tra mã trong trợ lý.
4. Bắt đầu lượt đặt mới cho chuyên gia số 1, chọn giờ trống đầu tiên và dừng ở bước xác nhận. Chạy lệnh đua 201/409 ở mục 5 trên cùng DB tạm. Quay lại trợ lý và bấm **Xác nhận đặt lịch**. Trợ lý báo xung đột, tải giờ còn lại và chờ một lần xác nhận mới. Chọn giờ khác, kiểm tra thông tin và xác nhận để nhận mã thứ hai của trợ lý.

Đối chiếu số bản ghi sau từng bước bằng [lệnh đếm SQLite](STATUS.md#kiểm-lại-v2-07). Tổng số lịch lần lượt là 0 sau khi đổi ý, 1 sau xác nhận đầu, 2 sau lệnh cạnh tranh, vẫn là 2 sau 409 và 3 sau xác nhận giờ mới. Thử tra lại mã đầu tiên sau khi khởi động Flask trên cùng DB. Partner tự chạy lại kịch bản và ghi kết quả vào [phiếu nghiệm thu](REVIEW.md) và [trạng thái](STATUS.md).
