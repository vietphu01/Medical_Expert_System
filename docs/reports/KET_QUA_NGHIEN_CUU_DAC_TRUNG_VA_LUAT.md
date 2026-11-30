# Kết quả nghiên cứu: Chọn ba chỉ số đầu vào, PCA và giá trị của luật chuyên gia

## Đề xuất mở đầu cho biểu mẫu tiểu đường Pima

**Khuyến nghị: Giữ nguyên bộ ba `glucose – BMI – tuổi` (`plas, mass, age`) cho biểu mẫu Pima; không thay `glucose` bằng `insulin` (`insu, mass, age`).**

Dù `insu, mass, age` từng đứng hạng 1/56 về tỷ lệ tái tạo không nhãn trên ma trận đã điền thiếu (**50,44%** so với **49,11%** của `plas, mass, age` trong [báo cáo PCA lịch sử](PCA_BA_DAC_TRUNG.md)), kết quả có nhãn trên đúng **614 hồ sơ phát triển** (5 fold, seed 42, Logistic Regression `lr=0,1`, `epochs=300`) cho thấy đổi sang `insulin` làm **giảm mạnh cả khả năng dự đoán lẫn khả năng áp dụng thực tế**:

| Phương án trên Pima (n = 614) | Biến được chọn (5 fold) | ROC-AUC TB ± SD | ΔAUC từng fold so với hiện tại | F1 @ 0,5 (TB ± SD) | Bỏ sót (FN) | Báo nhầm (FP) | Hồ sơ đủ 3 giá trị thực |
|---|---|---:|---|---:|---:|---:|---:|
| **Hiện tại (`current_3`)** | `plas, mass, age` (5/5) | **0,8322 ± 0,0391** | Mốc (`0,0000`) | **0,6289 ± 0,0730** | **92** | **52** | **600 / 614 (97,72%)** |
| **Đối chứng insulin (`pima_insulin_3`)** | `insu, mass, age` (5/5) | 0,7485 ± 0,0346 | `−0,0929`, `−0,0712`, `−0,0445`, `−0,1009`, `−0,1092` (TB **−0,0837**) | 0,4548 ± 0,0343 | 133 (+41) | 60 (+8) | **314 / 614 (51,14%)** |
| Tái tạo tốt nhất (`recon_best_3`) | `insu, mass, age` (5/5) | 0,7485 ± 0,0346 | Trùng hoàn toàn đối chứng insulin (TB **−0,0837**) | 0,4548 ± 0,0343 | 133 (+41) | 60 (+8) | 314 / 614 (51,14%) |
| Chọn theo nhãn mRMR (`mrmr_3`) | **`plas, mass, age` (5/5)** | **0,8322 ± 0,0391** | Trùng hoàn toàn bộ hiện tại (`0,0000`) | **0,6289 ± 0,0730** | **92** | **52** | **600 / 614 (97,72%)** |

- **Khả năng phân biệt nhãn:** Giữ `glucose` vượt `insulin` **+0,0837 ROC-AUC** trên trung bình 5 fold và thắng ở **5/5 fold** (chênh lệch từ `+0,0445` đến `+0,1092`), đồng thời tăng F1 từ `0,4548` lên `0,6289`, giảm `41` ca bỏ sót (`133 → 92`) và giảm `8` báo động giả (`60 → 52`).
- **Mức đầy đủ dữ kiện thực tế:** Trước khi điền thiếu, Pima thiếu `insulin` ở **299/614** hồ sơ (chỉ thiếu `glucose` ở **4/614** và `BMI` ở **10/614**, `tuổi` `0/614`). Do đó, bộ `glucose–BMI–tuổi` dùng được trên **600/614 (97,72%)** hồ sơ có đủ ba giá trị thật, trong khi bộ `insulin–BMI–tuổi` chỉ còn **314/614 (51,14%)** — mất **286 hồ sơ** (tụt `46,58` điểm phần trăm).
- **Nhất quán giữa quy trình có nhãn và không nhãn:** Chọn biến không nhãn theo sai số tái tạo (`recon_best_3`) luôn chọn `insu, mass, age` ở cả 5 fold vì ưu tiên tái tạo hiệp phương sai trên ma trận đã điền trung vị, còn quy trình có nhãn `mrmr_3` chọn đúng `plas, mass, age` ở **5/5 fold** (và khi fit lại trên toàn bộ 614 ca phát triển vẫn chọn `plas, mass, age`).

*Nguồn số liệu trực tiếp:* `results/feature-study-pima-v1/metrics.csv` · `results/feature-study-pima-v1/fold_details.csv` · `results/feature-study-pima-v1/metadata.json` · `results/feature-study-all-v1/metrics.csv`.

---

## Phạm vi dữ liệu và quy ước thí nghiệm

- **Chỉ dùng dữ liệu phát triển theo manifest đã khóa (seed 42):** Cleveland (**242** ID), Pima (**614** ID), ILPD (**456** ID), CKD (**320** ID) từ [manifest T04](../../manifests/t04_split_manifest.json) và [manifest T05](../../manifests/t05_split_manifest.json). Tập holdout T10 được giữ nguyên cho kết quả V1 đã công bố và **không bao giờ được phân tích cú pháp** trong mã nghiên cứu (dòng nguồn được lọc theo `train_ids` sau kiểm tra SHA-256 toàn tệp trước khi đọc giá trị hay nhãn).
- **Nhãn chuẩn (`y_true`):** Khớp từ `results/t06-cv-seed42/predictions.csv` (`split=validation`, `experiment=ml`, `variant=logistic`) sau khi đối chiếu SHA-256 nguồn và `split_manifest.json` của T06.
- **Tiền xử lý và mô hình cho RQ2 và RQ1:** Dùng `new_model("logistic")` (`lr=0,1`, `epochs=300`), mã hóa Pima `0 → thiếu` cho `plas, pres, skin, insu, mass` (giữ `preg=0` hợp lệ), điền trung vị/mode, tâm hóa và chia tỷ lệ theo từng khối biến gốc (mỗi biến gốc có tổng phương sai bằng 1) **chỉ học trên phần huấn luyện của từng fold**.
- **Luật cho RQ3:** Đọc trực tiếp bộ luật V1 đã khóa (`boolean_membership_gt_0.5`) từ [t10_lock.json](../../manifests/t10_lock.json), tách biệt hoàn toàn với hệ luật mờ liên tục mới hơn của V2 trong [rules.py](../../medical_expert/expert/rules.py).

---

## RQ2 · Chọn ba chỉ số gốc cho biểu mẫu trên cả bốn bộ dữ liệu

### 1. Bảng tổng hợp 5-fold CV (dữ liệu phát triển)

Chỉ số chính là **ROC-AUC trung bình qua 5 fold**. Bảng dưới đây trình bày toàn bộ các phương án (mỗi phương án có đúng 1 dự đoán ngoài fold cho mỗi ID phát triển) cùng số ca bỏ sót (`FN`), báo động giả (`FP`) ở ngưỡng `0,5` và tỷ lệ điền đủ trên dữ liệu gốc trước điền thiếu.

| Bộ dữ liệu (n) | Phương án | ROC-AUC TB ± SD | ΔAUC TB vs hiện tại (5 fold) | F1 @ 0,5 TB ± SD | TP / FP / FN / TN | Điền đủ (hồ sơ / %) |
|---|---|---:|---:|---:|---|---:|
| **Pima** (614) | `current_3` (`plas, mass, age`) | **0,8322 ± 0,0391** | `0,0000` | **0,6289 ± 0,0730** | 122 / 52 / 92 / 348 | **600 / 614 (97,72%)** |
| | `pima_insulin_3` (`insu, mass, age`) | 0,7485 ± 0,0346 | `−0,0837` (0W/5L) | 0,4548 ± 0,0343 | 81 / 60 / 133 / 340 | 314 / 614 (51,14%) |
| | `recon_best_3` | 0,7485 ± 0,0346 | `−0,0837` (0W/5L) | 0,4548 ± 0,0343 | 81 / 60 / 133 / 340 | 314 / 614 (51,14%) |
| | `mrmr_3` | **0,8322 ± 0,0391** | `0,0000` (5T) | **0,6289 ± 0,0730** | 122 / 52 / 92 / 348 | **600 / 614 (97,72%)** |
| **Cleveland** (242) | `current_3` (`age, trestbps, chol`) | 0,6453 ± 0,0434 | `0,0000` | 0,5413 ± 0,0507 | 55 / 37 / 56 / 94 | **242 / 242 (100,00%)** |
| | `recon_best_3` | 0,7768 ± 0,0569 | `+0,1315` (5W/0L) | 0,6953 ± 0,0553 | 72 / 24 / 39 / 107 | 241 / 242 (99,58%) |
| | `mrmr_3` | **0,8584 ± 0,0455** | **`+0,2130`** (5W/0L) | **0,7704 ± 0,0627** | **83 / 21 / 28 / 110** | 236 / 242 (97,52%) |
| **ILPD** (456) | `current_3` (`TB, ALB, Age`) | 0,7050 ± 0,0721 | `0,0000` | 0,8199 ± 0,0268 | 313 / 125 / 12 / 6 | **456 / 456 (100,00%)** |
| | `recon_best_3` | **0,7284 ± 0,0611** | **`+0,0234`** (4W/1L) | **0,8257 ± 0,0094** | **320 / 130 / 5 / 1** | **456 / 456 (100,00%)** |
| | `mrmr_3` | 0,6925 ± 0,0544 | `−0,0126` (2W/3L) | 0,8203 ± 0,0274 | 314 / 126 / 11 / 5 | **456 / 456 (100,00%)** |
| **CKD** (320) | `current_3` (`sc, bp, age`) | 0,8133 ± 0,0364 | `0,0000` | 0,7865 ± 0,0318 | 166 / 56 / 34 / 64 | **290 / 320 (90,62%)** |
| | `recon_best_3` | 0,9670 ± 0,0201 | `+0,1536` (5W/0L) | 0,9186 ± 0,0463 | 177 / 8 / 23 / 112 | 242 / 320 (75,62%) |
| | `mrmr_3` | **0,9982 ± 0,0021** | **`+0,1849`** (5W/0L) | **0,9715 ± 0,0155** | **189 / 0 / 11 / 120** | 246 / 320 (76,88%) |

*Ghi chú:* `W/L/T` là số fold thắng / thua / hòa về ROC-AUC so với `current_3`. Nguồn: `results/feature-study-all-v1/metrics.csv` và `results/feature-study-all-v1/fold_details.csv`.

### 2. Độ ổn định chọn biến qua 5 fold và bộ ba đề xuất khi fit lại toàn tập phát triển

Khi các fold chọn những bộ ba khác nhau, điểm OOF ở bảng trên đánh giá **quy trình chọn biến**. Cột cuối ghi bộ ba thu được khi fit lại đúng quy trình đó trên toàn bộ tập phát triển (chỉ dùng làm **đề xuất cố định cho đợt xác nhận độc lập sau này**, không chấm lại trong mẫu).

| Bộ | Phương án | Bộ ba được chọn ở Fold 1 → Fold 5 (kèm ΔAUC vs hiện tại) | Tần suất chọn biến (0–5 fold) | Refit toàn tập phát triển (điền đủ) |
|---|---|---|---|---|
| **Pima** | `recon_best_3` | F1–F5: `insu\|mass\|age` (`−0,0929`, `−0,0712`, `−0,0445`, `−0,1009`, `−0,1092`) | `insu`: 5, `mass`: 5, `age`: 5 | `insu, mass, age` (314/614 · 51,14%) |
| | `mrmr_3` | F1–F5: `plas\|mass\|age` (`0,0000` cả 5 fold) | `plas`: 5, `mass`: 5, `age`: 5 | **`plas, mass, age`** (600/614 · 97,72%) |
| **Cleveland** | `recon_best_3` | F1: `age\|sex\|oldpeak` (`+0,1582`), F2: `age\|exang\|oldpeak` (`+0,0401`), F3: `age\|sex\|exang` (`+0,1285`), F4: `chol\|thalach\|thal` (`+0,1206`), F5: `age\|exang\|oldpeak` (`+0,2098`) | `age`: 4, `exang`: 3, `oldpeak`: 3, `sex`: 2, `chol`: 1, `thalach`: 1, `thal`: 1 | `age, exang, oldpeak` (242/242 · 100,00%) |
| | `mrmr_3` | F1: `thal\|ca\|cp` (`+0,2306`), F2: `thal\|ca\|oldpeak` (`+0,1388`), F3: `thal\|ca\|exang` (`+0,2290`), F4: `thal\|ca\|oldpeak` (`+0,2430`), F5: `thal\|ca\|cp` (`+0,2238`) | `thal`: 5, `ca`: 5, `cp`: 2, `oldpeak`: 2, `exang`: 1 | `thal, ca, cp` (236/242 · 97,52%) |
| **ILPD** | `recon_best_3` | F1: `TB\|Sgpt\|ALB` (`+0,0046`), F2: `DB\|Sgpt\|ALB` (`+0,0124`), F3: `DB\|Sgpt\|ALB` (`−0,0101`), F4: `DB\|Sgpt\|ALB` (`+0,0609`), F5: `DB\|Sgpt\|ALB` (`+0,0491`) | `Sgpt`: 5, `ALB`: 5, `DB`: 4, `TB`: 1 | **`DB, Sgpt, ALB`** (456/456 · 100,00%) |
| | `mrmr_3` | F1: `TB\|Age\|Sgpt` (`−0,0114`), F2: `DB\|Age\|Alkphos` (`+0,0396`), F3: `TB\|TP\|Alkphos` (`−0,0669`), F4: `DB\|Age\|Gender` (`−0,0337`), F5: `DB\|Age\|ALB` (`+0,0095`) | `Age`: 4, `DB`: 3, `TB`: 2, `Alkphos`: 2, `Gender`: 1, `Sgpt`: 1, `TP`: 1, `ALB`: 1 | `TB, Age, Alkphos` (456/456 · 100,00%) |
| **CKD** | `recon_best_3` | F1: `bgr\|sc\|hemo` (`+0,1698`), F2: `pc\|sc\|hemo` (`+0,2125`), F3: `pc\|pcv\|dm` (`+0,1651`), F4: `sc\|pcv\|dm` (`+0,0740`), F5: `bgr\|sc\|pcv` (`+0,1469`) | `sc`: 4, `pcv`: 3, `pc`: 2, `bgr`: 2, `hemo`: 2, `dm`: 2 | `pc, hemo, dm` (236/320 · 73,75%) |
| | `mrmr_3` | F1: `hemo\|sg\|sc` (`+0,1750`), F2: `hemo\|sg\|htn` (`+0,2271`), F3: `hemo\|sg\|htn` (`+0,2021`), F4: `hemo\|sg\|htn` (`+0,1208`), F5: `hemo\|sg\|htn` (`+0,1995`) | `hemo`: 5, `sg`: 5, `htn`: 4, `sc`: 1 | `hemo, sg, htn` (248/320 · 77,50%) |

*Nguồn:* `results/feature-study-all-v1/metadata.json` (`results.rq2_features.*.selection_frequency` và `full_dev_refit_proposal`) · `results/feature-study-all-v1/fold_details.csv`.

### 3. Quyết định và yêu cầu thu thập lâm sàng cho từng bộ

1. **Pima (Tiểu đường):** **Giữ nguyên `plas, mass, age` (glucose – BMI – tuổi).** Không có phương án nào vượt mốc hiện tại; `mrmr_3` khẳng định lại bộ hiện tại trên 5/5 fold, còn `recon_best_3`/`pima_insulin_3` kém cả AUC (`−0,0837`) lẫn độ đầy đủ (`−286` hồ sơ). Lưu ý vẫn cần xác minh đơn vị cột `plas` (glucose huyết tương 2 giờ OGTT) theo [hồ sơ T03](../tasks/T03_DATA_SOURCES.md).
2. **ILPD (Gan):** **Đề xuất đưa `DB, Sgpt, ALB` (từ quy trình `recon_best_3`) vào đợt xác nhận độc lập.** Đây là bộ duy nhất đạt **cả hai tiêu chí đồng thuận**: ROC-AUC tăng (`+0,0234`, thắng 4/5 fold, `F1` tăng nhẹ và `FN` giảm từ 12 xuống 5 ở ngưỡng 0,5) trong khi tỷ lệ điền đủ giữ **100% (456/456)**. Về thu thập, `DB` (bilirubin trực tiếp), `Sgpt` (ALT) và `ALB` (albumin) cùng nằm trong gói xét nghiệm sinh hóa chức năng gan thường quy (không cần thêm nghiệm pháp mới), nhưng cần xác minh đơn vị nguồn của cả ba cột trước khi đưa vào biểu mẫu chính thức. Ngược lại, `mrmr_3` giảm AUC (`−0,0126`) và đổi biến liên tục qua cả 5 fold.
3. **Cleveland (Tim mạch):** **Hai tiêu chí trái chiều kèm rào cản thu thập chuyên sâu — không thay trực tiếp biểu mẫu sàng lọc cơ bản; chỉ cân nhắc xác nhận tiếp cho chế độ phòng khám tim mạch có cận lâm sàng.**
   - `mrmr_3` tăng AUC rất lớn (**`+0,2130`**, `0,6453 → 0,8584`, `FN` giảm một nửa `56 → 28`, `FP` giảm `37 → 21`) nhưng tỷ lệ điền đủ giảm nhẹ (`242/242 → 236/242`, `−6` hồ sơ do thiếu `ca` 4 ca và `thal` 2 ca). Quan trọng hơn: **`ca`** đòi hỏi chiếu X-quang huỳnh quang mạch vành (fluoroscopy) và **`thal`** đòi hỏi xạ hình tưới máu cơ tim bằng thallium — người dùng phổ thông không có sẵn.
   - `recon_best_3` tăng AUC **`+0,1315`** (`0,6453 → 0,7768`, điền đủ `241/242 = 99,58%`, refit `age, exang, oldpeak` đủ `242/242`), nhưng cả `exang` (đau thắt ngực khi gắng sức) và `oldpeak` (ST chênh xuống khi gắng sức) đều cần **nghiệm pháp gắng sức có điện tâm đồ**, cùng giới hạn triển khai như `thalach` đã ghi nhận trong [đối chứng V2 Cleveland](../v2/STATUS.md).
4. **CKD (Thận):** **Hai tiêu chí trái chiều mạnh — đáng xác nhận tiếp trên dữ liệu độc lập nếu chấp nhận bổ sung tổng phân tích nước tiểu & công thức máu.**
   - `mrmr_3` nâng ROC-AUC từ `0,8133` lên **`0,9982`** (`+0,1849`, `FP` giảm từ `56` xuống `0`, `FN` từ `34` xuống `11`, chọn ổn định `hemo, sg, htn` ở 4/5 fold và refit), nhưng số hồ sơ điền đủ giảm mạnh từ **290/320 (90,62%)** xuống **246/320 (76,88%)** (`−44` hồ sơ; refit `248/320 = 77,50%`) do `sg` thiếu 39/320 và `hemo` thiếu 38/320 trong bộ gốc UCI.
   - Về thu thập lâm sàng, `hemo` (hemoglobin trong công thức máu), `sg` (tỷ trọng nước tiểu trong tổng phân tích nước tiểu) và `htn` (tiền sử tăng huyết áp) đều dễ thu thập ở tuyến y tế cơ sở. Tuy nhiên cần kiểm chứng độc lập và thận trọng vì điểm gần `1,00` trên UCI CKD dễ chịu ảnh hưởng bởi cấu trúc giá trị thiếu không ngẫu nhiên giữa nhóm bệnh và nhóm chứng.

---

## RQ1 · Quan hệ giữa phương sai PCA và khả năng dự đoán

![RQ1: ROC-AUC của Logistic theo mức phương sai PCA so với dùng đủ biến](feature_study_pca_roc_auc.png)

*Biểu đồ được tạo từ `results/feature-study-all-v1/pca_roc_auc.png` và lưu bản dùng cho báo cáo tại [feature_study_pca_roc_auc.png](feature_study_pca_roc_auc.png).*

| Bộ (cột gốc → chiều mã hóa) | Cấu hình | Số PC `k` (5 fold) | Phương sai thực đạt (min–max) | ROC-AUC TB ± SD | ΔAUC vs đủ biến (từng fold) |
|---|---|---|---:|---:|---|
| **Cleveland** (13 → 25) | PCA 50% | `4, 4, 4, 4, 4` | 50,26% – 52,83% | 0,9086 ± 0,0395 | `−0,0019` (`+0,0067, −0,0251, +0,0087, −0,0017, +0,0017`) |
| | PCA 70% | `7, 7, 7, 7, 7` | 71,54% – 72,40% | 0,9082 ± 0,0360 | `−0,0024` (`+0,0101, −0,0184, −0,0017, −0,0105, +0,0087`) |
| | PCA 85% | `10, 10, 10, 10, 10` | 85,88% – 86,84% | 0,9081 ± 0,0290 | `−0,0024` (`−0,0017, −0,0033, −0,0087, +0,0017, +0,0000`) |
| | PCA 95% | `14, 13, 14, 14, 14` | 95,12% – 96,99% | 0,9054 ± 0,0313 | `−0,0052` (`−0,0034, −0,0033, −0,0070, −0,0035, −0,0087`) |
| | **Đủ biến** | `25` | 100,00% | **0,9105 ± 0,0308** | Mốc (`0,0000`) |
| **Pima** (8 → 8) | PCA 50% | `3, 3, 3, 3, 3` | 60,55% – 62,65% | 0,8205 ± 0,0448 | `−0,0186` (`−0,0218, −0,0346, +0,0180, −0,0244, −0,0304`) |
| | PCA 70% | `4, 4, 4, 4, 4` | 72,15% – 73,33% | 0,8194 ± 0,0464 | `−0,0197` (`−0,0195, −0,0378, +0,0108, −0,0230, −0,0292`) |
| | PCA 85% | `6, 6, 6, 6, 6` | 89,04% – 89,87% | 0,8288 ± 0,0473 | `−0,0103` (`−0,0169, −0,0241, +0,0128, −0,0169, −0,0065`) |
| | **PCA 95%** | `7, 7, 7, 7, 7` | 95,05% – 95,38% | **0,8409 ± 0,0451** | **`+0,0017`** (`−0,0015, +0,0020, +0,0047, −0,0003, +0,0036`) |
| | Đủ biến | `8` | 100,00% | 0,8392 ± 0,0456 | Mốc (`0,0000`) |
| **ILPD** (10 → 11) | PCA 50% | `3, 3, 3, 3, 3` | 61,75% – 63,16% | 0,7306 ± 0,0552 | `−0,0069` (`−0,0217, +0,0006, −0,0373, +0,0183, +0,0053`) |
| | PCA 70% | `4, 4, 4, 4, 4` | 72,25% – 73,40% | 0,7325 ± 0,0501 | `−0,0051` (`−0,0182, +0,0024, −0,0266, +0,0095, +0,0077`) |
| | **PCA 85%** | `6, 6, 6, 6, 6` | 89,86% – 91,16% | **0,7429 ± 0,0459** | **`+0,0053`** (`−0,0006, +0,0012, +0,0266, −0,0024, +0,0018`) |
| | PCA 95% | `7, 7, 7, 7, 7` | 96,52% – 98,43% | 0,7365 ± 0,0467 | `−0,0011` (`−0,0017, +0,0006, −0,0006, −0,0024, −0,0012`) |
| | Đủ biến | `11` | 100,00% | 0,7376 ± 0,0471 | Mốc (`0,0000`) |
| **CKD** (24 → 48) | PCA 50% | `5, 5, 5, 5, 5` | 52,84% – 53,30% | 0,9948 ± 0,0084 | `−0,0044` (`+0,0000, +0,0000, −0,0177, −0,0031, −0,0010`) |
| | PCA 70% | `10, 10, 10, 10, 10` | 71,77% – 72,83% | 0,9967 ± 0,0056 | `−0,0025` (`+0,0000, −0,0010, −0,0104, −0,0010, +0,0000`) |
| | PCA 85% | `16, 15, 16, 15, 16` | 85,17% – 86,76% | 0,9977 ± 0,0033 | `−0,0015` (`+0,0000, −0,0031, −0,0042, +0,0000, +0,0000`) |
| | PCA 95% | `23, 23, 23, 23, 23` | 95,17% – 95,57% | 0,9985 ± 0,0029 | `−0,0006` (`+0,0000, +0,0000, −0,0031, +0,0000, +0,0000`) |
| | **Đủ biến** | `48` | 100,00% | **0,9992 ± 0,0017** | Mốc (`0,0000`) |

**Nhận xét chính cho RQ1:**
- **Không có quan hệ tăng đơn điệu tuyệt đối giữa % phương sai PCA và ROC-AUC:**
  - *Cleveland* chững gần như phẳng ngay từ mốc 50% (`k=4`, `0,9086` chỉ kém đủ 25 chiều `0,0019`), và khi lên 95% (`k=13–14`) AUC thậm chí hơi giảm về `0,9054` (`−0,0052`, giảm ở cả 5/5 fold so với đủ biến).
  - *Pima* minh họa rõ luận điểm Jolliffe (1982): từ 50% (`k=3`) lên 70% (`k=4`) AUC giảm nhẹ (`0,8205 → 0,8194`), nhưng bước nhảy lớn nhất lại xảy ra ở thành phần phương sai nhỏ **PC7** (từ 85% `k=6` lên 95% `k=7`: `+0,0121`, đạt `0,8409`, nhỉnh hơn đủ 8 biến `+0,0017`).
  - *ILPD* đạt đỉnh ở **85% (`k=6`, `0,7429`, vượt đủ biến `+0,0053`)** rồi giảm khi thêm PC7 ở mốc 95% (`0,7365`, `−0,0064` so với 85%).
  - *CKD* tăng đơn điệu nhưng biên độ rất hẹp (`0,9948 → 0,9985`, chỉ `+0,0037`) vì 5 PC đầu đã gần bão hòa trần `1,0`.
- **Giới hạn diễn giải:** Thí nghiệm PCA giả định đã thu thập **đủ toàn bộ các cột gốc** trước khi chiếu xuống `k` chiều, nên kết quả nói về số chiều biểu diễn sau khi đã có đủ xét nghiệm, không giảm số ô người dùng phải nhập như RQ2.

*Nguồn số liệu:* `results/feature-study-all-v1/metrics.csv` (`experiment=rq1_pca`) · `results/feature-study-all-v1/fold_details.csv` · `results/feature-study-all-v1/metadata.json`.

---

## RQ3 · So ML thuần và ML kết hợp luật V1 ở cùng mục tiêu độ nhạy

### 1. Tái lập mốc lịch sử T09 (`validation/ablation`)

Tái lập trực tiếp từ `results/t09-validation-seed42/predictions.csv` khớp **100% từng số đếm** trong bản bàn giao, đồng thời kiểm tra bộ đánh giá luật V1 trong `scripts/feature_study.py` khớp `0,00e+00` với toàn bộ `242` ca Cleveland và `614` ca Pima của T09:

| Bộ (n, dương/âm, có luật) | ML @ 0,5 (TP / FP) | ML + luật V1 @ 0,5 (TP / FP) | ML tại mức phát hiện của hệ kết hợp (TP / FP, ngưỡng) |
|---|---:|---:|---:|
| Cleveland (242, 111/131, 112 có luật) | **62 / 38** | **77 / 54** | **77 / 52** (`thr = 0,4399`) |
| Pima (614, 214/400, 197 có luật) | **138 / 62** | **166 / 119** | **170 / 114** (`thr = 0,4286`) |

### 2. So sánh mới chia ba phần ở mục tiêu độ nhạy 75% (Cleveland & Pima)

Mỗi vòng dùng 3 fold để fit tiền xử lý V1 và mô hình ML (`gaussian_nb` cho Cleveland, `knn k=7` cho Pima), 1 fold kế tiếp để chọn ngưỡng riêng cho từng phương án theo `pos_scores_desc[ceil(0,75 × n_pos) − 1]`, và 1 fold còn lại để chấm (`score >= ngưỡng`, nhận toàn bộ trường hợp hòa điểm). Hai phương án dùng **cùng mô hình ML đã fit** trong mỗi vòng.

#### Bảng gộp 5 fold chấm (OOF)

| Bộ (mô hình, ca có luật) | Phương án | TP | FP | FN | TN | Độ nhạy thực đạt | Mức hụt vs 75% | F1 gộp | ROC-AUC gộp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cleveland** (`gaussian_nb`, 112/242 = 46,28%) | ML @ 0,5 | 62 | 42 | 49 | 89 | 55,86% | — | 0,5767 | 0,6546 |
| | ML + luật V1 @ 0,5 | 77 | 56 | 34 | 75 | 69,37% | — | 0,6311 | 0,6735 |
| | **ML mục tiêu 75%** | **82** | 64 | **29** | 67 | **73,87%** | **Hụt 1,13 đpt** | 0,6381 | 0,6546 |
| | **ML + luật V1 mục tiêu 75%** | 81 | **57** | 30 | **74** | 72,97% | **Hụt 2,03 đpt** | **0,6506** | **0,6735** |
| **Pima** (`knn k=7`, 197/614 = 32,08%) | ML @ 0,5 | 128 | 65 | 86 | 335 | 59,81% | — | 0,6290 | 0,8017 |
| | ML + luật V1 @ 0,5 | 159 | 123 | 55 | 277 | 74,30% | — | 0,6411 | 0,7847 |
| | **ML mục tiêu 75%** | 163 | **118** | 51 | **282** | **76,17%** | Đạt (`+1,17` đpt) | **0,6586** | **0,8017** |
| | **ML + luật V1 mục tiêu 75%** | **167** | 140 | **47** | 260 | **78,04%** | Đạt (`+3,04` đpt) | 0,6411 | 0,7847 |

#### Chi tiết từng lượt chọn ngưỡng và chấm (mục tiêu 75%)

| Bộ | Lượt (`chấm` / `chọn ngưỡng`) | Ca có luật | ML: ngưỡng / độ nhạy / TP / FP / FN / TN | ML + luật V1: ngưỡng / độ nhạy / TP / FP / FN / TN |
|---|---|---:|---|---|
| Cleveland | F1 / F2 | 21 | `0,4143` · 81,82% · 18 / 12 / 4 / 15 | `0,6979` · 68,18% · 15 / 7 / 7 / 20 |
| | F2 / F3 | 28 | `0,4218` · 73,91% · 17 / 12 / 6 / 14 | `0,4218` · 78,26% · 18 / 12 / 5 / 14 |
| | F3 / F4 | 23 | `0,3799` · 72,73% · 16 / 14 / 6 / 12 | `0,3799` · 72,73% · 16 / 14 / 6 / 12 |
| | F4 / F5 | 19 | `0,3882` · 72,73% · 16 / 13 / 6 / 13 | `0,4109` · 68,18% · 15 / 11 / 7 / 15 |
| | F5 / F1 | 21 | `0,4453` · 68,18% · 15 / 13 / 7 / 13 | `0,4453` · 77,27% · 17 / 13 / 5 / 13 |
| Pima | F1 / F2 | 32 | `0,2857` · 86,05% · 37 / 26 / 6 / 54 | `0,2857` · 90,70% · 39 / 27 / 4 / 53 |
| | F2 / F3 | 34 | `0,4286` · 69,77% · 30 / 23 / 13 / 57 | `0,4286` · 74,42% · 32 / 26 / 11 / 54 |
| | F3 / F4 | 45 | `0,4286` · 60,47% · 26 / 25 / 17 / 55 | `0,5714` · 67,44% · 29 / 28 / 14 / 52 |
| | F4 / F5 | 41 | `0,4286` · 79,07% · 34 / 23 / 9 / 57 | `0,5714` · 76,74% · 33 / 29 / 10 / 51 |
| | F5 / F1 | 45 | `0,4286` · 85,71% · 36 / 21 / 6 / 59 | `0,5714` · 80,95% · 34 / 30 / 8 / 50 |

**Kết luận RQ3 cho Cleveland và Pima:**
- **Pima:** Cả hai phương án đều **đạt mục tiêu độ nhạy ≥ 75%** (`76,17%` và `78,04%`), nhưng hệ kết hợp luật V1 **không giảm báo động giả** — trái lại làm tăng **+22 báo động giả** (`140` vs `118` FP) trong khi chỉ thêm `4` ca dương (`167` vs `163` TP), kéo `F1` giảm (`0,6586 → 0,6411`) và `ROC-AUC` giảm (`0,8017 → 0,7847`). Ở ngưỡng 0,5, lợi ích độ nhạy của luật V1 thực chất chủ yếu đến từ việc hạ ngưỡng quyết định hiệu dụng, và khi hạ trực tiếp ngưỡng của KNN trên fold độc lập, ML thuần giữ ít báo động giả hơn rõ rệt.
- **Cleveland:** Hệ kết hợp giảm được `7` báo động giả (`57` vs `64` FP) và có `ROC-AUC` (`0,6735` vs `0,6546`) và `F1` (`0,6506` vs `0,6381`) cao hơn ML thuần, nhưng **cả hai đều hụt nhẹ mục tiêu 75%** (ML hụt `1,13` đpt, hệ kết hợp hụt `2,03` đpt do cỡ fold nhỏ ~22 ca dương/fold gây dao động ngưỡng, đặc biệt ở lượt F1/F2 ngưỡng kết hợp nhảy lên `0,6979`) và hệ kết hợp bắt **ít hơn ML 1 ca dương** (`81` vs `82`). Theo đúng tiêu chí nghiêm ngặt đã đặt trước (*bắt ít nhất bằng số ca dương của ML và ít báo động giả hơn ở các mức đạt mục tiêu*), **chưa đủ bằng chứng khẳng định lợi ích rõ về số ca trên Cleveland**.

### 3. Ứng dụng cho mô hình gan ILPD ở mục tiêu độ nhạy 90%

- **Mốc lịch sử T06 (chọn ngưỡng trên toàn bộ điểm OOF cũ):** `293 / 325` ca dương (`90,15%`) và `96 / 131` báo động giả (`thr = 0,5699`, khớp hoàn toàn `results/t06-cv-seed42/predictions.csv`).
- **So sánh mới chia ba phần (fit Logistic và mRMR trên đúng 3 fold, chọn ngưỡng trên 1 fold kế tiếp, chấm trên 1 fold):**

| Phương án trên ILPD (n = 456; 325 dương / 131 âm) | TP | FP | FN | TN | Độ nhạy thực đạt | Mức hụt vs 90% | F1 gộp | ROC-AUC gộp | Điền đủ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hiện tại (`TB, ALB, Age`) @ 0,5 | 313 | 123 | 12 | 8 | 96,31% | — | 0,8226 | 0,6964 | 456/456 |
| mRMR (3 fold) @ 0,5 | 316 | 125 | 9 | 6 | 97,23% | — | 0,8251 | 0,7172 | 456/456 |
| **Hiện tại mục tiêu 90%** | 290 | **101** | 35 | **30** | 89,23% | **Hụt 0,77 đpt** | 0,8101 | 0,6964 | 456/456 |
| **mRMR mục tiêu 90%** | **297** | 103 | **28** | 28 | **91,38%** | Đạt (`+1,38` đpt) | **0,8193** | **0,7172** | 456/456 |

| Lượt (`chấm` / `chọn ngưỡng`) | Bộ biến mRMR (fit 3 fold) | Hiện tại @90%: ngưỡng / độ nhạy / TP / FP | mRMR @90%: ngưỡng / độ nhạy / TP / FP |
|---|---|---|---|
| F1 / F2 | `TB, Age, TP` | `0,5904` · 90,77% · 59 / 19 | `0,6055` · 87,69% · 57 / 18 |
| F2 / F3 | `TB, Age, Alkphos` | `0,5888` · 90,77% · 59 / 21 | `0,6028` · 93,85% · 61 / 19 |
| F3 / F4 | `DB, Age, Alkphos` | `0,6104` · 87,69% · 57 / 15 | `0,5755` · 95,38% · 62 / 18 |
| F4 / F5 | `DB, Age, Gender` | `0,4340` · 98,46% · 64 / 24 | `0,4803` · 87,69% · 57 / 24 |
| F5 / F1 | `TB, Age, Sgpt` | `0,5749` · 78,46% · 51 / 22 | `0,5226` · 92,31% · 60 / 24 |

**Trả lời cho ILPD:** Ở mục tiêu độ nhạy 90% theo chia ba phần, `mrmr_3` đạt độ nhạy thực tế **91,38%** (`297/325`, đạt mục tiêu) so với **89,23%** (`290/325`, hụt `0,77` đpt) của bộ hiện tại, nhưng chênh lệch báo động giả là **`+2` FP** (`103/131` vs `101/131`, đều gần ~78% ca âm bị báo nhầm). Hơn nữa `mrmr_3` chọn **5 bộ biến khác nhau ở cả 5 lượt** nên thiếu ổn định; do đó chưa giải quyết được bài toán báo động giả cao của ILPD (bộ biến ổn định hơn ở RQ2 là `DB, Sgpt, ALB` từ `recon_best_3` cũng chỉ tăng AUC lên `0,7284`).

*Nguồn số liệu RQ3:* `results/feature-study-all-v1/metrics.csv` (`experiment=rq3_rules`, `rq3_ilpd`) · `results/feature-study-all-v1/fold_details.csv` · `results/feature-study-all-v1/metadata.json`.

---

## Tái lập, kiểm thử và phạm vi cần xác nhận độc lập

### Lệnh chạy đã thực thi

Các tệp nguồn gốc được đặt ngoài Git (tại `$MEDICAL_DATA_DIR`) và kiểm SHA-256 khớp tuyệt đối với manifest (`cleveland`: `a74b7efa...`, `pima`: `4eddd5b2...`, `ilpd`: `84feac16...`, `ckd`: `0eeea8d1...`):

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m scripts.feature_study \
  --stage features --dataset pima --data-dir "$MEDICAL_DATA_DIR" \
  --output results/feature-study-pima-v1

OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m scripts.feature_study \
  --stage all --dataset all --data-dir "$MEDICAL_DATA_DIR" \
  --output results/feature-study-all-v1
```

### Bằng chứng kiểm thử

- Lệnh kiểm thử toàn bộ repo trên SQLite tạm:
  ```bash
  MEDICAL_HISTORY_DB="$(mktemp -d)/history.db" .venv/bin/python -B -m unittest discover -s tests -q
  ```
- Kết quả: **124/124 kiểm thử đạt (`OK`)**, gồm **9 bài kiểm thử mới** trong [tests/test_feature_study.py](../../tests/test_feature_study.py):
  - Xác nhận xử lý hòa điểm (`score >= ngưỡng`) và công thức hạng `ceil(target × n_pos)` cho chọn ngưỡng độ nhạy.
  - Xác nhận **bất biến khi đảo nhãn fold chấm** (chứng minh không rò rỉ nhãn/dữ liệu ở chọn biến RQ2, trục PCA RQ1, ngưỡng RQ3 luật và RQ3 ILPD) và chứng minh dòng holdout không bị đọc cú pháp.
  - Xác nhận quy ước `0 → thiếu` cho Pima (trừ `preg=0`), biên luật V1 boolean `membership > 0,5`, khớp `0,00e+00` với toàn bộ dự đoán T09 (`242` ca Cleveland, `614` ca Pima) và tái lập chính xác mốc T09 và T06 ILPD.
  - Xác nhận mỗi ID phát triển có đúng 1 dự đoán ngoài fold cho từng phương án, tập ID trùng khít giữa các phương án và số đếm tính lại từ `predictions.csv` khớp `metrics.csv` trong cả hai thư mục `results/feature-study-pima-v1` và `results/feature-study-all-v1`.

### Phần còn cần dữ liệu độc lập

- Toàn bộ kết quả trong báo cáo này thuộc giai đoạn **nghiên cứu trên tập phát triển** (seed 42). Tập holdout T10 (`results/t10-test-seed42`) **không bị đụng tới** và giữ nguyên cho phiên bản V1 đã công bố.
- Các đề xuất thay đổi biểu mẫu hoặc mô hình (cụ thể: `DB, Sgpt, ALB` cho ILPD; `hemo, sg, htn` cho CKD; kịch bản chuyên khoa `thal, ca, cp` hoặc `age, exang, oldpeak` cho Cleveland; hoặc thay đổi ngưỡng/luật suy luận trong ứng dụng Flask) đều cần **một đợt thu thập/đánh giá độc lập mới** sau khi khóa cấu hình và xác minh đơn vị đo gốc.
