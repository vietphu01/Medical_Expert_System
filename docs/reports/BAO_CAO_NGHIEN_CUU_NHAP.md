# BÁO CÁO NGHIÊN CỨU (BẢN NHÁP TỔNG HỢP)

## HỆ CHUYÊN GIA Y TẾ KẾT HỢP HỌC MÁY TỰ VIẾT: ĐÁNH GIÁ THỰC NGHIỆM, KIỂM ĐỊNH LOGIC SUY LUẬN, BIỂU DIỄN ĐẶC TRƯNG VÀ GIÁ TRỊ CỦA LUẬT CHUYÊN GIA TRÊN BỐN BỘ DỮ LIỆU LÂM SÀNG

> **Trạng thái tài liệu:** Bản nháp tổng hợp đã đối chiếu với hiện vật của chuỗi nghiên cứu (15/11/2026 – 30/11/2026), tổng hợp nhất quán 4 giai đoạn: **(1) Nền tảng & Đánh giá Holdout khóa V1 (`T01–T15`)**, **(2) Kiểm định logic suy luận, Luật mờ liên tục & Phân tích dữ liệu Train-Only**, **(3) Mở rộng sản phẩm V2 & Đối chứng Cleveland A/B (`V2-01..V2-07`)**, và **(4) Nghiên cứu chuyên sâu về Phương sai PCA (`RQ1`), Chọn ba chỉ số gốc (`RQ2`) và Đánh giá giá trị luật tại cùng mục tiêu độ nhạy (`RQ3`)**.
>
> **Cảnh báo phạm vi học thuật:** Hệ thống là công cụ nghiên cứu và học thuật chạy trên nhãn sẵn có của các bộ dữ liệu công khai; **không phải phần mềm chẩn đoán y khoa**. Các điểm số hiển thị là *điểm hỗ trợ lớp dương* chưa được hiệu chỉnh thành xác suất mắc bệnh của từng cá nhân.

| Thông tin hành chính *(Bản nháp — Sinh viên điền khi hoàn thiện bản nộp)* | Nội dung |
|---|---|
| **Tên đề tài** | Xây dựng và đánh giá thực nghiệm Hệ chuyên gia y tế kết hợp Học máy tự viết trên bốn bộ dữ liệu lâm sàng |
| **Sinh viên / Nhóm thực hiện** | `[Điền họ tên thành viên 1, MSSV]` · `[Điền họ tên thành viên 2 (Partner), MSSV]` |
| **Giảng viên hướng dẫn** | `[Điền học hàm/học vị và họ tên GVHD]` |
| **Đơn vị đào tạo** | `[Điền Khoa / Trường — VD: Trường Đại học CNTT và Truyền thông Việt – Hàn (VKU)]` |
| **Học phần liên quan** | Hệ chuyên gia · Học máy · Lập trình Python ứng dụng |
| **Mốc mã nguồn tham chiếu** | Khóa V1: `0f79c31` / `b24a03c` · Hậu V1 & V2: `fd88b9b` · Nghiên cứu đặc trưng & luật: `29/11/2026` |
| **Ngày lập bản nháp** | 30/11/2026 |

---

## TÓM TẮT (ABSTRACT)

### Tóm tắt tiếng Việt

Kết hợp hệ chuyên gia dựa trên luật (Expert System) với các mô hình học máy (Machine Learning) là hướng tiếp cận phổ biến nhằm cân bằng giữa năng lực học từ dữ liệu và tính minh bạch khi giải thích kết luận trong hỗ trợ quyết định y tế. Tuy nhiên, trong điều kiện giao diện tối giản chỉ thu nhận ba chỉ số đầu vào cơ bản cho mỗi nhóm bệnh, ba câu hỏi phương pháp luận then chốt thường ít được kiểm chứng nghiêm ngặt: *(i)* hiệu năng thực tế và hành vi lỗi của các thuật toán học máy tự viết khi chuẩn hóa dữ liệu thật không rò rỉ ra sao; *(ii)* khi ghép luật chuyên gia theo Hệ số chắc chắn (Certainty Factor — CF kiểu MYCIN) vào điểm học máy, phần cải thiện độ nhạy là giá trị bổ sung thực sự hay chủ yếu là hiệu ứng hạ ngưỡng ẩn đi kèm tăng báo động giả; và *(iii)* liệu việc tối ưu biểu diễn đặc trưng không nhãn (PCA và tái tạo tuyến tính) có đồng nhất với khả năng dự đoán nhãn bệnh và khả năng thu thập dữ kiện thực tế trên phiếu khám hay không.

Nghiên cứu này trình bày một chu trình thực nghiệm tái lập trọn vẹn bằng Python 3.12, Flask, SQLite và NumPy thuần trên bốn bộ dữ liệu lâm sàng công khai đã xác minh nguồn bằng mã băm SHA-256: **Cleveland** (tim mạch, $N=303$), **Pima** (tiểu đường, $N=768$), **ILPD** (bệnh gan, $N=570$ sau loại 13 dòng trùng) và **CKD** (bệnh thận mạn, $N=400$). Toàn bộ thực nghiệm áp dụng chia tập holdout phân tầng 80/20 cố định (`seed=42`) kèm 5-fold cross-validation trên tập phát triển, học trung vị điền thiếu và tham số chuẩn hóa hoàn toàn bên trong từng fold huấn luyện.

Ở **Giai đoạn V1 đã khóa** (commit `0f79c31` / `b24a03c`), đánh giá một lần duy nhất trên tập holdout độc lập (`t10-test-seed42`) ghi nhận bốn mô hình được chọn theo F1 kiểm chứng chéo là **Gaussian NB** (Cleveland: F1 `0,5000`, ROC-AUC `0,5335`), **KNN $k=7$** (Pima: F1 `0,4948`, ROC-AUC `0,7480`), **Logistic Regression** (ILPD: F1 `0,8342`, ROC-AUC `0,6330`, nhưng chỉ nhận đúng `5/33` ca âm do lệch lớp `71,3%` dương) và **Decision Tree** (CKD: F1 `0,8913`, ROC-AUC `0,8893`). Việc thêm hệ luật V1 trên holdout giúp giảm số ca bỏ sót (`FN`: `14 → 9` ở Cleveland; `30 → 14` ở Pima) nhưng làm tăng báo động giả (`FP`: `14 → 15` ở Cleveland; `19 → 31` ở Pima). So sánh phép gộp mới (đưa điểm ML vào đúng một lần) với phép gộp cũ (tính lặp điểm ML qua từng luật) ghi nhận điểm thay đổi ở `38/154` ca Pima (trung bình `−0,0120`, lớn nhất `0,0551`) nhưng tạo `0` ca đổi nhãn do mọi luật đích V1 có $\text{CF} \ge 0{,}5$.

Từ phát hiện đó, **Giai đoạn Kiểm định logic & Train-Only (Hậu V1)** — thực hiện nghiêm ngặt trên tập phát triển mà không đụng tập holdout V1 — phát hiện và khắc phục năm nhóm lỗi logic (luật phủ quyết tuyệt đối ML, tính trùng hai luật BMI lồng nhau và trần tuổi 70 trên Pima, nhảy bậc giả mờ tại biên, mâu thuẫn lá hòa trong Decision Tree, và miền nhập huyết áp CKD khóa `[90, 200]` cắt mất `247/320` ca train). Chuyển sang hệ luật mờ liên tục (`base_cf = 0,35`, $\alpha = \min \mu_i > 0$) đã kéo F1 OOF Pima từ `0,6654` lên `0,6840` và giảm `30` dương giả trên tập phát triển. Ở **Giai đoạn V2**, thí nghiệm đối chứng ghép cặp A/B thêm nhịp tim gắng sức tối đa (`thalach`) trên 242 mẫu train Cleveland cải thiện F1 trung bình `+0,0296` (`0,5868 → 0,6164`) nhưng tăng độ lệch chuẩn gần 3 lần (`0,0263 → 0,0768`, thua `−0,0836` ở fold 5) và đòi hỏi nghiệm pháp gắng sức, nên không được đưa vào biểu mẫu phổ thông. Song song, ứng dụng web V2 hoàn thiện với trang kiến thức có nguồn, ba biểu đồ trực quan hóa pandas/Matplotlib, đặt lịch chuyên gia SQLite an toàn đồng thời (`201/409`) và trợ lý hội thoại tiếng Việt dùng chung API.

Cuối cùng, **Nghiên cứu chuyên sâu trên tập phát triển (`RQ1–RQ3`)** làm rõ ba kết luận phản biện quan trọng: *(1)* theo **RQ1**, tăng tỷ lệ phương sai PCA (`50% → 70% → 85% → 95%`) không kéo tăng đơn điệu ROC-AUC — trên Pima bước nhảy lớn nhất nằm ở thành phần phương sai nhỏ `PC7` (`+0,0121`), phù hợp với nhận xét của Jolliffe (1982), còn ILPD đạt đỉnh tại `85%` rồi giảm ở `95%`; *(2)* theo **RQ2**, trên Pima bộ ba `insulin–BMI–tuổi` đứng hạng `1/56` về tái tạo không nhãn (`50,44%` > `49,11%`) nhưng thua `glucose–BMI–tuổi` trên cả `5/5` fold có nhãn (`−0,0837` ROC-AUC) và làm tụt tỷ lệ hồ sơ có đủ ba giá trị thực từ `97,72%` (`600/614`) xuống `51,14%` (`314/614`), khẳng định khuyến nghị giữ nguyên `glucose–BMI–tuổi` cho Pima và đề xuất xác nhận độc lập bộ ba `DB, Sgpt, ALB` trên ILPD. Quy trình chọn bộ ba theo từng fold tăng AUC `0,0234` và có đủ dữ kiện trên `456/456` hồ sơ; *(3)* theo **RQ3**, khi so ở mục tiêu độ nhạy `75%` bằng giao thức chia ba phần (3 fold fit, 1 fold chọn ngưỡng, 1 fold chấm), hệ kết hợp luật V1 trên Pima đạt độ nhạy `78,04%` với `140` FP, còn KNN thuần đạt `76,17%` với `118` FP. Trên Cleveland, cả hai phương án đều hụt mục tiêu `75%`. Toàn bộ mã nguồn và thực nghiệm hiện đạt **124/124 bài kiểm thử tự động**, tạo nền tảng chặt chẽ cho vòng đánh giá độc lập kế tiếp.

**Từ khóa:** Hệ chuyên gia y tế; Học máy tự viết (NumPy); Hệ số chắc chắn (CF); Logic mờ liên tục; PCA; Lựa chọn đặc trưng mRMR; Kiểm soát rò rỉ dữ liệu; Đối chứng tại mục tiêu độ nhạy.

### English Abstract *(Draft)*

Hybridizing rule-based expert systems with machine learning (ML) models is a widely studied strategy for balancing predictive capability and interpretability in clinical decision support. Under a minimalist three-input web form budget per disease, however, three methodological questions require rigorous empirical scrutiny: (i) how from-scratch ML algorithms perform across real clinical datasets under strict zero-leakage preprocessing; (ii) whether MYCIN-style certainty factor (CF) rules provide genuine discrimination gains over ML or primarily act as an implicit threshold shift that inflates false positives; and (iii) whether unsupervised variance-preserving representations (PCA and linear reconstruction) align with supervised diagnostic discrimination and real-world input completeness. We implement a reproducible Flask, SQLite, and pure-NumPy experimental framework evaluated on four SHA-256-verified datasets: Cleveland ($N=303$), Pima ($N=768$), ILPD ($N=570$ deduplicated), and CKD ($N=400$). A pre-locked V1 holdout evaluation (`t10-test-seed42`, seed 42) established baseline performance across all four cohorts and confirmed that V1 rules reduced false negatives while increasing false positives, with zero label changes between double-counting and single-pass ML fusion because every target rule carried $\text{CF} \ge 0.5$. Subsequent strictly development-only audits uncovered and resolved five inference and UI defects—introducing continuous fuzzy rules ($\text{CF}_{\text{base}}=0.35$, $\alpha=\min\mu_i>0$)—and demonstrated via paired 5-fold CV that adding `thalach` to Cleveland improved mean F1 by `+0.0296` while increasing the standard deviation of fold F1 from `0.0263` to `0.0768`. Finally, controlled development-only experiments (`RQ1–RQ3`) showed that higher PCA variance does not monotonically improve ROC-AUC (with Pima gaining most at minor component `PC7`, consistent with Jolliffe, 1982); that retaining `glucose–BMI–age` on Pima outperforms the top unsupervised reconstruction triplet `insulin–BMI–age` by `+0.0837` ROC-AUC across all 5 folds and preserves `97.72%` vs `51.14%` complete-case usability; and that with separate folds for fitting, threshold selection and scoring at a 75% recall target, the Pima V1 hybrid reached 78.04% recall with 140 false positives, while tuned ML alone reached 76.17% recall with 118 false positives. All 124 automated tests passed, including preprocessing, invariance and application tests.

---

## MỤC LỤC

- [Tóm tắt (Abstract)](#tóm-tắt-abstract)
- [Danh mục từ viết tắt và ký hiệu](#danh-mục-từ-viết-tắt-và-ký-hiệu)
- [Chương 1. Mở đầu](#chương-1-mở-đầu)
- [Chương 2. Cơ sở lý thuyết và phương pháp luận](#chương-2-cơ-sở-lý-thuyết-và-phương-pháp-luận)
- [Chương 3. Dữ liệu nghiên cứu và kiến trúc hệ thống](#chương-3-dữ-liệu-nghiên-cứu-và-kiến-trúc-hệ-thống)
- [Chương 4. Thực nghiệm Giai đoạn 1 (V1): Học máy cơ sở, hệ luật và đánh giá Holdout đã khóa](#chương-4-thực-nghiệm-giai-đoạn-1-v1-học-máy-cơ-sở-hệ-luật-và-đánh-giá-holdout-đã-khóa)
- [Chương 5. Kiểm định logic suy luận, phân tích dữ liệu Train-Only và mở rộng V2](#chương-5-kiểm-định-logic-suy-luận-phân-tích-dữ-liệu-train-only-và-mở-rộng-v2)
- [Chương 6. Nghiên cứu chuyên sâu về phương sai PCA (RQ1), chọn ba chỉ số gốc (RQ2) và giá trị của luật tại cùng mục tiêu độ nhạy (RQ3)](#chương-6-nghiên-cứu-chuyên-sâu-về-phương-sai-pca-rq1-chọn-ba-chỉ-số-gốc-rq2-và-giá-trị-của-luật-tại-cùng-mục-tiêu-độ-nhạy-rq3)
- [Chương 7. Hệ thống phần mềm, kịch bản minh họa và kiểm thử tự động](#chương-7-hệ-thống-phần-mềm-kịch-bản-minh-họa-và-kiểm-thử-tự-động)
- [Chương 8. Thảo luận tổng hợp, giới hạn nghiên cứu và đạo đức dữ liệu](#chương-8-thảo-luận-tổng-hợp-giới-hạn-nghiên-cứu-và-đạo-đức-dữ-liệu)
- [Chương 9. Kết luận và hướng phát triển](#chương-9-kết-luận-và-hướng-phát-triển)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)
- [Phụ lục A. Đối chiếu bằng chứng, mã băm SHA-256 và lệnh tái lập](#phụ-lục-a-đối-chiếu-bằng-chứng-mã-băm-sha-256-và-lệnh-tái-lập)
- [Phụ lục B. Checklist chuyển từ Bản nháp sang Bản nộp chính thức](#phụ-lục-b-checklist-chuyển-từ-bản-nháp-sang-bản-nộp-chính-thức)

---

## DANH MỤC TỪ VIẾT TẮT VÀ KÝ HIỆU

| Ký hiệu / Viết tắt | Nghĩa đầy đủ | Vai trò trong nghiên cứu |
|---|---|---|
| **ML** | Machine Learning (Học máy) | Nhánh dự đoán học từ dữ liệu thật bằng 4 thuật toán NumPy tự viết |
| **ES** | Expert System (Hệ chuyên gia) | Nhánh suy luận dùng tập fact mờ và luật IF–THEN có trọng số CF |
| **CF** | Certainty Factor (Hệ số chắc chắn) | Mức hỗ trợ của luật trên thang $[0, 1]$ (mở rộng 2 chiều $[-1, 1]$ ở đề xuất V2) |
| **CV / OOF** | Cross-Validation / Out-Of-Fold | Kiểm chứng chéo 5 fold trên tập phát triển và dự đoán ngoài fold |
| **TP, TN, FP, FN** | True/False Positive & Negative | Bốn ô ma trận nhầm lẫn tại ngưỡng phân lớp cố định (mặc định `0,5`) |
| **F1 / ROC-AUC** | F1-score lớp dương / Area Under ROC | Thước đo phân lớp tại ngưỡng (`2TP/(2TP+FP+FN)`) và thước đo xếp hạng toàn cục |
| **PCA / SVD** | Principal Component Analysis / Singular Value Decomposition | Phân tích thành phần chính cài đặt bằng phân rã giá trị suy biến |
| **mRMR** | Minimum Redundancy Maximum Relevance | Thuật toán chọn đặc trưng có nhãn tối đa hóa liên quan và tối thiểu dư thừa |
| **OGTT** | Oral Glucose Tolerance Test | Nghiệm pháp dung nạp glucose đường uống (cột `plas` 2 giờ của Pima) |
| **CKD / ILPD** | Chronic Kidney Disease / Indian Liver Patient Dataset | Hai bộ dữ liệu UCI cho nhóm bệnh thận mạn (#336) và gan (#225) |
| **SHA-256** | Secure Hash Algorithm 256-bit | Mã băm xác minh toàn vẹn tệp nguồn, mã phương pháp và kết quả thí nghiệm |
| **đpt** | Điểm phần trăm (percentage points) | Chênh lệch tuyệt đối giữa hai tỷ lệ phần trăm |

---

## CHƯƠNG 1. MỞ ĐẦU

### 1.1. Đặt vấn đề và bối cảnh nghiên cứu

Trong các hệ thống hỗ trợ quyết định lâm sàng (*Clinical Decision Support Systems — CDSS*), hai trường phái công nghệ kinh điển bộc lộ những ưu và nhược điểm bổ sung cho nhau. **Hệ chuyên gia dựa trên luật (Rule-Based Expert System)** cho phép mã hóa tường minh tri thức tham chiếu y khoa, truy vết từng bước từ chỉ số đầu vào đến kết luận (*traceability*) và xử lý tự nhiên trạng thái "chưa biết" khi thiếu xét nghiệm; tuy nhiên hệ luật thủ công thường có độ bao phủ hạn chế, cứng nhắc tại ngưỡng cắt và khó nắm bắt tương tác phi tuyến giữa nhiều chỉ số. Ngược lại, **Học máy (Machine Learning — ML)** học trực tiếp ranh giới phân lớp từ dữ liệu quan sát nhưng dễ kém minh bạch, nhạy cảm với mất cân bằng lớp và có thể phát sinh hành vi ngược trực giác ở vùng ngoại lai hoặc thưa mẫu.

Trên thực tế triển khai ứng dụng hỗ trợ sàng lọc cơ bản cho người dùng cuối, hệ thống còn phải đối mặt với một **ràng buộc tương tác thực tế**: người dùng phổ thông thường chỉ có trong tay vài chỉ số cơ bản trên phiếu khám định kỳ (ví dụ tuổi, huyết áp, cholesterol hoặc BMI), thay vì đầy đủ 13–24 xét nghiệm chuyên sâu như điện tâm đồ gắng sức, xạ hình cơ tim hay toàn bộ bảng sinh hóa. Do đó, dự án **Medical Expert System** đặt trọng tâm vào kiến trúc lai ghép ML + Hệ chuyên gia dưới ngân sách tối giản **3 chỉ số đầu vào cho mỗi nhóm bệnh** trên nền tảng gọn nhẹ, tự chủ (Python 3.12, Flask, SQLite và NumPy thuần — không phụ thuộc thư viện ML hộp đen bên ngoài).

Xuất phát từ một nguyên mẫu ban đầu (`94d2643`, 15/11/2026) vốn dùng dữ liệu tổng hợp 300 dòng/bệnh, huấn luyện lại mỗi lần khởi động Flask và xóa sạch bảng lịch sử (`DROP TABLE`), đồ án đã được tái thiết toàn diện thành một công trình nghiên cứu thực nghiệm nghiêm ngặt gồm bốn giai đoạn nối tiếp nhau:

1. **Giai đoạn 1 (V1 · T01–T15, 15–18/11/2026):** Chuyển sang bốn bộ dữ liệu lâm sàng thật, xây dựng pipeline chống rò rỉ, huấn luyện 4 mô hình tự viết + ensemble + baseline, xây dựng hệ luật V1 cùng phép gộp chống lặp điểm ML, khóa toàn bộ cấu hình (`t10_lock.json`) và chạy đánh giá holdout độc lập một lần duy nhất.
2. **Giai đoạn 2 (Kiểm định sâu & Hậu V1, 25–26/11/2026):** Tái cấu trúc mã nguồn sang gói phân tầng một chiều, tự kiểm định và phát hiện năm nhóm lỗi logic suy luận ở bản V1, nâng cấp lên động cơ luật mờ liên tục và thực hiện phân tích dữ liệu chuyên sâu chỉ trên tập train (*Train-Only EDA*).
3. **Giai đoạn 3 (Mở rộng V2, 25–28/11/2026):** Triển khai thí nghiệm đối chứng có kiểm soát A/B trên Cleveland (`+thalach`), trực quan hóa kết quả bằng pandas/Matplotlib và tích hợp website đa luồng gồm kiến thức có nguồn, đặt lịch hẹn SQLite an toàn đồng thời và trợ lý hội thoại tiếng Việt.
4. **Giai đoạn 4 (Nghiên cứu đặc trưng, PCA và luật tại cùng mục tiêu độ nhạy, 28–29/11/2026):** Giải đáp trực diện ba câu hỏi nghiên cứu chuyên sâu (`RQ1`, `RQ2`, `RQ3`) trên tập phát triển về ý nghĩa phương sai PCA, cơ sở chọn ba chỉ số đầu vào tối ưu và giá trị phân biệt thực sự của hệ luật V1 khi đặt ở cùng mục tiêu độ nhạy với ML thuần.

### 1.2. Mục tiêu và hệ thống câu hỏi nghiên cứu

Nghiên cứu theo đuổi mục tiêu xuyên suốt là *đánh giá khách quan, tái lập được và không thiên vị* hiệu quả của hệ thống lai ghép ML–Luật cũng như quyết định lựa chọn đầu vào dưới ngân sách ba đặc trưng. Hệ thống câu hỏi nghiên cứu được tổ chức như sau:

- **Mục tiêu nền V1 (Benchmark & Fusion Ablation):**
  - *Q0a (Hiệu năng ML 3 biến):* Bốn thuật toán ML tự viết bằng NumPy, soft-voting ensemble và baseline lớp phổ biến đạt hiệu năng ra sao trên cùng giao thức 5-fold CV và holdout độc lập của Cleveland, Pima, ILPD và CKD?
  - *Q0b (Tác động luật & phép gộp):* Trên Cleveland và Pima, việc ghép hệ luật MYCIN vào ML thay đổi cấu trúc lỗi (FN vs FP) như thế nào, và sửa lỗi tính lặp điểm ML trong phép gộp (cũ vs mới) tạo khác biệt gì về điểm số và nhãn?
- **Mục tiêu kiểm định logic & mở rộng V2:**
  - *Q0c (Kiểm định logic & mở rộng biến):* Hệ luật V1 và cấu hình form tồn tại những sai sót logic nào? Trên Cleveland, việc bổ sung một chỉ số cận lâm sàng (`thalach`) có cải thiện F1 nhất quán và đủ điều kiện đưa vào biểu mẫu thực tế hay không?
- **Ba câu hỏi nghiên cứu chuyên sâu trên tập phát triển (Giai đoạn 4):**
  - **RQ1 (Phương sai PCA vs khả năng dự đoán):** Khi tăng tỷ lệ phương sai PCA giữ lại qua các mốc `50%`, `70%`, `85%`, `95%` so với dùng đủ biến (`100%`), ROC-AUC của Logistic Regression thay đổi ra sao trên cả bốn bộ bệnh — có tăng đơn điệu theo tỷ lệ phương sai hay phản ánh vai trò của thành phần phương sai nhỏ?
  - **RQ2 (Chọn ba chỉ số gốc cho biểu mẫu):** Với cùng ngân sách 3 ô nhập và cùng mô hình Logistic Regression, so sánh giữa *bộ ba hiện tại*, *bộ ba tối ưu tái tạo không nhãn (`recon_best_3`)* và *bộ ba chọn có nhãn (`mrmr_3`)* (cùng phép đối chứng trực tiếp `glucose` vs `insulin` trên Pima), phương án nào cân bằng tốt nhất giữa khả năng dự đoán (ROC-AUC), tỷ lệ hồ sơ có đủ ba giá trị thực và khả năng thu thập lâm sàng?
  - **RQ3 (Giá trị thực của luật V1 ở cùng mục tiêu độ nhạy):** Khi đặt cùng mục tiêu phát hiện ca dương (`75%` độ nhạy trên Cleveland/Pima bằng giao thức chia 3 phần không rò rỉ), hệ kết hợp ML + luật V1 có thực sự giảm báo động giả so với việc hạ trực tiếp ngưỡng của mô hình ML thuần hay không? Và trên ILPD ở mục tiêu độ nhạy `90%`, chọn biến bằng mRMR có giải quyết được tình trạng báo động giả cao của mô hình gan hay không?

### 1.3. Kỷ luật thực nghiệm và ranh giới hiệu lực kết quả

Một đóng góp cốt lõi về mặt phương pháp luận của đề tài là **kỷ luật chống rò rỉ dữ liệu tuyệt đối** quy định trong [AGENTS.md](../../AGENTS.md) và [SPEC.md](../SPEC.md):

1. **Khóa trước khi mở holdout:** Toàn bộ mã phương pháp (17 tệp), manifest chia tập, artifact huấn luyện CV, luật, CF và ngưỡng `0,5` được ghi mã băm SHA-256 và commit vào [manifests/t10_lock.json](../../manifests/t10_lock.json) (`0f79c31`) *trước* khi chạy lệnh đánh giá holdout `t10-test-seed42` (`3427051`).
2. **Tách bạch nghiêm ngặt hai vùng hiệu lực:**
   - **Vùng 1 — Kết quả holdout V1 đã khóa (`results/t10-test-seed42`):** Chỉ có hiệu lực đối với phiên bản V1 (hóa mờ boolean `μ > 0,5`, 4 luật V1, mô hình T06, đến commit `b24a03c` / `f88e037`).
   - **Vùng 2 — Kết quả phát triển sau V1 (Train-Only / 5-fold CV / OOF):** Toàn bộ cải tiến luật mờ liên tục (`5022057`), Train-Only EDA (`3a80cb9`), đối chứng Cleveland A/B (`v2-cleveland-ab-seed42`), phân tích PCA (`pca-train-seed42`) và nghiên cứu `RQ1–RQ3` (`feature-study-pima-v1`, `feature-study-all-v1`) **tuyệt đối không sử dụng, không đọc và không tinh chỉnh dựa trên tập holdout T10**. Trong `scripts/feature_study.py`, các dòng nguồn được lọc theo `train_ids` *ngay sau kiểm tra SHA-256 toàn tệp và trước khi phân tích giá trị hay nhãn*.
3. **Không che giấu kết quả bất lợi:** Báo cáo trình bày đầy đủ cả những kết quả không đạt kỳ vọng (Cleveland holdout gần mức ngẫu nhiên, ILPD có độ đặc hiệu rất thấp, luật V1 tăng FP tại cùng mục tiêu độ nhạy trên Pima, `thalach` làm tăng độ lệch chuẩn F1 giữa các fold).

### 1.4. Bố cục báo cáo

Phần còn lại của báo cáo được cấu trúc như sau: **Chương 2** hệ thống hóa cơ sở toán học của các thuật toán ML tự viết, hệ luật mờ–CF, PCA/tái tạo, mRMR và giao thức đánh giá. **Chương 3** trình bày hồ sơ xác minh dữ liệu và kiến trúc phần mềm. **Chương 4** báo cáo kết quả thực nghiệm V1 từ CV đến holdout độc lập và phân tích lỗi T12. **Chương 5** phân tích đợt kiểm định logic suy luận Hậu V1, Train-Only EDA và đối chứng Cleveland V2-04. **Chương 6** trình bày kết quả nghiên cứu chuyên sâu `RQ1–RQ3`. **Chương 7** mô tả hệ thống phần mềm hoàn chỉnh, kịch bản demo và kiểm thử tự động. **Chương 8** tổng hợp thảo luận, giới hạn và đạo đức dữ liệu. **Chương 9** kết luận và đề xuất lộ trình xác nhận độc lập V3.

---

## CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP LUẬN

### 2.1. Các thuật toán học máy cài đặt thuần NumPy

Toàn bộ mô hình học máy trong nghiên cứu được cài đặt từ đầu bằng NumPy tại [medical_expert/ml/algorithms.py](../../medical_expert/ml/algorithms.py) và cấu hình thống nhất trong [medical_expert/ml/runtime.py](../../medical_expert/ml/runtime.py), giúp kiểm soát hoàn toàn từng phép toán và loại bỏ hộp đen thư viện. Gọi tập huấn luyện sau chuẩn hóa là $\{(x_i, y_i)\}_{i=1}^{n}$ với $x_i \in \mathbb{R}^m$ và $y_i \in \{0, 1\}$.

1. **Logistic Regression (`LogisticRegressionScratch`):**
   Mô hình ước lượng điểm lớp dương qua hàm sigmoid $\hat{p}(x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}$ (cắt biên $z \in [-500, 500]$ chống tràn số). Tham số $(w, b)$ được khởi tạo bằng $0$ và tối ưu bằng gradient descent trên hàm mất mát Binary Cross-Entropy:
   $$\mathcal{L}(w, b) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \ln(\hat{p}_i + \varepsilon) + (1 - y_i)\ln(1 - \hat{p}_i + \varepsilon)\right], \quad \varepsilon = 10^{-9}$$
   Cấu hình cố định trong toàn nghiên cứu: tốc độ học $\eta = 0{,}1$, $300$ vòng lặp (`epochs=300`).

2. **K-Nearest Neighbors (`KNNScratch`):**
   Với mẫu kiểm tra $x$, tính khoảng cách Euclid $d(x, x_i) = \sqrt{\sum_{j=1}^m (x_j - x_{ij})^2}$ tới toàn bộ tập huấn luyện đã chuẩn hóa, chọn $k=7$ láng giềng gần nhất $\mathcal{N}_k(x)$ và trả tỷ lệ nhãn dương:
   $$\hat{p}(x) = \frac{1}{k}\sum_{i \in \mathcal{N}_k(x)} y_i$$
   *Lưu ý kỹ thuật:* Cài đặt dùng `np.argsort` mặc định (quicksort) và cần lưu trữ ma trận `X_train` đã chuẩn hóa trong artifact `models.json` để phục vụ suy luận.

3. **Gaussian Naive Bayes (`GaussianNBScratch`):**
   Giả định các đặc trưng độc lập có điều kiện theo lớp $c \in \{0, 1\}$ và tuân phân phối chuẩn $\mathcal{N}(\mu_{cj}, \sigma_{cj}^2 + 10^{-9})$. Để tránh triệt tiêu dấu phẩy động (*numerical underflow*) khi nhân nhiều mật độ nhỏ, cài đặt từ mốc T06 tính trực tiếp mật độ trong **không gian logarit**:
   $$\ln P(y=c) + \sum_{j=1}^{m} \left[-\frac{1}{2}\left(\ln(2\pi \tilde{\sigma}_{cj}^2) + \frac{(x_j - \mu_{cj})^2}{\tilde{\sigma}_{cj}^2}\right)\right]$$
   sau đó chuẩn hóa bằng phép trừ giá trị cực đại (*log-sum-exp trick*) để thu điểm lớp dương $\hat{p}(x) \in [0, 1]$.

4. **Decision Tree theo Entropy / ID3 (`DecisionTreeScratch`):**
   Tại mỗi nút, thuật toán duyệt các ngưỡng tách nhị phân $x_j \le t$ (với $t$ là các giá trị quan sát duy nhất trong nút) nhằm tối đa hóa Information Gain dựa trên entropy Shannon $H(S) = -\sum_{c \in \{0, 1\}} p_c \log_2(p_c + 10^{-9})$. Cấu hình khóa: `max_depth=4`, `min_samples_split=5`. Tại nút lá có phân bố đếm $[n_0, n_1]$, điểm hỗ trợ là $\hat{p} = \frac{n_1}{n_0 + n_1}$. *(Lưu ý: Mâu thuẫn nhãn tại lá hòa $n_0 = n_1$ giữa `export_rules()` và `predict()` ở bản V1 đã được phát hiện và sửa thống nhất sang `int(dist[1] >= dist[0])` trong đợt kiểm định 25/11).*

5. **Ensemble Soft Voting & Baseline lớp phổ biến:**
   - *Ensemble Voting:* Trung bình cộng đều điểm dự đoán của cả bốn mô hình đơn: $\hat{p}_{\text{ens}}(x) = \frac{1}{4}\sum_{r=1}^{4}\hat{p}_r(x)$.
   - *Majority Baseline:* Luôn dự đoán lớp chiếm đa số trên tập huấn luyện của từng lượt fit (hòa chọn `0`) với điểm hằng bằng tỷ lệ lớp dương của train hoặc nhãn hằng theo thiết kế thực nghiệm, làm mốc kiểm chứng giá trị thực của mô hình trên dữ liệu lệch lớp.

### 2.2. Logic mờ tuyến tính, Hệ số chắc chắn (CF) và đối chứng phép gộp ML–Luật

#### Hàm liên thuộc và bước chuyển từ hóa mờ boolean (V1) sang mờ liên tục (Hậu V1)

Với một đặc trưng số $x$ trên đoạn chuyển tiếp $[a, b]$ ($a < b$), hàm liên thuộc tăng tuyến tính ([medical_expert/expert/fuzzy.py](../../medical_expert/expert/fuzzy.py)) được định nghĩa:
$$\mu_{[a, b]}(x) = \operatorname{clip}\!\left(\frac{x - a}{b - a},\; 0,\; 1\right)$$
Với tiền đề rời rạc (ví dụ tuổi $\ge 55$), $\mu \in \{0, 1\}$. Khi giá trị đầu vào bị thiếu (`None`/`null`), mức liên thuộc mang trạng thái `null` (*chưa biết*) và mọi luật chứa tiền đề đó sẽ không kích hoạt.

Nghiên cứu triển khai và đối chiếu hai cơ chế suy luận luật:
- **Cơ chế V1 (đã khóa cho `t09`/`t10` và `RQ3`):** Fact boolean đúng khi và chỉ khi $\mu > 0{,}5$ (cắt cứng tại trung điểm đoạn ramp). Luật khớp khi mọi tiền đề đều đúng và đóng góp nguyên giá trị $\text{CF}_{\text{gốc}}$ cố định.
- **Cơ chế Mờ liên tục Hậu V1 (commit `5022057`, tùy chọn T14 trong SPEC):** Bỏ cắt cứng `μ > 0,5`; mức kích hoạt của luật là phép toán min trên các tiền đề $\alpha = \min_k \mu_k$. Luật kích hoạt khi $\alpha > 0$ và đóng góp hệ số chắc chắn hiệu lực:
  $$\text{CF}_{\text{hiệu lực}} = \text{CF}_{\text{gốc}} \times \alpha$$

#### Hai công thức gộp ML–Luật (Phép gộp mới vs Đối chứng cũ)

Xét một đích nhị phân cụ thể; chỉ các luật ánh xạ tường minh tới lớp dương của đích đó mới tham gia gộp điểm (luật phụ vẫn hiển thị trong trace với `used_in_fusion = false`). Gọi $p \in [0, 1]$ là điểm hỗ trợ từ mô hình ML đã chọn, và $c_1, c_2, \dots, c_m \in [0, 1]$ là các $\text{CF}$ hiệu lực của $m$ luật đích cùng kích hoạt. Định nghĩa phép gộp tích lũy kiểu MYCIN cho bằng chứng dương:
$$u \oplus v = u + v(1 - u) = 1 - (1 - u)(1 - v)$$

Ba cấu hình đối chứng trên điểm số tại [medical_expert/expert/fusion.py](../../medical_expert/expert/fusion.py) được định nghĩa như sau:
- **Chỉ luật (Rule-only):** $C_{\text{rule}} = 1 - \prod_{i=1}^{m}(1 - c_i)$ nếu $m \ge 1$; ngược lại trả `null` (bỏ ngỏ).
- **Gộp mới (`combined_new` — đưa ML vào đúng một lần):**
  $$C_{\text{new}} = C_{\text{rule}} \oplus p = C_{\text{rule}} + p(1 - C_{\text{rule}}) = 1 - (1 - p)\prod_{i=1}^{m}(1 - c_i)$$
- **Đối chứng cũ (`combined_old` — tính lặp điểm ML trong từng luật):** Gộp $p$ vào từng luật thành $q_i = c_i \oplus p$, sau đó gộp các $q_i$:
  $$C_{\text{old}} = 1 - \prod_{i=1}^{m}(1 - q_i) = 1 - (1 - p)^m \prod_{i=1}^{m}(1 - c_i)$$

Khi $m = 0$ (không có luật đích khớp), cả hai công thức gộp trả về $p$ để bảo đảm đối chứng công bằng với ML thuần. So sánh biểu thức giải tích phần bù $(1 - C)$ cho thấy:
- Nếu $m \le 1$, hai công thức cho kết quả **đồng nhất tuyệt đối** ($C_{\text{new}} = C_{\text{old}}$).
- Nếu $m \ge 2$ và $0 < p < 1$, vì $(1 - p)^m < (1 - p)$ nên luôn có $C_{\text{old}} > C_{\text{new}}$: công thức cũ đã vô tình **tính lặp bằng chứng ML $m$ lần**. Tuy nhiên, như sẽ chứng minh thực nghiệm ở Chương 4 và 5, ngay cả với $C_{\text{new}}$, nếu các luật chia sẻ tiền đề lồng nhau (như hai luật BMI của Pima V1), tính độc lập bị vi phạm vẫn gây hiện tượng tính trùng bằng chứng (*double counting*), và nếu $\exists c_i \ge 0{,}5$ thì $C_{\text{new}} \ge c_i \ge 0{,}5$ với mọi $p \ge 0$, khiến luật **phủ quyết tuyệt đối** mô hình ML tại ngưỡng $0{,}5$.

### 2.3. Biểu diễn đặc trưng: PCA, tái tạo tuyến tính hạng 3 và mRMR

Để khảo sát công bằng cả biến số lẫn biến phân loại nhiều mức trong nghiên cứu PCA và `RQ1–RQ2` ([scripts/pca_feature_audit.py](../../scripts/pca_feature_audit.py), [scripts/feature_study.py](../../scripts/feature_study.py)), dữ liệu đầu vào trong mỗi fold huấn luyện được tiền xử lý theo chuẩn **cân bằng phương sai theo khối biến gốc**:
1. Chuyển các giá trị sentinel `0` sang thiếu trên Pima (`plas, pres, skin, insu, mass`; giữ `preg = 0` hợp lệ).
2. Điền biến số bằng trung vị và biến phân loại bằng mode học hoàn toàn trên tập huấn luyện của fold.
3. Mã hóa one-hot biến phân loại (ví dụ `cp, restecg, slope, thal` của Cleveland; `sg, al, su` của CKD), trừ trung bình và chia tỷ lệ sao cho **mỗi biến gốc có tổng phương sai bằng 1** trên phần fit, kể cả khi sinh nhiều cột one-hot. Khi đếm ngân sách biểu mẫu, mỗi biến gốc được tính là đúng **1 ô nhập**.

Trên ma trận đã mã hóa $Z_{\text{train}} \in \mathbb{R}^{n_{\text{tr}} \times D}$:
- **PCA bằng SVD (RQ1):** Phân rã $Z_{\text{train}} = U \Sigma V^\top$. Với mỗi mức phương sai mục tiêu $\tau \in \{50\%, 70\%, 85\%, 95\%\}$, chọn số thành phần nhỏ nhất $k$ sao cho $\frac{\sum_{j=1}^k \sigma_j^2}{\sum_{j=1}^D \sigma_j^2} \ge \tau$, rồi chiếu tập validation bằng tâm, tỷ lệ và $k$ trục $V_{:, 1:k}$ đã học. Theo luận điểm kinh điển của **Jolliffe (1982)**, các thành phần chính giữ ít phương sai của $X$ vẫn có thể mang tương quan mạnh với biến đích $y$; do đó tăng $\tau$ không bảo đảm tăng đơn điệu hiệu năng dự đoán.
- **Tái tạo tuyến tính hạng tối đa 3 (`recon_best_3`, RQ2):** Duyệt toàn bộ tổ hợp 3 cột gốc $\binom{p}{3}$ (tổng cộng `2.486` tổ hợp trên 4 bộ: Cleveland 286, Pima 56, ILPD 120, CKD 2.024). Với mỗi bộ ba tạo khối con $Z_S$, dùng hồi quy tuyến tính ràng buộc hạng tối đa 3 để tái tạo toàn bộ ma trận $Z$ và chọn bộ ba tối thiểu hóa tổng sai số bình phương tái tạo trên phần fit của từng fold. Tỷ lệ phương sai tái tạo ngoài fold được tính theo:
  $$R^2_{\text{recon}} = 1 - \frac{\sum \|Z_{\text{val}} - \hat{Z}_{\text{val}}\|_F^2}{\sum \|Z_{\text{val}}\|_F^2}$$
- **Chọn biến có nhãn mRMR (`mrmr_3`, RQ2 & RQ3-ILPD):** Áp dụng thuật toán *Minimum Redundancy Maximum Relevance* của **Peng, Long & Ding (2005)**. Các biến số sau điền thiếu được rời rạc hóa theo các mốc tứ phân vị `25%, 50%, 75%` học riêng trên phần fit của fold (gộp mốc trùng); biến phân loại giữ mức gốc. Thông tin tương hỗ $I(X; Y)$ ước lượng trực tiếp từ bảng tần số đồng thời. Bước 1 chọn $X^* = \arg\max_j I(X_j; y)$; mỗi bước tiếp theo chọn biến tối đa hóa tiêu chuẩn chênh lệch MID:
  $$\max_{X_j \notin S} \left[ I(X_j; y) - \frac{1}{|S|}\sum_{X_s \in S} I(X_j; X_s) \right]$$
  Nếu hòa điểm trong sai số số học, ưu tiên theo thứ tự cột trong schema gốc.

### 2.4. Giao thức chia dữ liệu, chọn ngưỡng không rò rỉ và hệ thước đo

- **Chia tập cố định (Manifest T04–T05):** Tách holdout phân tầng theo nhãn `80% train / 20% test` với `seed = 42`, sau đó chia `80% train` thành `5 fold` phân tầng (`seed = 42`). Danh sách `sample_id` ổn định được đóng băng trong [manifests/t04_split_manifest.json](../../manifests/t04_split_manifest.json) và [manifests/t05_split_manifest.json](../../manifests/t05_split_manifest.json).
- **Chọn mô hình V1:** Dựa trên trung bình F1 lớp dương qua 5 fold CV trên tập train (hòa điểm ưu tiên theo thứ tự `Logistic → KNN → Gaussian NB → Decision Tree → Ensemble`).
- **Giao thức chia 3 phần không rò rỉ cho RQ3 (Matched Sensitivity):** Khắc phục nhược điểm chọn ngưỡng trực tiếp trên bảng OOF, mỗi trong 5 vòng dùng **3 fold** để fit tiền xử lý, chọn biến (nếu có) và mô hình ML; **1 fold kế tiếp** (xoay vòng: chấm fold $k$ thì chọn ngưỡng ở fold $(k \bmod 5) + 1$) để xác định ngưỡng đạt mục tiêu độ nhạy $r^* \in \{0{,}75,\; 0{,}90\}$ bằng cách xếp điểm các ca dương từ cao xuống và lấy phần tử thứ $\lceil r^* \cdot n_{\text{pos}} \rceil$ (đếm từ 1); sau đó áp cố định mô hình và ngưỡng đó lên **1 fold chấm** với quy tắc `score >= ngưỡng` (nhận toàn bộ ca hòa điểm).
- **Hệ thước đo chuẩn hóa ([medical_expert/ml/metrics.py](../../medical_expert/ml/metrics.py)):**
  - $\text{Accuracy} = \frac{TP + TN}{N}$, $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, $\text{F1} = \frac{2TP}{2TP + FP + FN}$.
  - **ROC-AUC** tính trực tiếp trên điểm hỗ trợ liên tục theo xếp hạng cặp âm–dương (cặp hòa điểm tính `0,5`), bao gồm cả điểm hằng của baseline (`0,5000`).
  - **Metric không xác định** (ví dụ Precision khi $TP + FP = 0$) được để trống trong CSV, ghi `null` trong JSON và nêu rõ nguyên nhân trong `metadata.json`.
  - **Tỷ lệ điền đủ (`completeness`, RQ2):** Tỷ lệ hồ sơ trên fold validation có đủ cả 3 giá trị thực *trước bước điền thiếu*.

---

## CHƯƠNG 3. DỮ LIỆU NGHIÊN CỨU VÀ KIẾN TRÚC HỆ THỐNG

### 3.1. Hồ sơ xác minh bốn bộ dữ liệu lâm sàng thật

Tất cả tệp nguồn được lưu ngoài kho Git để tôn trọng điều khoản phân phối và được kiểm tra tính toàn vẹn bằng SHA-256 trước mọi lượt nạp ([T03_DATA_SOURCES.md](../tasks/T03_DATA_SOURCES.md), [T05_DATA_SOURCES.md](../tasks/T05_DATA_SOURCES.md)). Không bộ dữ liệu nào có mã định danh bệnh nhân nên loader kiểm tra trùng theo **toàn bộ cột nguồn đã chuẩn hóa (bao gồm nhãn)**, giữ dòng đầu tiên và không suy diễn hai dòng trùng 3 đặc trưng là cùng một người.

| Bộ dữ liệu & Nguồn | Giấy phép / Điều khoản | 3 đặc trưng mặc định V1 (cột nguồn → khóa) | Tổng gốc → Sau loại trùng | Tập phát triển (`80%` âm / dương) | Holdout (`20%` âm / dương) | Thiếu trên 3 đặc trưng (toàn bộ / trên train) |
|---|---|---|---:|---:|---:|---|
| **Cleveland** · [UCI #45](https://archive.ics.uci.edu/dataset/45/heart+disease) (14 cột, `processed.cleveland.data`) | CC BY 4.0 | `age → age` (năm), `trestbps → bp` (mmHg), `chol → chol` (mg/dL); `num ∈ {1..4} → 1` | 303 → **303** (164 / 139; 45,9% dương) | **242** (131 / 111) | **61** (33 / 28) | `0 / 0 / 0` (toàn bộ); `0 / 0 / 0` (train). Missing chỉ ở `ca` (4) và `thal` (2) |
| **Pima** · [OpenML #37 v1](https://www.openml.org/d/37) (9 cột, `diabetes.arff`) | OpenML `Public`; quyền tái phân phối & đồng thuận gốc *chưa xác minh* | `plas → glucose` (OGTT 2h, *đơn vị chưa xác minh*), `mass → bmi` (kg/m²), `age → age` (năm); `tested_positive → 1` | 768 → **768** (500 / 268; 34,9% dương) | **614** (400 / 214) | **154** (100 / 54) | Toàn bộ: `glucose` 5, `bmi` 11, `age` 0 *(từ sentinel 0)*. Train: `glucose` 4, `bmi` 10, `age` 0 *(ngoài ra `insu` thiếu 299/614)* |
| **ILPD** · [UCI #225](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) (11 cột, CSV không header) | CC BY 4.0 | `TB → bilirubin` (*chưa xác minh đơn vị*), `ALB → albumin` (*chưa xác minh đơn vị*), `Age → age` (năm, `>89` mã thành `90`); `Selector=1 → 1` | 583 → **570** (loại 13 trùng; 164 / 406; **71,2% dương**) | **456** (131 / 325; 71,3% dương) | **114** (33 / 81) | `0 / 0 / 0` trên 3 biến ML (4 ô thiếu nằm ở `A/G Ratio`) |
| **CKD** · [UCI #336](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) (25 cột, `data.csv`) | CC BY 4.0 | `sc → creatinine` (mg/dL), `bp → bp` (mmHg, *chưa xác minh tâm thu/tâm trương*), `age → age` (năm); `ckd → 1` | 400 → **400** (150 / 250; **62,5% dương**) | **320** (120 / 200; 62,5% dương) | **80** (30 / 50) | Toàn bộ: `sc` 17, `bp` 12, `age` 9 (`None` sau làm sạch tab/`?`/`NaN`) |

**Các ghi nhận ngữ nghĩa dữ liệu bắt buộc lưu ý khi diễn giải:**
- **Pima:** Quần thể đặc thù gồm **nữ giới gốc Pima từ 21 tuổi trở lên** gần Phoenix, Arizona (Smith và cộng sự, 1988). Áp dụng quy ước `PimaIndiansDiabetes2` (`mlbench`): số `0` ở `plas, pres, skin, insu, mass` là giá trị thiếu sinh học, còn `preg = 0` hợp lệ. Cột `plas` là glucose huyết tương 2 giờ sau nghiệm pháp dung nạp glucose đường uống (OGTT), nhưng đơn vị cột riêng chưa được tài liệu OpenML xác nhận tường minh; tương tự quyền tái phân phối bản gốc chưa xác minh do ghi chú về đồng thuận của `mlbench`.
- **ILPD và CKD:** Đơn vị nguồn của `TB` và `ALB` trên ILPD không được bảng biến UCI ghi rõ; cột `bp` của CKD ghi `mmHg` nhưng UCI không xác định tâm thu hay tâm trương (bằng chứng phân phối ở Chương 5 gợi ý mạnh đây là huyết áp tâm trương, nhưng chưa được xác minh từ nguồn nên chưa dùng trong luật đích).

### 3.2. Kiến trúc phần mềm phân tầng một chiều

Sau đợt tái cấu trúc (commit `a4bd87f` / `f88e037`), dự án chuyển từ 13 tệp Python nằm phẳng sang gói phân tầng chuẩn hóa với quy ước phụ thuộc một chiều nghiêm ngặt: `web → {expert, ml}`, `ml → data`, `scripts → {data, ml, expert}`, trong khi `data` và `expert` hoàn toàn độc lập với nhau và `legacy/` cô lập hoàn toàn nguyên mẫu cũ (`inference_engine.py`, `knowledge_base.json`).

```mermaid
flowchart TD
    subgraph offline["Luồng Nghiên cứu & Huấn luyện Ngoại tuyến (scripts/)"]
        S1["4 bộ dữ liệu nguồn ngoài Git (kiểm SHA-256)"] --> S2["medical_expert/data/: Loaders + Manifest T04/T05"]
        S2 --> S3["T06 Train CV & Fit toàn Train (results/t06-cv-seed42)"]
        S3 --> S4["T09 Validation Ablation -> Khóa T10 (manifests/t10_lock.json)"]
        S4 --> S5["T10 Holdout Độc lập (V1 đã khóa)"]
        S2 --> S6["Nghiên cứu Train-Only: V2-04 A/B, PCA, Feature Study RQ1-RQ3"]
        S6 --> S7["Biểu đồ pandas/Matplotlib (V2-05 & RQ1)"]
    end

    subgraph web["Ứng dụng Web & Trợ lý Cục bộ (medical_expert/web/)"]
        U1["Form 4 bệnh hoặc Trợ lý hội thoại"] --> U2["POST /api/diagnose: Kiểm tra schema, kiểu, miền, null"]
        U2 --> U3["medical_expert/ml/runtime.py: Điền median & Z-score từ train -> ML"]
        U2 --> U4["medical_expert/expert/: Fact gốc (missing=unknown) -> Luật mờ -> Fusion"]
        U3 --> U5["Trace JSON chuẩn thang 0-1 + Lưu SQLite history"]
        U4 --> U5
        U6["Luồng Đặt lịch Chuyên gia (V2-03/V2-07)"] --> U7["SQLite Transaction UNIQUE slot_id (201/409)"]
    end

    S3 -->|"models.json"| U3
    S7 -->|"PNG + Manifest"| U1
```

Các nhóm mô-đun chính gồm:
- `app.py` (gốc): Điểm vào mỏng gọi `medical_expert/web/app.py`.
- `medical_expert/data/`: `loaders.py`, `ilpd.py`, `ckd.py`, `registry.py`, `pipeline.py` (chia tầng, imputer median, z-score scaler fit chỉ trên train).
- `medical_expert/ml/`: `algorithms.py` (4 mô hình + ensemble + baseline), `runtime.py` (khôi phục `models.json`), `metrics.py`.
- `medical_expert/expert/`: `fuzzy.py`, `rules.py`, `fusion.py` (tạo trace thống nhất).
- `medical_expert/web/`: `app.py` (API chẩn đoán, thống kê, lịch sử, biểu đồ, chuyên gia & lịch hẹn), `diseases.py`, `appointments.py`, `templates/index.html`, `static/{workspace.js, assistant.js, workspace.css, charts/}`.
- `scripts/`: `inspect_datasets.py`, `split_datasets.py`, `train.py`, `validate_ablation.py`, `ablation.py`, `evaluate.py`, `v2_train_summary.py`, `v2_cleveland_ab.py`, `v2_build_charts.py`, `pca_feature_audit.py`, `feature_study.py`.

### 3.3. Thiết kế hệ luật chuyên gia V1 (đã khóa) và phiên bản mờ liên tục Hậu V1

Do đơn vị của `glucose` (Pima), `bilirubin`/`albumin` (ILPD) và kiểu phép đo `bp`/dữ kiện diễn tiến thời gian (CKD theo KDIGO) chưa được xác minh đầy đủ từ nguồn gốc, nghiên cứu **chỉ đặt luật đích trên Cleveland và Pima** bằng các chỉ số đã có đơn vị rõ (`age`, `chol`, `bmi`), giữ ILPD và CKD ở chế độ chỉ dùng ML nhằm tránh bịa ngưỡng không có cơ sở ([T07_RULES.md](../tasks/T07_RULES.md)). Bảng sau đối chiếu hai phiên bản luật trong lịch sử dự án:

| Mã luật | Phiên bản V1 đã khóa (`t10_lock.json`, cắt cứng `μ > 0,5`) | Phiên bản Mờ liên tục Hậu V1 (`rules.py` sau `5022057`, `α = min μ_i > 0`) | Đích & Căn cứ tham chiếu |
|---|---|---|---|
| `CLEV_TARGET_01` | Tuổi $\ge 55$ và `chol` ramp `[180, 220]` (`> 200` mg/dL); $\text{CF} = 0{,}55$ | Tuổi $\ge 55$ và `chol` ramp `[180, 220]`; $\text{CF}_{\text{gốc}} = 0{,}35 \times \alpha$ | Đích `cleveland` · NHLBI, MedlinePlus (tuổi 55 là lựa chọn đồ án vì schema không có giới tính) |
| `CLEV_SECONDARY_01` | `chol` ramp `[180, 220]` (`> 200` mg/dL); $\text{CF} = 0{,}40$ | `chol` ramp `[180, 220]`; $\text{CF}_{\text{gốc}} = 0{,}30 \times \alpha$ | Luật phụ (`target=None`, không gộp điểm) · MedlinePlus |
| `PIMA_TARGET_01` | Tuổi `35–70` và `bmi` ramp `[23, 27]` (`> 25` kg/m²); $\text{CF} = 0{,}50$ | Tuổi $\ge 35$ và `bmi` ramp `[25, 32]`; $\text{CF}_{\text{gốc}} = 0{,}35 \times \alpha$ | Đích `pima` · USPSTF (tiêu chí sàng lọc tiền đái tháo đường/đái tháo đường týp 2) |
| `PIMA_TARGET_02` | Tuổi `35–70` và `bmi` ramp `[28, 32]` (`> 30` kg/m²); $\text{CF} = 0{,}55$ | *Đã gộp vào `PIMA_TARGET_01` để triệt tiêu tính trùng bằng chứng* | Đích `pima` (V1) · CDC (mốc béo phì dùng đối chứng phép gộp cũ–mới) |

---

## CHƯƠNG 4. THỰC NGHIỆM GIAI ĐOẠN 1 (V1): HỌC MÁY CƠ SỞ, HỆ LUẬT VÀ ĐÁNH GIÁ HOLDOUT ĐÃ KHÓA

> **Ranh giới hiệu lực Chương 4:** Toàn bộ số liệu trong chương này thuộc **phiên bản V1 đã khóa** (commit khóa `0f79c31`, khớp 17/17 mã băm tệp phương pháp tại `b24a03c`, hóa mờ boolean `μ > 0,5`, ngưỡng nhãn `≥ 0,5`), đọc trực tiếp từ `results/t06-cv-seed42/metrics.csv`, `results/t09-validation-seed42/metrics.csv` và `results/t10-test-seed42/metrics.csv`. Các số liệu holdout T10 **chỉ có hiệu lực với phiên bản V1 này**.

### 4.1. Huấn luyện và chọn mô hình trên 5-fold CV (`t06-cv-seed42`)

Trên tập phát triển (`80%` mỗi bộ dữ liệu, seed 42), cả bốn mô hình NumPy, Ensemble Voting và Baseline lớp phổ biến được đánh giá trên cùng năm fold. Bảng dưới trình bày đầy đủ F1 lớp dương (trung bình $\pm$ độ lệch chuẩn qua 5 fold), ROC-AUC trung bình, Precision, Recall và ma trận nhầm lẫn gộp ngoài fold (OOF):

| Bộ dữ liệu (`n` train) | Phương án | F1 CV (TB ± SD) | ROC-AUC CV (TB ± SD) | Accuracy | Precision | Recall | OOF TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---|
| **Cleveland** (`242`) | Logistic Regression | 0,5413 ± 0,0507 | 0,6453 ± 0,0434 | 0,6153 | 0,6048 | 0,4949 | 94 / 37 / 56 / 55 |
| | K-Nearest Neighbors (`k=7`) | 0,5228 ± 0,0815 | 0,6015 ± 0,0913 | 0,5741 | 0,5360 | 0,5225 | 81 / 50 / 53 / 58 |
| | **Gaussian NB *(chọn)*** | **0,5868 ± 0,0263** | **0,6620 ± 0,0392** | **0,6404** | **0,6212** | 0,5589 | 93 / 38 / 49 / 62 |
| | Decision Tree (`d=4`) | 0,5752 ± 0,0273 | 0,6044 ± 0,0496 | 0,5742 | 0,5314 | 0,6304 | 69 / 62 / 41 / 70 |
| | Ensemble Voting | 0,5392 ± 0,0690 | 0,6431 ± 0,0536 | 0,5862 | 0,5505 | 0,5312 | 83 / 48 / 52 / 59 |
| | Baseline lớp phổ biến | 0,0000 ± 0,0000 | 0,5000 ± 0,0000 | 0,5413 | — | 0,0000 | 131 / 0 / 111 / 0 |
| **Pima** (`614`) | Logistic Regression | 0,6289 ± 0,0730 | 0,8322 ± 0,0391 | 0,7656 | 0,7094 | 0,5708 | 348 / 52 / 92 / 122 |
| | **KNN `k=7` *(chọn)*** | **0,6655 ± 0,0644** | 0,8116 ± 0,0369 | 0,7753 | 0,6896 | 0,6452 | 338 / 62 / 76 / 138 |
| | Gaussian NB | 0,6328 ± 0,0841 | 0,8331 ± 0,0401 | 0,7656 | 0,7049 | 0,5801 | 346 / 54 / 90 / 124 |
| | Decision Tree (`d=4`) | 0,6552 ± 0,1022 | 0,8230 ± 0,0471 | 0,7591 | 0,6597 | 0,6685 | 323 / 77 / 71 / 143 |
| | Ensemble Voting | 0,6531 ± 0,0783 | **0,8429 ± 0,0417** | **0,7819** | **0,7430** | 0,5893 | 354 / 46 / 88 / 126 |
| | Baseline lớp phổ biến | 0,0000 ± 0,0000 | 0,5000 ± 0,0000 | 0,6515 | — | 0,0000 | 400 / 0 / 214 / 0 |
| **ILPD** (`456`) | **Logistic Regression *(chọn)*** | **0,8199 ± 0,0268** | 0,7050 ± 0,0721 | 0,6995 | 0,7142 | 0,9631 | 6 / 125 / 12 / 313 |
| | KNN (`k=7`) | 0,7933 ± 0,0184 | 0,6294 ± 0,0495 | 0,6732 | 0,7223 | 0,8800 | 21 / 110 / 39 / 286 |
| | Gaussian NB | 0,5134 ± 0,0382 | **0,7232 ± 0,0603** | 0,5242 | **0,9463** | 0,3538 | 124 / 7 / 210 / 115 |
| | Decision Tree (`d=4`) | 0,8000 ± 0,0130 | 0,6713 ± 0,0460 | 0,6841 | 0,7322 | 0,8862 | 24 / 107 / 37 / 288 |
| | Ensemble Voting | 0,7851 ± 0,0346 | 0,6987 ± 0,0533 | 0,6776 | 0,7471 | 0,8277 | 40 / 91 / 56 / 269 |
| | Baseline lớp phổ biến | *0,8323 ± 0,0021* | 0,5000 ± 0,0000 | 0,7127 | 0,7127 | 1,0000 | 0 / 131 / 0 / 325 |
| **CKD** (`320`) | Logistic Regression | 0,7865 ± 0,0318 | 0,8133 ± 0,0364 | 0,7188 | 0,7488 | 0,8300 | 64 / 56 / 34 / 166 |
| | KNN (`k=7`) | 0,8433 ± 0,0397 | 0,8976 ± 0,0253 | 0,8125 | 0,8758 | 0,8150 | 97 / 23 / 37 / 163 |
| | Gaussian NB | 0,8697 ± 0,0187 | 0,9002 ± 0,0312 | 0,8562 | **1,0000** | 0,7700 | 120 / 0 / 46 / 154 |
| | **Decision Tree *(chọn)*** | **0,9352 ± 0,0189** | 0,9344 ± 0,0217 | **0,9219** | 0,9678 | **0,9050** | 114 / 6 / 19 / 181 |
| | Ensemble Voting | 0,9051 ± 0,0293 | **0,9550 ± 0,0144** | 0,8906 | 0,9822 | 0,8400 | 117 / 3 / 32 / 168 |
| | Baseline lớp phổ biến | 0,7692 ± 0,0000 | 0,5000 ± 0,0000 | 0,6250 | 0,6250 | 1,0000 | 0 / 120 / 0 / 200 |

![Hình 4.1: So sánh F1 lớp dương 5-fold CV các mô hình ứng viên và baseline trên Pima V1](../../medical_expert/web/static/charts/v2_pima_v1_model_selection.png)

**Nhận định nổi bật từ CV:**
- Mỗi bộ dữ liệu chọn ra một họ mô hình khác nhau (`Gaussian NB`, `KNN`, `Logistic`, `Decision Tree`), cho thấy không có một thuật toán duy nhất thống trị trên các cấu trúc phân phối lâm sàng khác nhau.
- Trên **Pima**, KNN dẫn đầu F1 tại ngưỡng `0,5` (`0,6655`), dù Ensemble (`0,8429`), Gaussian NB (`0,8331`) và Logistic (`0,8322`) có ROC-AUC xếp hạng cao hơn — đây là dấu hiệu sớm của sự khác biệt giữa năng lực xếp hạng và vị trí ngưỡng phân lớp `0,5`.
- Trên **ILPD**, vì lớp dương chiếm `71,3%` (`325/456`), **Baseline luôn đoán dương đạt F1 `0,8323` cao hơn toàn bộ 5 mô hình ứng viên** (Logistic chọn chỉ đạt `0,8199` và chỉ bắt đúng `6/131` ca âm, tức `125` dương giả). Nếu chỉ nhìn F1 dương mà bỏ qua ma trận nhầm lẫn sẽ dẫn đến đánh giá sai lệch nghiêm trọng.

### 4.2. Đối chứng ML–Luật trên OOF Validation (`t09-validation-seed42`)

Trước khi khóa T10, `scripts/validate_ablation.py` ghép dự đoán ngoài fold (OOF) của mô hình đã chọn với tập luật V1 chạy trên dữ kiện gốc (giữ nguyên `None` là chưa biết). Độ bao phủ luật đích là **112/242 (46,3%)** trên Cleveland (43 âm / 69 dương) và **197/614 (32,1%)** trên Pima (92 âm / 105 dương).

| Bộ & Tập mẫu | Cấu hình | Accuracy | Precision | Recall | F1 gộp OOF | ROC-AUC | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---|
| **Cleveland · Toàn bộ** (`n=242`) | ML (Gaussian NB) | 0,6405 | 0,6200 | 0,5586 | 0,5877 | 0,6575 | 93 / 38 / 49 / 62 |
| | Gộp mới = Gộp cũ | 0,6364 | 0,5878 | 0,6937 | **0,6364** | **0,6748** | 77 / 54 / 34 / 77 |
| **Cleveland · Vùng có luật** (`n=112`) | ML (Gaussian NB) | 0,6250 | 0,6667 | 0,7826 | 0,7200 | 0,5342 | 16 / 27 / 15 / 54 |
| | Chỉ luật / Gộp mới / Gộp cũ | 0,6161 | 0,6161 | 1,0000 | 0,7624 | 0,5000 / 0,5342 | 0 / 43 / 0 / 69 |
| **Pima · Toàn bộ** (`n=614`) | ML (KNN `k=7`) | **0,7752** | **0,6900** | 0,6449 | **0,6667** | **0,8110** | 338 / 62 / 76 / 138 |
| | Gộp mới (`combined_new`) | 0,7280 | 0,5825 | 0,7757 | 0,6653 | 0,7925 | 281 / 119 / 48 / 166 |
| | Đối chứng cũ (`combined_old`) | 0,7280 | 0,5825 | 0,7757 | 0,6653 | 0,7908 | 281 / 119 / 48 / 166 |
| **Pima · Vùng có luật** (`n=197`) | ML (KNN `k=7`) | **0,6802** | **0,6875** | 0,7333 | **0,7097** | 0,7409 | 57 / 35 / 28 / 77 |
| | Chỉ luật / Gộp mới / Gộp cũ | 0,5330 | 0,5330 | 1,0000 | 0,6954 | 0,5875 / 0,7423 / 0,7417 | 0 / 92 / 0 / 105 |

Trên Pima OOF, chênh lệch điểm trung bình `mới − cũ` là `−0,0096` (tối đa `0,0551`) với `0` ca đổi nhãn. Ngay trên tập validation đã lộ rõ hiện tượng đáng chú ý: thêm luật V1 kéo mạnh Recall trên cả hai bộ (`FN` giảm `15` ca Cleveland, `28` ca Pima) nhưng tăng mạnh dương giả (`FP` tăng `16` ca Cleveland, **`+57` ca Pima**: `62 → 119`) và thậm chí làm giảm nhẹ cả Accuracy, F1 lẫn ROC-AUC toàn tập trên Pima.

### 4.3. Kết quả đánh giá Holdout độc lập (`t10-test-seed42`)

Sau khi khóa cấu hình tại commit `0f79c31`, lệnh `scripts.evaluate --run-id t10-test-seed42 --split test` chạy một lần duy nhất, xuất `380` dòng metric (`SHA-256: 283e57b2...`) và `3.314` dòng dự đoán (`SHA-256: 5ba8baa3...`).

#### (a) So sánh mô hình ML đã chọn trên 4 bộ holdout

| Bộ dữ liệu (`N` holdout) | Mô hình đã chọn (từ CV) | Accuracy | Precision | Recall | F1 | ROC-AUC | F1 Baseline | TN / FP / FN / TP | Ghi chú so với ứng viên khác trên holdout |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Cleveland** (`61`) | Gaussian NB | 0,5410 | 0,5000 | 0,5000 | 0,5000 | 0,5335 | 0,0000 | 19 / 14 / 14 / 14 | Xếp hạng gần mức ngẫu nhiên (Tree đạt 0,5846 / AUC 0,6147 nhưng không chọn lại sau khi xem test) |
| **Pima** (`154`) | KNN (`k=7`) | 0,6818 | 0,5581 | 0,4444 | 0,4948 | 0,7480 | 0,0000 | 81 / 19 / 30 / 24 | AUC khá tốt (`0,7480`) nhưng bỏ sót `30/54` ca dương ở ngưỡng `0,5` (Gaussian NB/Ensemble đạt AUC `~0,819`) |
| **ILPD** (`114`) | Logistic Regression | 0,7281 | 0,7358 | 0,9630 | 0,8342 | 0,6330 | 0,8308 | 5 / 28 / 3 / 78 | F1 chỉ nhỉnh hơn baseline `+0,0034`; độ đặc hiệu rất thấp (`5/33 = 15,2%` ca âm đúng) |
| **CKD** (`80`) | Decision Tree | 0,8750 | 0,9762 | 0,8200 | 0,8913 | 0,8893 | 0,7692 | 29 / 1 / 9 / 41 | Vượt baseline `+0,1221` F1; chỉ 1 FP nhưng còn bỏ sót `9/50` ca dương |

#### (b) Ablation ML–Luật và đối chứng gộp cũ–mới trên Holdout Cleveland và Pima

| Bộ (độ bao phủ; âm/dương khi khớp) | Cấu hình | Accuracy | Precision | Recall | F1 | ROC-AUC | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---|
| **Cleveland · Toàn bộ** (`N=61`; luật khớp `27/61 = 44,3%`; `12/15`) | ML (Gaussian NB) | 0,5410 | 0,5000 | 0,5000 | 0,5000 | 0,5335 | 19 / 14 / 14 / 14 |
| | Gộp mới = Gộp cũ | **0,6066** | **0,5588** | **0,6786** | **0,6129** | **0,5422** | 18 / 15 / 9 / 19 |
| **Cleveland · Vùng có luật** (`n=27`) | ML / Chỉ luật / Gộp | 0,4074 → 0,5556 | 0,4762 → 0,5556 | 0,6667 → 1,0000 | 0,5556 → 0,7143 | 0,2778 (ML/gộp), 0,5000 (luật) | ML: 1/11/5/10 · Luật & Gộp: 0/12/0/15 |
| **Pima · Toàn bộ** (`N=154`; luật khớp `50/154 = 32,5%`; `18/32`) | ML (KNN `k=7`) | 0,6818 | 0,5581 | 0,4444 | 0,4948 | 0,7480 | 81 / 19 / 30 / 24 |
| | Gộp mới (`combined_new`) | **0,7078** | **0,5634** | **0,7407** | **0,6400** | **0,7884** | 69 / 31 / 14 / 40 |
| | Đối chứng cũ (`combined_old`) | 0,7078 | 0,5634 | 0,7407 | 0,6400 | 0,7881 | 69 / 31 / 14 / 40 |
| **Pima · Vùng có luật** (`n=50`) | ML / Chỉ luật / Gộp mới | 0,5600 → 0,6400 | 0,7273 → 0,6400 | 0,5000 → 1,0000 | 0,5926 → 0,7805 | 0,6354 / 0,4896 / 0,5825 | ML: 12/6/16/16 · Luật & Gộp: 0/18/0/32 |

![Hình 4.2: Tác động của hệ luật V1 lên số ca bỏ sót (FN) và báo nhầm (FP) trên holdout Pima (N=154)](../../medical_expert/web/static/charts/v2_pima_v1_rule_impact.png)

**Đánh giá tổng hợp kết quả Holdout V1:**
1. **Đánh đổi FN–FP rõ nét:** Trên Cleveland, thêm luật cứu `5` ca bỏ sót (`FN 14 → 9`) và chỉ tăng `1` dương giả (`FP 14 → 15`), nâng F1 `+0,1129`. Trên Pima, thêm luật cứu `16` ca bỏ sót (`FN 30 → 14`) nhưng tạo thêm `12` dương giả (`FP 19 → 31`), nâng F1 `+0,1452`.
2. **Cảnh báo đọc Recall = 1,0 trong vùng bao phủ:** Trong vùng có luật đích khớp, hệ luật V1 luôn dự đoán dương, dẫn tới `12/12` ca âm Cleveland và `18/18` ca âm Pima bị báo dương giả.
3. **Phép gộp cũ vs mới:** Trên Pima, điểm số khác ở `38/154` ca (trung bình `mới − cũ = −0,01205`, tối đa `0,05510`), làm nhích nhẹ thứ hạng ROC-AUC (`0,78806 → 0,78843`), nhưng **số ca đổi nhãn bằng `0`** vì cả `PIMA_TARGET_01` (`0,50`) và `PIMA_TARGET_02` (`0,55`) đều đã đạt ngưỡng `0,5` độc lập.

### 4.4. Phân tích lỗi từng ca theo ID và giải thích hệ số Logistic Regression (`T12`)

Truy xuất từng mẫu từ `results/t10-test-seed42/predictions.csv` (`experiment=ablation`) cho thấy ML sai `28/61` ca Cleveland (`14 FP, 14 FN`) và `49/154` ca Pima (`19 FP, 30 FN`); ML và luật bất đồng ở `6/27` ca bao phủ Cleveland và `28/50` ca bao phủ Pima ([T12_ERROR_ANALYSIS.md](../tasks/T12_ERROR_ANALYSIS.md)).

| ID mẫu trên holdout T10 | Nhãn thật | ML (`nhãn / điểm`) | Luật (`nhãn / điểm`) | Gộp mới (`nhãn / điểm`) | Vai trò minh họa |
|---|---:|---|---|---|---|
| `cleveland:0015` | 0 | `1 (0,851)` | — *(bỏ ngỏ)* | `1 (0,851)` | ML tạo dương giả ngoài vùng bao phủ của luật |
| `cleveland:0013` | 1 | `0 (0,490)` | `1 (0,550)` | `1 (0,771)` | Luật cứu một ca âm giả sát ngưỡng của ML |
| `cleveland:0006` | 0 | `0 (0,430)` | `1 (0,550)` | `1 (0,744)` | Luật phủ quyết ca âm đúng của ML thành dương giả |
| `pima:0016` | 1 | `0 (0,286)` | — *(bỏ ngỏ)* | `0 (0,286)` | ML bỏ sót, luật bỏ ngỏ → ca dương vẫn bị sót |
| `pima:0027` | 1 | `0 (0,429)` | `1 (0,775)` | `1 (0,871)` | Hai luật BMI cùng khớp cứu ca âm giả (gộp cũ là `0,927`) |
| `pima:0077` | 0 | `0 (0,000)` | `1 (0,775)` | `1 (0,775)` | **Bằng chứng phủ quyết tuyệt đối:** ML `0,000` vẫn bị ép thành dương giả `0,775` |

Để bổ sung góc nhìn giải thích toàn cục trên các đặc trưng đã chuẩn hóa ($z$-score), hệ số của Logistic Regression fit trên toàn tập train (`results/t06-cv-seed42/models.json`) được trích xuất như sau:

| Bộ dữ liệu | Hệ số trọng số $w_j$ theo thứ tự đặc trưng (`+1 SD` thay đổi log-odds) | Bias $b$ | Diễn giải định lượng nổi bật |
|---|---|---|---|
| **Cleveland** | `age: +0,4223`, `bp: +0,3411`, `chol: +0,0717` | `-0,1789` | `chol` có trọng số yếu nhất dù lại là biến chính trong luật V1; `bp` mạnh gấp ~4,8 lần `chol` |
| **Pima** | `glucose: +1,1363`, `bmi: +0,5973`, `age: +0,2916` | `-0,8309` | Tăng 1 SD `glucose` làm odds dương nhân $e^{1,1363} \approx \mathbf{3{,}12}$ lần (biến áp đảo nhất) |
| **ILPD** | `bilirubin: +0,9486`, `albumin: -0,2518`, `age: +0,2479` | `+1,0761` | Bias dương rất lớn (`+1,0761`, tương ứng $\sigma(1,0761) = 74,6\%$ ngay tại gốc trung bình) phản ánh lệch lớp |
| **CKD** | `creatinine: +1,5632`, `bp: +0,6797`, `age: +0,3274` | `+0,8039` | `creatinine` là tín hiệu áp đảo (`e^{1,5632} \approx 4,77` lần odds mỗi SD) |

![Hình 4.3: Biểu đồ hệ số Logistic Regression đã chuẩn hóa trên Cleveland và Pima](../tasks/t12_logistic_coefficients.svg)

---

## CHƯƠNG 5. KIỂM ĐỊNH LOGIC SUY LUẬN, PHÂN TÍCH DỮ LIỆU TRAIN-ONLY VÀ MỞ RỘNG V2

> **Ranh giới hiệu lực Chương 5:** Toàn bộ các kiểm định logic, EDA trong [notebooks/eda_and_rule_mining.ipynb](../../notebooks/eda_and_rule_mining.ipynb), luật mờ liên tục (`5022057`) và đối chứng Cleveland V2-04 (`abfd2e8`) được thực hiện **hoàn toàn trên tập phát triển (`train_ids` / 5-fold CV / OOF)**, tuyệt đối không sử dụng holdout T10. Các cải tiến về luật và mô hình cần một giao thức đánh giá độc lập mới trước khi công bố hiệu năng holdout.

### 5.1. Phát hiện và khắc phục năm nhóm lỗi logic suy luận từ bản V1

Quá trình tự phản biện sâu trên mã nguồn và hành vi đầu ra sau mốc V1 đã phơi bày năm khiếm khuyết logic cốt lõi ([GHI_CHU_CAI_TIEN_BAO_CAO.md](GHI_CHU_CAI_TIEN_BAO_CAO.md), [STATUS.md](../STATUS.md)):

1. **Luật phủ quyết tuyệt đối ML (thoái hóa thành phép `OR`):** Vì mọi luật đích V1 có $\text{CF} \ge 0{,}50$ trùng đúng ngưỡng phân lớp, một ca có `ML = 0,0%` (như `pima:0077`) vẫn bị đẩy thẳng lên $\ge 50\%$ và gán nhãn dương. *Khắc phục:* Giảm `base_cf = 0,35` (`< 0,5`) cho `CLEV_TARGET_01` và `PIMA_TARGET_01` (`0,30` cho luật phụ); luật lúc này chỉ cộng hưởng nâng các ca sát ngưỡng ($p \ge \frac{0,5 - 0,35}{1 - 0,35} \approx 23{,}1\%$) thay vì phủ quyết ca ML rất thấp.
2. **Tính trùng bằng chứng & cắt trần 70 tuổi trên Pima:** Hai luật `PIMA_TARGET_01` (`BMI > 25`) và `PIMA_TARGET_02` (`BMI > 30`) lồng nhau luôn đồng kích hoạt khi `BMI > 30`, đẩy $C_{\text{rule}} = 0{,}775$, trong khi điều kiện `age 35–70` khiến người `71–85` tuổi đột ngột mất toàn bộ hỗ trợ luật. *Khắc phục:* Gộp thành một luật mờ liên tục duy nhất `bmi_elevated` trên `[25, 32]` và mở rộng `age_at_least_35`.
3. **Hiệu ứng "giả mờ" nhảy bậc tại biên:** Do V1 cắt cứng `μ > 0,5` và không nhân $\mu$ vào CF, trên Cleveland (`age=60, bp=135`), tăng `chol` đúng `1 mg/dL` từ `200` lên `201` làm điểm nhảy vọt `+27,8` đpt (`49,6% âm → 77,4% dương`). *Khắc phục:* Chuyển sang mờ liên tục ($\alpha = \min \mu_i > 0$, $\text{CF} = \text{base\_cf} \times \alpha$), xóa hàm chết `compute_fuzzy_facts()`, bổ sung kiểm tra `low < high`.
4. **Bất nhất nhãn ở lá hòa Decision Tree:** `DecisionTreeScratch._build()` gán `leaf['class'] = np.argmax(dist)` (`0` khi hòa `[1, 1]` ở cây Pima) trong khi `predict()` so `d[1]/total >= 0,5` trả `1`. *Khắc phục:* Đồng bộ `int(dist[1] >= dist[0])` giữa `export_rules()` và `predict()`.
5. **Lệch pha Backend – Form – SQLite – UI:** Form CKD trước đây khóa `bp ∈ [90, 200]` trong khi trung vị train là `80 mmHg` (`247/320` ca train `< 90`), khiến quét lưới `3.360` điểm hợp lệ trên form CKD trả **100% nhãn dương**; `risk_level` trong SQLite dùng ngưỡng `0,4/0,7` trên `ml_prob` lệch với điểm kết hợp; form bỏ trống toàn bộ (`all null`) vẫn trả dương ở 3/4 bệnh không kèm cảnh báo riêng; và JS từng hardcode lại điều kiện luật. *Khắc phục:* Mở miền `ckd.bp` về `[50, 200]` (mặc định `80`), đồng bộ `risk_level` theo `combined_score` (`0,5 / 0,7`), trả `fact_specs`/`target_rules` từ `/api/diseases`, trả `ignored_extra_facts` minh bạch và hiển thị cảnh báo rõ khi chưa nhập chỉ số nào.

| Ca kiểm chứng hành vi | Trước khi sửa (V1 boolean) | Sau khi sửa (Mờ liên tục `5022057`) | Ý nghĩa cải tiến |
|---|---|---|---|
| Cleveland `age=60, bp=135, chol=200 → 201` | `49,6% (âm)` → `77,4% (dương)` (`+27,8 đpt`) | `58,4%` → `59,0%` (`+0,6 đpt`) | Xóa bỏ bước nhảy đột ngột tại biên mờ |
| Pima Ca 5: `glucose=90, age=45, bmi=26,0` | `ML 14,3%` + `luật 50,0%` → **`57,1% (dương)`** | `ML 14,3%` + `luật 5,0%` (`μ=1/7`) → **`18,6% (âm)`** | CF thấp giữ kết quả dưới ngưỡng `0,5` |
| Pima `glucose=75, age=40, bmi=25,1` | `ML 0,0%` → `50,0% (dương)` | `ML 0,0%` + `luật 0,5%` → `0,5% (âm)` | Hết lỗi phủ quyết tuyệt đối khi `ML = 0%` |
| Pima `glucose=80, age=45, bmi=31,0` | `ML 14,3%` + 2 luật `77,5%` → `80,7% (cao)` | `ML 14,3%` + 1 luật `30,0%` → `40,0% (âm)` | Hết lỗi tính trùng 2 luật BMI lồng nhau |
| Pima `glucose=130, age=75, bmi=33,0` | `ML 28,6%`, không khớp luật (trần 70) | `ML 28,6%`, luật `35,0%` → `53,6% (dương)` | Bao phủ người cao tuổi và cộng hưởng đúng ca sát ngưỡng |
| CKD `creatinine=0,5, bp=80, age=30` | Bị form từ chối (`bp < 90`) | Hợp lệ → `0,0% (âm)` (mặc định `1,2/80/45` → `15,2%`) | Khôi phục vùng âm tính trên form CKD |

### 5.2. Phân tích dữ liệu Train-Only (EDA) và đánh giá hướng luật mờ 2 chiều

Phân tích phân phối trên tập train ([notebooks/eda_and_rule_mining.ipynb](../../notebooks/eda_and_rule_mining.ipynb), dựng lại ma trận train từ `models.json` kết hợp dự đoán OOF `t06-cv-seed42`) chỉ ra bốn phát hiện cơ học quan trọng về dữ liệu và mô hình:

1. **Hành vi phi đơn điệu (ngược trực giác y khoa) của Gaussian NB trên Cleveland:** Vì phương sai mẫu giữa hai lớp chênh nhau, đường cong log-tỷ số mật độ có dạng bậc hai không đơn điệu ở vùng đuôi:
   - Trên `age` ($\text{var}_0 = 1{,}110 > \text{var}_1 = 0{,}739$): giữ `bp=130, chol=240`, xác suất đạt `53,8%` ở tuổi 65 nhưng tụt xuống `47,5%` ở tuổi 75 và **`28,5%` ở tuổi 85**.
   - Trên `chol` ($\text{var}_0 = 1{,}062 > \text{var}_1 = 0{,}904$, chịu ảnh hưởng ngoại lai lớp âm tới `564 mg/dL`): giữ `age=60, bp=135`, điểm ở `chol=320` là `59,2%` nhưng lên `chol=400` tụt về **`54,3%`**. Ngoài ra, khoảng `chol ∈ (200, 220]` trên train chỉ có `32%` dương ($n=41$), thấp hơn cả nền `45,9%`, trong khi `bp` tăng đơn điệu (`AUC = 0,607`, `bp > 150` đạt `72%`).
   - Trên `bp` ($\text{var}_1 = 1{,}183 > \text{var}_0 = 0{,}760$): tạo đáy hình chữ U (`bp=110 → 41,8%`, hạ xuống `bp=90` lại tăng ngược lên **`52,6%`**).
2. **Lệch mốc quần thể và gốc dương giả trên Pima:** `glucose` có AUC đơn biến `0,805` (vượt xa `bmi` và `age`, cùng `0,680`). Khoảng `BMI ∈ (25, 28]` chỉ có `20%` dương (thấp hơn nền `34,9%`), rủi ro chỉ tăng rõ từ `BMI ≥ 30` (`46%`) và `age ≥ 30` (`52%`). Nhóm `glucose ≤ 100 & age ≥ 35 & bmi > 25` chỉ có `14,7%` dương (`5/34`), giải thích nguồn gốc FP khi luật bỏ qua `glucose`.
3. **Nén z-score và vùng bảo vệ trên ILPD:** `bilirubin` lệch phải cực mạnh (`median = 1,0`, `max = 75,0`), khiến chuẩn hóa tuyến tính nén vùng bình thường rất sát nhau; kết hợp nền `71,3%` dương làm Logistic đạt `bias = +1,076` và báo dương giả `125/131` ca âm. Vùng bảo vệ `bilirubin ≤ 1,2 & albumin ≥ 3,5 & age ≤ 30` giảm tỷ lệ dương xuống `40,0%` (`16/40`).
4. **Quy tắc sắc và lá overfit 1 mẫu trên CKD:** Trên train, `creatinine > 1,3 mg/dL` đạt `100%` dương (`152/152`) và `bp > 80 mmHg` đạt `100%` dương (`73/73`), trong khi cả `120` ca âm có `bp ∈ [60, 80]` làm tròn hàng chục (kiểu phép đo `bp` vẫn cần xác minh từ tài liệu nguồn). Tuy nhiên cây quyết định `max_depth=4` thiếu `min_samples_leaf` đã tạo một lá overfit 1 mẫu `[1, 0]` ở dải `1,2 < sc ≤ 1,3 & age > 71`, khiến ca `sc=1,25, bp=200, age=75` trả `0,0%`. Ngoài ra, thống kê đối chứng cho thấy một số trường trên form hiện hẹp hơn phân phối thực tế trên train (ví dụ `ilpd.bilirubin` `[0,3; 10]` nằm ngoài `42/456` mẫu ~`9,2%`, `ilpd.albumin` `[2; 6]` ngoài `27/456` mẫu ~`5,9%`, `ckd.creatinine` `[0,4; 10]` ngoài `20/320` mẫu).

Bảng đối chứng thăm dò 5-fold CV (OOF trên ma trận train của notebook EDA) minh họa tác động của luật mờ liên tục hiện hành và hướng mở rộng luật 2 chiều (`CF ∈ [-1, 1]`):

| Bộ dữ liệu (`n`) | Phương án trên 5-fold CV (EDA OOF) | F1 ($\pm$ SD) | Accuracy | Precision | Recall | ROC-AUC | FP / FN / TN |
|---|---|---:|---:|---:|---:|---:|---|
| **Pima** (`614`) | ML thuần (KNN `k=7`) | 0,6655 ± 0,0644 | 0,775 | 0,690 | 0,645 | 0,812 | 62 / 76 / 338 |
| | Luật V1 cũ *(lồng BMI, cắt cứng)*\* | 0,6654 ± 0,0567 | 0,726 | 0,586 | 0,776 | 0,795 | 120 / 48 / 280 |
| | **Luật mờ liên tục hiện hành (`5022057`)** | **0,6840 ± 0,0452** | 0,762 | 0,639 | 0,739 | 0,814 | **90** / 56 / 310 |
| | Đề xuất V2: Luật 2 chiều *(không glucose)* | 0,6927 ± 0,0378 | 0,770 | 0,650 | 0,743 | 0,816 | 86 / 55 / 314 |
| | Đề xuất V2: Luật 2 chiều *(có glucose)* | **0,7020 ± 0,0662** | **0,777** | 0,660 | 0,753 | **0,830** | **84** / 53 / 316 |
| **Cleveland** (`242`) | ML thuần (Gaussian NB) | 0,5868 ± 0,0263 | 0,640 | 0,621 | 0,559 | 0,662 | 38 / 49 / 93 |
| | Luật V1 cũ | 0,6355 ± 0,0503 | 0,636 | 0,588 | 0,693 | 0,682 | 54 / 34 / 77 |
| | **Luật mờ liên tục hiện hành (`5022057`)** | **0,6382 ± 0,0515** | 0,640 | 0,592 | 0,693 | 0,678 | 53 / 34 / 78 |
| | Đề xuất V2: Luật 2 chiều (`+bp`, dời `chol`) | 0,6342 ± 0,0419 | **0,653** | **0,614** | 0,657 | 0,680 | **46** / 38 / 85 |
| **ILPD** (`456`) | ML thuần (Logistic) → Đề xuất V2 2 chiều | 0,8199 → 0,8185 | 0,699 → **0,708** | 0,714 → **0,735** | 0,963 → 0,923 | 0,705 → **0,719** | FP `125 → 108`, TN **`6 → 23`** |
| **CKD** (`320`) | ML thuần (Tree) → Đề xuất V2 `sc + bp` | 0,9352 → 0,9352 | 0,922 → 0,922 | 0,968 → 0,968 | 0,905 → 0,905 | 0,934 → **0,937** | 6 / 19 / 114 |

*\*Ghi chú đối chiếu minh bạch:* Trên Pima V1 cũ, bảng EDA ghi `FP = 120` (chênh `1` ca so với `119` ở T09 chính thức) vì notebook dựng lại tập train từ ma trận `X_train` đã điền trung vị `BMI` trong artifact KNN (làm 1 ca thiếu BMI nhận trung vị `32,0` và khớp luật BMI), trong khi T09 và ứng dụng thật giữ nguyên giá trị thiếu là `unknown`. Kết luận định tính không đổi: riêng việc chuyển sang mờ liên tục và hạ CF đã giảm mạnh dương giả và nâng F1 Pima lên `0,6840`.

### 5.3. Thực nghiệm đối chứng có kiểm soát A/B trên Cleveland (`V2-04`)

Nhằm kiểm tra có kiểm soát liệu việc mở rộng biểu mẫu Cleveland từ 3 biến sang 4 biến bằng cách thêm `thalach` (nhịp tim tối đa đạt được trong nghiệm pháp gắng sức) có đáng triển khai hay không, `scripts/v2_cleveland_ab.py` chạy ghép cặp trên đúng `242` ID train Cleveland, cùng 5 fold manifest T04 (`seed=42`) và cùng Gaussian NB (`results/v2-cleveland-ab-seed42`, `484` dòng OOF; [v2_cleveland_ab_summary.json](../v2/artifacts/v2_cleveland_ab_summary.json)).

| Fold (`n_val`) | F1 · A (`3 biến`) | F1 · B (`+thalach`) | $\Delta\text{F1}$ (`B − A`) | Recall A → B | ROC-AUC A → B | FP A → B | FN A → B | Thắng (F1) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Fold 1 (`49`) | 0,6364 | 0,7111 | `+0,0747` | 0,6364 → 0,7273 | 0,7239 → 0,8215 | 8 → 7 | 8 → 6 | B |
| Fold 2 (`49`) | 0,5714 | 0,6512 | `+0,0797` | 0,5217 → 0,6087 | 0,6823 → 0,7241 | 7 → 6 | 11 → 9 | B |
| Fold 3 (`48`) | 0,5909 | 0,6531 | `+0,0622` | 0,5909 → 0,7273 | 0,6591 → 0,7430 | 9 → 11 | 9 → 6 | B |
| Fold 4 (`48`) | 0,5641 | 0,5789 | `+0,0148` | 0,5000 → 0,5000 | 0,6346 → 0,6941 | 6 → 5 | 11 → 11 | B |
| Fold 5 (`48`) | 0,5714 | 0,4878 | **`−0,0836`** | 0,5455 → 0,4545 | 0,6101 → 0,6434 | 8 → 9 | 10 → 12 | **A** |
| **TB 5 fold ± SD** | **0,5868 ± 0,0263** | **0,6164 ± 0,0768** | **`+0,0296 ± 0,0611`** | 0,5589 → 0,6036 | 0,6620 → **0,7252** | *(gộp)* **38 → 38** | *(gộp)* **49 → 44** | **4W / 1L** |

![Hình 5.1: Đối chứng ghép cặp A (3 đặc trưng) vs B (+thalach) qua 5 fold train Cleveland](../../medical_expert/web/static/charts/v2_cleveland_v2_ab_folds.png)

Mốc đối chứng A khớp tuyệt đối T06 (`max_abs_diff = 0,0`). Dù cấu hình B cải thiện ROC-AUC trên cả `5/5` fold (`+0,0632` trung bình), tăng F1 trung bình `+0,0296` và giảm `5` ca bỏ sót (`49 → 44`) mà không tăng FP (`38 → 38`), **kết luận nghiên cứu là chưa đưa B vào luồng suy luận website** vì ba lý do: *(i)* tại ngưỡng quyết định cố định `0,5`, độ lệch chuẩn F1 tăng gần 3 lần (`0,0263 → 0,0768`) và đảo chiều mạnh ở fold 5 (`−0,0836`); *(ii)* `thalach` yêu cầu kết quả nghiệm pháp gắng sức không có trên phiếu khám thường quy; và *(iii)* kết quả mới dừng ở đánh giá phát triển train/CV.

---

## CHƯƠNG 6. NGHIÊN CỨU CHUYÊN SÂU VỀ PHƯƠNG SAI PCA (RQ1), CHỌN BA CHỈ SỐ GỐC (RQ2) VÀ GIÁ TRỊ CỦA LUẬT TẠI CÙNG MỤC TIÊU ĐỘ NHẠY (RQ3)

> **Kỷ luật dữ liệu Chương 6:** Toàn bộ thí nghiệm trong chương (`results/pca-train-seed42`, `results/feature-study-pima-v1`, `results/feature-study-all-v1`) chỉ sử dụng tập phát triển (`242`, `614`, `456`, `320` ID cho Cleveland, Pima, ILPD, CKD theo manifest T04/T05, `seed=42`). Mã chạy [scripts/feature_study.py](../../scripts/feature_study.py) lọc `train_ids` ngay sau kiểm tra SHA-256 toàn tệp và được kiểm thử bất biến khi đảo nhãn fold chấm ([tests/test_feature_study.py](../../tests/test_feature_study.py)). Tập holdout T10 hoàn toàn không bị chạm tới.

### 6.1. Khảo sát thăm dò không nhãn: Ba đặc trưng hiện tại đại diện bao nhiêu cho dữ liệu gốc?

**Các biến đóng góp vào ba thành phần chính**

Khi khớp PCA trên toàn tập phát triển, nhóm xếp các biến gốc bằng tổng bình phương hệ số trên PC1–PC3, có trọng số theo phương sai của từng thành phần. Bảng dưới đối chiếu ba biến có đóng góp cao nhất với ba đầu vào của ứng dụng. [Cách tính](PCA_BA_DAC_TRUNG.md#ba-thành-phần-chính-và-các-biến-đóng-góp-nhiều-nhất) · `results/pca-train-seed42/summary.json`

| Bộ dữ liệu | Ba biến đóng góp nhiều nhất vào PC1–PC3 | Ba biến ứng dụng đang dùng | Số biến trùng |
|---|---|---|---|
| **Cleveland** | `sex`, `fbs`, `thalach` | `age`, `trestbps`, `chol` | `0/3` |
| **Pima** | `mass`, `age`, `preg` | `plas`, `mass`, `age` | `2/3` · BMI và tuổi |
| **ILPD** | `Sgpt`, `Sgot`, `ALB` | `TB`, `ALB`, `Age` | `1/3` · albumin |
| **CKD** | `pcv`, `hemo`, `dm` | `sc`, `bp`, `age` | `0/3` |

**Khả năng tái tạo từ ba cột gốc**

Mỗi thành phần chính có thể nhận đóng góp từ nhiều biến. Để đánh giá trực tiếp giới hạn ba ô nhập, thí nghiệm tiếp theo dùng hồi quy tuyến tính hạng tối đa 3 để tái tạo toàn bộ đầu vào từ từng bộ ba biến gốc. Tổng cộng `2.486` tổ hợp được khảo sát trên năm fold phát triển. Ví dụ, ba biến đóng góp nhiều nhất của ILPD (`Sgpt`, `Sgot`, `ALB`) tái tạo được `43,94%` ngoài fold. Bộ ba `DB`, `Sgot`, `ALB` đạt `58,10%` theo cùng cách tính. `results/pca-train-seed42/triplets.csv`

| Bộ dữ liệu (`n` dev / cột gốc → chiều mã hóa) | Phương sai 3 PC đầu (fit toàn dev) | Tái tạo OOF nếu PCA đọc đủ biến (3 tọa độ) | Bộ ba hiện tại → Tái tạo OOF (Hạng) | Bộ ba tái tạo OOF đứng đầu → Tỷ lệ |
|---|---:|---:|---|---|
| **Tim · Cleveland** (`242` / `13 → 25`) | 43,57% | 40,18% | `age, trestbps, chol` → **25,48%** (`222/286`) | `age, sex, oldpeak` → **30,65%** |
| **Tiểu đường · Pima** (`614` / `8 → 8`) | 61,65% | 60,70% | `plas, mass, age` → **49,11%** (`3/56`) | `insu, mass, age` → **50,44%** |
| **Gan · ILPD** (`456` / `10 → 11`) | 62,43% | 62,36% | `TB, ALB, Age` → **47,34%** (`42/120`) | `DB, Sgot, ALB` → **58,10%** |
| **Thận · CKD** (`320` / `24 → 48`) | 41,63% | 36,32% | `sc, bp, age` → **18,22%** (`1.767/2.024`) | `sod, pot, pcv` → **29,01%** *(nhạy cách gộp fold)* |

Kết quả thăm dò đặt ra một nghịch lý nghiên cứu sắc nét ngay trên **Pima**: bộ ba `insu, mass, age` đứng hạng `1/56` về tái tạo phương sai đầu vào (`50,44%` nhỉnh hơn `49,11%` của `plas, mass, age`), nhưng điểm tái tạo được tính trên ma trận *sau khi điền trung vị* trong khi `insulin` bị thiếu tới **299/614 (48,7%)** ca phát triển (so với chỉ `4/614` ca thiếu `glucose`). Nghịch lý này trực tiếp thúc đẩy hai thí nghiệm có nhãn `RQ1` và `RQ2`.

### 6.2. RQ1 — Quan hệ giữa tỷ lệ phương sai PCA và khả năng dự đoán

Với cùng `LogisticRegressionScratch` (`lr=0,1`, `epochs=300`) và chuẩn hóa khối biến gốc học trong từng fold, Hình 6.1 và bảng dưới tổng hợp ROC-AUC trung bình qua 5 fold khi giữ lần lượt `50%`, `70%`, `85%`, `95%` phương sai PCA so với dùng đủ biến (`100%`):

![Hình 6.1: ROC-AUC của Logistic Regression theo mức phương sai PCA so với đường mốc đủ biến trên bốn bộ dữ liệu](feature_study_pca_roc_auc.png)

| Bộ (`cột → chiều`) | Mốc phương sai | Số PC `k` (5 fold) | Phương sai thực đạt (min–max) | ROC-AUC TB ± SD | $\Delta\text{AUC}$ vs Đủ biến (TB · 5 fold) |
|---|---|---|---:|---:|---|
| **Cleveland** (`13 → 25`) | PCA 50% | `4, 4, 4, 4, 4` | 50,26% – 52,83% | 0,9086 ± 0,0395 | `−0,0019` (`+0,0067, −0,0251, +0,0087, −0,0017, +0,0017`) |
| | PCA 70% | `7, 7, 7, 7, 7` | 71,54% – 72,40% | 0,9082 ± 0,0360 | `−0,0024` (`+0,0101, −0,0184, −0,0017, −0,0105, +0,0087`) |
| | PCA 85% | `10, 10, 10, 10, 10` | 85,88% – 86,84% | 0,9081 ± 0,0290 | `−0,0024` (`−0,0017, −0,0033, −0,0087, +0,0017, +0,0000`) |
| | PCA 95% | `14, 13, 14, 14, 14` | 95,12% – 96,99% | 0,9054 ± 0,0313 | `−0,0052` (`−0,0034, −0,0033, −0,0070, −0,0035, −0,0087`) |
| | **Đủ biến** | `25` | 100,00% | **0,9105 ± 0,0308** | Mốc (`0,0000`) |
| **Pima** (`8 → 8`) | PCA 50% | `3, 3, 3, 3, 3` | 60,55% – 62,65% | 0,8205 ± 0,0448 | `−0,0186` (`−0,0218, −0,0346, +0,0180, −0,0244, −0,0304`) |
| | PCA 70% | `4, 4, 4, 4, 4` | 72,15% – 73,33% | 0,8194 ± 0,0464 | `−0,0197` (`−0,0195, −0,0378, +0,0108, −0,0230, −0,0292`) |
| | PCA 85% | `6, 6, 6, 6, 6` | 89,04% – 89,87% | 0,8288 ± 0,0473 | `−0,0103` (`−0,0169, −0,0241, +0,0128, −0,0169, −0,0065`) |
| | **PCA 95%** | `7, 7, 7, 7, 7` | 95,05% – 95,38% | **0,8409 ± 0,0451** | **`+0,0017`** (`−0,0015, +0,0020, +0,0047, −0,0003, +0,0036`) |
| | Đủ biến | `8` | 100,00% | 0,8392 ± 0,0456 | Mốc (`0,0000`) |
| **ILPD** (`10 → 11`) | PCA 50% | `3, 3, 3, 3, 3` | 61,75% – 63,16% | 0,7306 ± 0,0552 | `−0,0069` (`−0,0217, +0,0006, −0,0373, +0,0183, +0,0053`) |
| | PCA 70% | `4, 4, 4, 4, 4` | 72,25% – 73,40% | 0,7325 ± 0,0501 | `−0,0051` (`−0,0182, +0,0024, −0,0266, +0,0095, +0,0077`) |
| | **PCA 85%** | `6, 6, 6, 6, 6` | 89,86% – 91,16% | **0,7429 ± 0,0459** | **`+0,0053`** (`−0,0006, +0,0012, +0,0266, −0,0024, +0,0018`) |
| | PCA 95% | `7, 7, 7, 7, 7` | 96,52% – 98,43% | 0,7365 ± 0,0467 | `−0,0011` (`−0,0017, +0,0006, −0,0006, −0,0024, −0,0012`) |
| | Đủ biến | `11` | 100,00% | 0,7376 ± 0,0471 | Mốc (`0,0000`) |
| **CKD** (`24 → 48`) | PCA 50% | `5, 5, 5, 5, 5` | 52,84% – 53,30% | 0,9948 ± 0,0084 | `−0,0044` (`+0,0000, +0,0000, −0,0177, −0,0031, −0,0010`) |
| | PCA 70% | `10, 10, 10, 10, 10` | 71,77% – 72,83% | 0,9967 ± 0,0056 | `−0,0025` (`+0,0000, −0,0010, −0,0104, −0,0010, +0,0000`) |
| | PCA 85% | `16, 15, 16, 15, 16` | 85,17% – 86,76% | 0,9977 ± 0,0033 | `−0,0015` (`+0,0000, −0,0031, −0,0042, +0,0000, +0,0000`) |
| | PCA 95% | `23, 23, 23, 23, 23` | 95,17% – 95,57% | 0,9985 ± 0,0029 | `−0,0006` (`+0,0000, +0,0000, −0,0031, +0,0000, +0,0000`) |
| | **Đủ biến** | `48` | 100,00% | **0,9992 ± 0,0017** | Mốc (`0,0000`) |

**Kết luận RQ1:** Giả thuyết *"giữ càng nhiều % phương sai PCA thì mô hình dự đoán càng chính xác"* **không đúng một cách đơn điệu**:
- **Pima** minh họa nhận xét của Jolliffe (1982) về thành phần có phương sai nhỏ: từ `50%` (`k=3`) lên `70%` (`k=4`), AUC giảm nhẹ (`0,8205 → 0,8194`), nhưng bước nhảy lớn nhất toàn đường cong lại rơi vào thành phần phương sai nhỏ **PC7** (`85% → 95%`: tăng `+0,0121`, đạt `0,8409`, vượt mốc đủ 8 biến `+0,0017`).
- **ILPD** đạt đỉnh tại **85% (`k=6`, `0,7429`, vượt đủ biến `+0,0053`)** rồi tụt xuống `0,7365` khi bổ sung PC7 ở `95%`.
- **Cleveland** phẳng ngay từ mốc `50%` (`k=4`, `0,9086`) và thậm chí giảm ở `95%` (`0,9054`, thua đủ biến cả `5/5` fold).
- **CKD** tăng đơn điệu nhưng biên độ rất hẹp (`+0,0037`) vì `5` thành phần đầu đã sát trần `1,0`. Ngoài ra, chiếu PCA vẫn đòi hỏi **thu thập đủ mọi cột gốc** trước khi tính tọa độ nên không giải quyết bài toán giảm số ô nhập như `RQ2`.

### 6.3. RQ2 — Chọn ba chỉ số gốc cho biểu mẫu trên bốn bộ dữ liệu

Toàn bộ quá trình chọn biến (`recon_best_3` và `mrmr_3`) được thực hiện nghiêm ngặt **bên trong 4 fold huấn luyện** của từng lượt. Bảng sau tổng hợp kết quả OOF 5-fold CV cho toàn bộ các phương án ([KET_QUA_NGHIEN_CUU_DAC_TRUNG_VA_LUAT.md](KET_QUA_NGHIEN_CUU_DAC_TRUNG_VA_LUAT.md), `results/feature-study-all-v1/metrics.csv`):

| Bộ (`n`) | Phương án | ROC-AUC TB ± SD | $\Delta\text{AUC}$ TB vs hiện tại (`W/L/T`) | F1 @ 0,5 TB ± SD | TP / FP / FN / TN | Tỷ lệ điền đủ (trước điền thiếu) | Bộ ba đề xuất khi refit toàn tập phát triển (điền đủ) |
|---|---|---:|---:|---:|---|---:|---|
| **Pima** (`614`) | **`current_3` (`plas, mass, age`)** | **0,8322 ± 0,0391** | `0,0000` (Mốc) | **0,6289 ± 0,0730** | 122 / 52 / 92 / 348 | **600 / 614 (97,72%)** | **`plas, mass, age`** (`600/614 · 97,72%`) |
| | `pima_insulin_3` (`insu, mass, age`) | 0,7485 ± 0,0346 | `−0,0837` (`0W/5L`) | 0,4548 ± 0,0343 | 81 / 60 / 133 / 340 | 314 / 614 (51,14%) | `insu, mass, age` (`314/614 · 51,14%`) |
| | `recon_best_3` *(chọn `insu, mass, age` 5/5)* | 0,7485 ± 0,0346 | `−0,0837` (`0W/5L`) | 0,4548 ± 0,0343 | 81 / 60 / 133 / 340 | 314 / 614 (51,14%) | `insu, mass, age` (`314/614 · 51,14%`) |
| | **`mrmr_3` *(chọn `plas, mass, age` 5/5)*** | **0,8322 ± 0,0391** | `0,0000` (`5T`) | **0,6289 ± 0,0730** | 122 / 52 / 92 / 348 | **600 / 614 (97,72%)** | **`plas, mass, age`** (`600/614 · 97,72%`) |
| **Cleveland** (`242`) | `current_3` (`age, trestbps, chol`) | 0,6453 ± 0,0434 | `0,0000` (Mốc) | 0,5413 ± 0,0507 | 55 / 37 / 56 / 94 | **242 / 242 (100,00%)** | `age, trestbps, chol` (`242/242 · 100%`) |
| | `recon_best_3` (`age` 4, `exang` 3, `oldpeak` 3…) | 0,7768 ± 0,0569 | `+0,1315` (`5W/0L`) | 0,6953 ± 0,0553 | 72 / 24 / 39 / 107 | 241 / 242 (99,58%) | `age, exang, oldpeak` (`242/242 · 100%`) |
| | **`mrmr_3`** (`thal` 5, `ca` 5, `cp` 2, `oldpeak` 2…) | **0,8584 ± 0,0455** | **`+0,2130` (`5W/0L`)** | **0,7704 ± 0,0627** | **83 / 21 / 28 / 110** | 236 / 242 (97,52%) | `thal, ca, cp` (`236/242 · 97,52%`) |
| **ILPD** (`456`) | `current_3` (`TB, ALB, Age`) | 0,7050 ± 0,0721 | `0,0000` (Mốc) | 0,8199 ± 0,0268 | 313 / 125 / 12 / 6 | **456 / 456 (100,00%)** | `TB, ALB, Age` (`456/456 · 100%`) |
| | **`recon_best_3`** (`Sgpt` 5, `ALB` 5, `DB` 4, `TB` 1) | **0,7284 ± 0,0611** | **`+0,0234` (`4W/1L`)** | **0,8257 ± 0,0094** | **320 / 130 / 5 / 1** | **456 / 456 (100,00%)** | **`DB, Sgpt, ALB`** (`456/456 · 100%`) |
| | `mrmr_3` (`Age` 4, `DB` 3, `TB` 2, `Alkphos` 2…) | 0,6925 ± 0,0544 | `−0,0126` (`2W/3L`) | 0,8203 ± 0,0274 | 314 / 126 / 11 / 5 | 456 / 456 (100,00%) | `TB, Age, Alkphos` (`456/456 · 100%`) |
| **CKD** (`320`) | `current_3` (`sc, bp, age`) | 0,8133 ± 0,0364 | `0,0000` (Mốc) | 0,7865 ± 0,0318 | 166 / 56 / 34 / 64 | **290 / 320 (90,62%)** | `sc, bp, age` (`290/320 · 90,62%`) |
| | `recon_best_3` (`sc` 4, `pcv` 3, `pc/bgr/hemo/dm` 2) | 0,9670 ± 0,0201 | `+0,1536` (`5W/0L`) | 0,9186 ± 0,0463 | 177 / 8 / 23 / 112 | 242 / 320 (75,62%) | `pc, hemo, dm` (`236/320 · 73,75%`) |
| | **`mrmr_3`** (`hemo` 5, `sg` 5, `htn` 4, `sc` 1) | **0,9982 ± 0,0021** | **`+0,1849` (`5W/0L`)** | **0,9715 ± 0,0155** | **189 / 0 / 11 / 120** | 246 / 320 (76,88%) | `hemo, sg, htn` (`248/320 · 77,50%`) |

**Bốn khuyến nghị trọng tâm từ RQ2:**
1. **Pima — Giữ nguyên `plas, mass, age` (`glucose – BMI – tuổi`), không thay bằng `insulin`:** Dù `insu, mass, age` thắng về tái tạo không nhãn, nó thua `glucose` trên cả `5/5` fold có nhãn (`ΔAUC` từ `−0,0445` đến `−0,1092`, TB `−0,0837`), làm tăng `+41` ca bỏ sót (`92 → 133`), `+8` báo động giả (`52 → 60`) và đánh mất `286` hồ sơ có đủ ba giá trị thực (`97,72% → 51,14%`). Ngược lại, `mrmr_3` chọn nhất quán `plas, mass, age` trên `5/5` fold.
2. **ILPD — Đề xuất đưa `DB, Sgpt, ALB` (`recon_best_3`) vào đợt xác nhận độc lập:** Quy trình chọn theo từng fold tăng AUC `0,0234` (`4W/1L`), giữ nguyên tỷ lệ điền đủ (`456/456`) và giảm FN từ `12` xuống `5`, trong khi FP tăng từ `125` lên `130` ở ngưỡng `0,5`. `DB, Sgpt, ALB` là bộ ba thu được khi chạy lại bước chọn biến trên toàn tập phát triển. Cần xác minh đơn vị nguồn của bilirubin trực tiếp, ALT và albumin trước khi đưa bộ ba này vào biểu mẫu.
3. **Cleveland — Tách biệt chế độ sàng lọc cơ bản và phòng khám tim mạch chuyên sâu:** `mrmr_3` tăng AUC rất lớn (`+0,2130`, giảm một nửa `FN` `56 → 28`), nhưng `ca` (chiếu huỳnh quang mạch vành) và `thal` (xạ hình thallium) là thủ thuật chuyên khoa không có ở người dùng phổ thông; tương tự `recon_best_3` (`age, exang, oldpeak`) đòi hỏi điện tâm đồ gắng sức.
4. **CKD — Đáng xác nhận độc lập `hemo, sg, htn` kèm kiểm soát lệch missing:** `mrmr_3` nâng AUC lên `0,9982` (`FP = 0`) với ba xét nghiệm cơ bản dễ thu thập (`hemoglobin`, `tỷ trọng nước tiểu`, `tiền sử tăng huyết áp`), nhưng tỷ lệ điền đủ trên bộ UCI tụt từ `90,62%` xuống `76,88%` (`−44` hồ sơ do thiếu `sg` 39 ca, `hemo` 38 ca) và mức gần `1,00` rất nhạy với cấu trúc giá trị thiếu không ngẫu nhiên giữa nhóm bệnh và nhóm chứng trong UCI CKD.

### 6.4. RQ3 — Giá trị của luật V1 tại cùng mục tiêu độ nhạy

#### (a) Tái lập mốc lịch sử T09 (`validation/ablation`)

Kiểm tra chéo từ `results/t09-validation-seed42/predictions.csv` (bộ đánh giá luật V1 trong `scripts/feature_study.py` khớp sai số `0,00e+00` trên cả `242` ca Cleveland và `614` ca Pima) cho thấy ngay trên bảng OOF lịch sử, khi hạ trực tiếp ngưỡng của ML thuần xuống để bắt ít nhất số ca dương của hệ kết hợp, ML thuần tạo ít báo động giả hơn hệ kết hợp trên cả hai bộ. Đây là đối chiếu hồi cứu vì ngưỡng được chọn và chấm trên cùng điểm OOF. KNN có các mức điểm rời rạc nên ở Pima ngưỡng `0,4286` cho `170` TP, cao hơn `166` TP của hệ kết hợp.

| Bộ (`n`, dương/âm, có luật) | ML @ 0,5 (`TP / FP`) | ML + luật V1 @ 0,5 (`TP / FP`) | ML hạ ngưỡng tới mức phát hiện của hệ kết hợp (`TP / FP`, ngưỡng) |
|---|---:|---:|---:|
| Cleveland (`242`, `111/131`, `112` có luật) | 62 / 38 | 77 / 54 | **77 / 52** (`thr = 0,4399`) |
| Pima (`614`, `214/400`, `197` có luật) | 138 / 62 | 166 / 119 | **170 / 114** (`thr = 0,4286`) |

#### (b) So sánh chia ba phần không rò rỉ ở mục tiêu độ nhạy 75% (Cleveland & Pima)

Để tránh rò rỉ khi chọn ngưỡng trên cùng tập chấm, thí nghiệm mới dùng 3 fold fit tiền xử lý + mô hình (`Gaussian NB` cho Cleveland, `KNN k=7` cho Pima), 1 fold kế tiếp chọn ngưỡng riêng cho từng phương án theo mục tiêu `75%` độ nhạy và 1 fold còn lại chấm (`results/feature-study-all-v1/metrics.csv`, `experiment=rq3_rules`):

| Bộ (mô hình, ca có luật) | Phương án (gộp 5 fold chấm OOF) | TP | FP | FN | TN | Độ nhạy thực đạt | So với mục tiêu 75% | F1 gộp | ROC-AUC gộp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cleveland** (`Gaussian NB`, `112/242 = 46,28%`) | ML @ 0,5 | 62 | 42 | 49 | 89 | 55,86% | — | 0,5767 | 0,6546 |
| | ML + luật V1 @ 0,5 | 77 | 56 | 34 | 75 | 69,37% | — | 0,6311 | 0,6735 |
| | **ML mục tiêu 75%** | **82** | 64 | **29** | 67 | **73,87%** | Hụt 1,13 đpt | 0,6381 | 0,6546 |
| | **ML + luật V1 mục tiêu 75%** | 81 | **57** | 30 | **74** | 72,97% | Hụt 2,03 đpt | **0,6506** | **0,6735** |
| **Pima** (`KNN k=7`, `197/614 = 32,08%`) | ML @ 0,5 | 128 | 65 | 86 | 335 | 59,81% | — | 0,6290 | 0,8017 |
| | ML + luật V1 @ 0,5 | 159 | 123 | 55 | 277 | 74,30% | — | 0,6411 | 0,7847 |
| | **ML mục tiêu 75%** | 163 | **118** | 51 | **282** | **76,17%** | **Đạt (`+1,17` đpt)** | **0,6586** | **0,8017** |
| | **ML + luật V1 mục tiêu 75%** | **167** | 140 | **47** | 260 | **78,04%** | **Đạt (`+3,04` đpt)** | 0,6411 | 0,7847 |

**Trên Pima**, cả hai phương án đạt mục tiêu `75%` với độ nhạy thực tế lần lượt là `76,17%` (KNN thuần) và `78,04%` (KNN + luật V1). Hệ kết hợp phát hiện thêm `4` ca dương và ghi nhận thêm `22` ca dương giả. KNN thuần có F1 gộp và ROC-AUC cao hơn trong thử nghiệm này. Hai ngưỡng được chọn theo cùng mục tiêu trên fold riêng, vì vậy chênh lệch `22` FP cần được đọc cùng chênh lệch độ nhạy `1,87` đpt trên các fold chấm.

**Trên Cleveland**, hệ kết hợp có ít hơn `7` FP (`57` so với `64`) và phát hiện ít hơn `1` ca dương (`81` so với `82`). Cả hai phương án đều hụt mục tiêu `75%`. Mỗi fold chấm có khoảng `22` ca dương, khiến một ca có thể làm độ nhạy của fold thay đổi khoảng `4,5` đpt. Kết quả này chưa xác nhận lợi ích của luật Cleveland tại mức độ nhạy đặt trước.

Có thể giải thích cơ chế dịch ngưỡng bằng công thức gộp ở Mục 2.2. Gọi $r$ là điểm luật, $p$ là điểm ML và $t$ là ngưỡng phân lớp. Với $0 \le r < 1$, điều kiện $r + (1-r)p \ge t$ tương đương $p \ge (t-r)/(1-r)$. Do $r$ thay đổi theo ca, luật làm thay đổi cả ngưỡng ML hiệu dụng và thứ hạng điểm. Bảng trên đo hiệu quả của hai phương án ở các ngưỡng đã chọn trên fold riêng. `results/feature-study-all-v1/fold_details.csv`

#### (c) Ứng dụng cho mô hình gan ILPD ở mục tiêu độ nhạy 90%

Mốc lịch sử T06 (chọn ngưỡng trên toàn bộ OOF cũ) là `293/325` TP (`90,15%`) và `96/131` FP (`thr = 0,5699`). Áp dụng đúng giao thức chia ba phần (fit Logistic và mRMR trên đúng 3 fold huấn luyện, 1 fold chọn ngưỡng, 1 fold chấm):

| Phương án trên ILPD (`n=456`; `325` dương / `131` âm) | TP | FP | FN | TN | Độ nhạy thực đạt | So với 90% | F1 gộp | ROC-AUC gộp | Độ ổn định biến |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Hiện tại (`TB, ALB, Age`) @ 0,5 | 313 | 123 | 12 | 8 | 96,31% | — | 0,8226 | 0,6964 | Cố định |
| mRMR (fit 3 fold) @ 0,5 | 316 | 125 | 9 | 6 | 97,23% | — | 0,8251 | 0,7172 | 5/5 lượt khác nhau |
| **Hiện tại mục tiêu 90%** | 290 | **101** | 35 | **30** | 89,23% | Hụt 0,77 đpt | 0,8101 | 0,6964 | Cố định |
| **mRMR mục tiêu 90%** | **297** | 103 | **28** | 28 | **91,38%** | **Đạt (`+1,38` đpt)** | **0,8193** | **0,7172** | `TB\|Age\|TP`, `TB\|Age\|Alkphos`, `DB\|Age\|Alkphos`, `DB\|Age\|Gender`, `TB\|Age\|Sgpt` |

Ở mục tiêu độ nhạy `90%`, `mrmr_3` đạt mục tiêu độ nhạy (`91,38%`) nhưng tạo nhiều hơn **`+2` FP** (`103/131` vs `101/131`, đều gần `~78%` ca âm báo nhầm) và đổi bộ biến liên tục qua cả 5 lượt, cho thấy chọn biến mRMR **chưa giải quyết được bài toán báo động giả cao** của ILPD.

---

## CHƯƠNG 7. HỆ THỐNG PHẦN MỀM, KỊCH BẢN MINH HỌA VÀ KIỂM THỬ TỰ ĐỘNG

### 7.1. Kiến trúc ứng dụng web cục bộ V2 và các tính năng cốt lõi

Ứng dụng Flask/SQLite chạy hoàn toàn **ngoại tuyến** (toàn bộ CSS, JS và biểu đồ phục vụ cục bộ, có thể chạy từ bản xuất sạch Git kèm artifact T06) với giao diện responsive (`1280px` đến `390px`, chế độ sáng/tối) gồm bảy khu vực, kể cả trang Lịch sử suy luận ([docs/v2/SPEC.md](../v2/SPEC.md), [docs/v2/STATUS.md](../v2/STATUS.md)):

1. **Trang chủ & Điều hướng đa khu vực (`V2-02`):** Hai điểm vào trực tiếp (*Xem ca minh họa*, *Xem lịch chuyên gia*) cùng tuyên bố rõ phạm vi học thuật và dữ liệu demo.
2. **Mục Kiến thức có nguồn (`V2-02`):** Hướng dẫn phân biệt tên phép đo trên phiếu khám (nhấn mạnh `plas` là glucose 2 giờ OGTT chưa xác minh đơn vị nguồn) và giải thích cách đọc điểm hỗ trợ cùng giới hạn quần thể, gắn 5 đường dẫn nguồn y khoa chuẩn.
3. **Màn hình Suy luận 4 nhóm bệnh (`T11`, `V2-02`):**
   - Kiểm tra chặt chẽ `POST /api/diagnose`: bắt buộc đủ khóa chỉ số, cho phép `null` tường minh cho ô "Chưa biết", kiểm tra số hữu hạn, tuổi nguyên và miền nhập hợp lệ; yêu cầu sai trả HTTP `400` theo từng ô và **không ghi vào SQLite**; thiếu artifact trả HTTP `503`.
   - Hiển thị đồng hồ điểm, thanh so sánh trực quan (ML, luật, kết hợp), sơ đồ luồng `Chỉ số → Fact → Luật → Điểm kết hợp`, lời giải thích ngắn và phần **Chi tiết kỹ thuật** (mở riêng công thức, `base_cf × μ`, quy tắc cây quyết định đã chuẩn hóa và cảnh báo kết quả cũ khi sửa đầu vào).
   - Bảo tồn bảng `history` trong SQLite qua các lần khởi động (`CREATE TABLE IF NOT EXISTS`, chọn tệp DB qua biến môi trường `MEDICAL_HISTORY_DB`).
4. **Mục Thực nghiệm tích hợp (`V2-05`):** Tải 3 biểu đồ PNG dựng lại bằng `scripts/v2_build_charts.py` (`pandas==3.1.1`, `matplotlib==3.11.2`), đính kèm nguồn CSV, cỡ mẫu, seed, chế độ dự phòng `--v1-only` khi thiếu dữ liệu nguồn V2.
5. **Chuyên gia và Đặt lịch đồng thời SQLite (`V2-03`):** Bộ API `/api/experts`, `/api/experts/<id>/slots`, `POST /api/appointments`, `GET /api/appointments/<code>` với giờ ISO 8601 theo múi giờ Việt Nam và ràng buộc giao dịch SQLite `UNIQUE(slot_id)`. Khi nhiều yêu cầu tranh chấp cùng khung giờ, hệ thống đảm bảo chính xác **một phản hồi `201`** (cấp mã hẹn duy nhất bền vững qua khởi động lại Flask) và **tất cả yêu cầu còn lại nhận `409`** kèm tải lại danh sách giờ trống.
6. **Trợ lý hội thoại tiếng Việt có hướng dẫn (`V2-07`):** Hai luồng hội thoại dùng chung API suy luận và đặt lịch với form trực tiếp — cho phép nhập sai/sửa lại/chọn "Chưa biết" (không phát sinh request rác), sinh `trace` trùng khớp 100% với form, chỉ tạo lịch khi có xác nhận tường minh (đổi ý/hủy tạo `0` lịch), và xử lý xung đột `409` bằng cách khóa thao tác đến khi xác nhận lại khung giờ mới (`cc3dcd6`).

### 7.2. Sáu ca minh họa kiểm chứng hành vi suy luận (`T13`)

Sáu ca tự tạo (không lấy từ tập holdout T10) kiểm chứng đầy đủ mọi nhánh biên của động cơ suy luận ([T13_DEMO.md](../tasks/T13_DEMO.md)):

| Ca minh họa | Đầu vào mẫu | Hành vi kiểm chứng | Kết quả mốc V1 (`t10_lock.json`) | Kết quả động cơ mờ liên tục hiện hành (`5022057`) |
|---|---|---|---|---|
| **Ca 1 · Hợp lệ** | Tim mạch: tuổi `60`, `bp=135`, `chol=230` | Chỉ luật cùng đích góp điểm, luật phụ hiện trong trace | ML `53,95%`, luật `55%`, kết hợp `79,28%` (`1`) | ML `53,95%`, luật `35,0%` (`μ=1`), kết hợp `70,07%` (`1`) |
| **Ca 2 · Thiếu dữ kiện** | Tim mạch: tuổi `60`, `bp=135`, `chol=null` | ML điền median train (`243`); fact luật là `unknown` | Không luật đích; ML = kết hợp = `55,43%` (`1`) | Không đổi: ML = kết hợp = `55,43%` (`1`) |
| **Ca 3 · Đúng biên mờ** | Tim mạch: tuổi `60`, `bp=135`, `chol=200` | Minh họa khác biệt giữa cắt cứng `μ > 0,5` và mờ liên tục | `μ=0,5` → fact sai; ML = kết hợp = `49,59%` (`0`) | `μ=0,5` → `CF=17,5%`; kết hợp `58,41%` (`1`), tăng mượt |
| **Ca 4 · Nhiều luật (V1)** | Tiểu đường: tuổi `45`, `glucose=175`, `bmi=33` | V1: hai luật BMI khớp; Hậu V1: gộp còn 1 luật không lồng | ML `71,43%`, luật `77,50%`, mới `93,57%` (cũ `98,16%`) | ML `71,43%`, 1 luật `35,0%` (`μ=1`), kết hợp `81,43%` (`1`) |
| **Ca 5 · ML bất đồng luật** | Tiểu đường: tuổi `45`, `glucose=90`, `bmi=26` | Minh họa sâu nhất vai trò chống phủ quyết ML của bản mờ liên tục | ML `14,29%`, luật `50,0%` → **`57,14%` (đổi nhãn `1`)** | ML `14,29%`, luật `5,0%` (`μ=1/7`) → **`18,57%` (giữ `0`)** |
| **Ca 6 · Ngoài miền** | Tim mạch: tuổi `60`, `bp=135`, `chol=900` | Chặn đầu vào sai trước suy luận và lưu lịch sử | HTTP `400` tại `inputs.chol`, `0` dòng `history` | Không đổi: HTTP `400`, `0` dòng `history` |

![Kết quả Ca 5 Pima trên giao diện V1 với điểm kết hợp 57,1%](../demo/05-ml-bat-dong-luat.png)

*Hình 7.1. Ca 5 Pima ở mốc V1. Với cùng bộ chỉ số, luật khớp có CF `0,50`, nâng điểm ML từ `14,3%` lên `57,1%`.*

### 7.3. Minh họa trên ứng dụng V2

Các ảnh dưới đây được chụp trên ứng dụng Flask cục bộ ngày 30/11/2026, với artifact T06, dữ liệu minh họa tự tạo và SQLite tạm. [Kịch bản chạy lại](../v2/DEMO_SCRIPT.md)

![Trang chủ ứng dụng V2 với lối vào ca suy luận và lịch chuyên gia mẫu](../demo/v2/01-trang-chu.png)

*Hình 7.2. Trang chủ V2 dẫn tới các luồng suy luận và đặt lịch mẫu. Khung thông tin bên cạnh giải thích phạm vi sử dụng của ứng dụng và ý nghĩa của điểm hỗ trợ.*

![Kết quả Ca 5 Pima trên V2 với điểm ML 14,3%, CF 5,0% và điểm kết hợp 18,6%](../demo/v2/02-pima-ca-5.png)

*Hình 7.3. Ca 5 trên động cơ mờ liên tục. BMI `26` cho độ liên thuộc `1/7`, nên CF của `PIMA_TARGET_01` bằng `0,35 × 1/7 = 0,05`. Điểm kết hợp `0,05 + (1 − 0,05) × 1/7 ≈ 0,1857` nằm dưới ngưỡng phân lớp `0,5`.*

![Mục Thực nghiệm trên web hiển thị biểu đồ và bảng số liệu Cleveland A/B](../demo/v2/03-thuc-nghiem.png)

*Hình 7.4. Giao diện đối chiếu cấu hình Cleveland A/B trên năm fold phát triển. Đường F1 của cấu hình B thấp hơn A ở fold 5, dù F1 trung bình tăng khi thêm `thalach`.*

![Phản hồi thành công trên giao diện đặt lịch mẫu, HTTP 201](../demo/v2/04-dat-lich-201.png)

*Hình 7.5. Một lượt xác nhận hợp lệ trả HTTP `201` và cấp mã để tra cứu lịch mẫu.*

![Cảnh báo khung giờ vừa có người đặt, HTTP 409](../demo/v2/05-xung-dot-409.png)

*Hình 7.6. Hai yêu cầu tranh cùng một khung giờ trả một `201` và một `409`. Khi xác nhận khung giờ đã bị lấy trên giao diện, ứng dụng thông báo xung đột rồi tải lại các giờ còn trống.*

![Trợ lý hội thoại trả kết quả Ca 5 Pima và liên kết xem chi tiết](../demo/v2/06-tro-ly.png)

*Hình 7.7. Trợ lý gửi cùng ba chỉ số của Ca 5 tới API suy luận. Hai phản hồi từ form và trợ lý có cùng `trace`, gồm điểm ML `14,3%`, điểm luật `5,0%` và điểm kết hợp `18,6%`.*

### 7.4. Chiến lược và bằng chứng kiểm thử tự động

Ngày 30/11/2026, `unittest` chạy **124/124 bài kiểm thử thành công** trên SQLite tạm. Bộ test gồm 20 tệp, từ lớp dữ liệu đến giao diện.

- **Dữ liệu, tiền xử lý & chống rò rỉ (T03–T05, V2-01, V2-04, Feature Study):** Kiểm tra ánh xạ nhãn, sentinel `0` Pima, loại trùng ILPD, bất biến thống kê fit khi sửa validation/holdout, khớp tuyệt đối `0,0` mốc A Cleveland với T06, và **kiểm thử bất biến khi đảo nhãn fold chấm** trong [tests/test_feature_study.py](../../tests/test_feature_study.py) (kiểm tra việc đảo nhãn fold chấm giữ nguyên lựa chọn biến RQ2, cấu hình PCA RQ1 và ngưỡng RQ3).
- **Thuật toán, hệ luật & phép gộp (T06–T09, `5022057`):** Kiểm tra công thức metric/ROC-AUC/metric thiếu định nghĩa, lá hòa `DecisionTreeScratch`, biên `fuzzy_membership`, không luật / một luật / nhiều luật / thiếu fact / luật phụ và khớp `0,00e+00` với toàn bộ dự đoán T09.
- **API, đồng thời SQLite & Giao diện (T01–T02, T11, V2-02..V2-07):** Kiểm tra bảo toàn lịch sử qua hai lần khởi động, validate đầu vào, cạnh tranh 4–8 tiến trình đồng thời trên cùng `slot_id` (đúng một `201`, còn lại `409`), kiểm thử DOM bằng Node.js (`workspace.js`, `assistant.js`) và kiểm thử tích hợp end-to-end trên Chrome headless ở cả `1280×900` và `390×844` (0 lỗi console).

---

## CHƯƠNG 8. THẢO LUẬN TỔNG HỢP, GIỚI HẠN NGHIÊN CỨU VÀ ĐẠO ĐỨC DỮ LIỆU

### 8.1. Năm bài học phương pháp luận rút ra từ toàn bộ nghiên cứu

1. **Tối ưu bảo toàn phương sai không nhãn khác căn bản với tối ưu dự đoán có nhãn:** Hai thí nghiệm `RQ1` và `RQ2` đánh giá hai mục tiêu trên cùng tập phát triển. Trong `RQ1`, trên Pima bước nhảy ROC-AUC lớn nhất đến từ thành phần phương sai nhỏ `PC7` (phù hợp với nhận xét của Jolliffe, 1982), còn ILPD giảm hiệu năng khi vượt quá `85%`. Trong `RQ2`, bộ `insulin–BMI–tuổi` đứng nhất về tái tạo không nhãn nhưng thua `glucose–BMI–tuổi` tới `−0,0837` ROC-AUC trên cả `5/5` fold có nhãn. Do đó, không thể chọn đầu vào cho hệ thống chẩn đoán chỉ dựa trên phương sai PCA hay sai số tái tạo.
2. **Độ nhạy và báo động giả cần được đọc cùng nhau.** Trong RQ3, KNN Pima đạt mục tiêu `75%` bằng cách chọn ngưỡng trực tiếp trên fold riêng. Hệ kết hợp đạt độ nhạy cao hơn `1,87` đpt và báo nhầm thêm `22` ca âm. Luật mờ liên tục làm mức hỗ trợ thay đổi theo độ liên thuộc. Các luật có bằng chứng âm mới được khảo sát trong EDA và cần được đánh giá trên dữ liệu độc lập trước khi kết luận về dương giả ở một mức độ nhạy cụ thể.
3. **Khoảng cách giữa sức mạnh thống kê và khả năng thu thập lâm sàng:** Trên Cleveland, `mrmr_3` (`thal, ca, cp`) đẩy ROC-AUC từ `0,6453` lên `0,8584` (`+0,2130`), và ngay cả thêm `thalach` (V2-04) cũng tăng AUC `+0,0632`. Tuy nhiên, các chỉ số đó đòi hỏi nghiệm pháp gắng sức, chụp huỳnh quang mạch vành hoặc xạ hình cơ tim. Một hệ chuyên gia sàng lọc tuyến đầu phải tối ưu đồng thời ba trục: **năng lực dự đoán**, **tỷ lệ hồ sơ điền đủ** và **mức sẵn có tại điểm khám**.
4. **Cạm bẫy F1 trên tập mất cân bằng và hành vi phi đơn điệu của mô hình tham số:** Trên ILPD (`71,3%` dương), Baseline luôn đoán dương đạt F1 `0,8323` cao hơn mọi mô hình học máy trên CV; ngay cả Logistic Regression được chọn cũng báo nhầm `125/131` ca âm ở ngưỡng `0,5` và vẫn báo nhầm `101–103/131` ca âm ở mục tiêu độ nhạy `90%`. Trên Cleveland, Gaussian NB bộc lộ đuôi xác suất giảm ngược khi tuổi lên `85` hay cholesterol lên `400` do chênh lệch phương sai lớp. Vì vậy, đánh giá mô hình y tế bắt buộc đi kèm **ma trận nhầm lẫn đầy đủ, ROC-AUC và kiểm tra tính đơn điệu lâm sàng**.
5. **Kỷ luật khóa cấu hình và phân tách V1 / phát triển giúp báo cáo trung thực tuyệt đối:** Việc đóng băng mã băm holdout ở `t10_lock.json` và kiên quyết giữ toàn bộ nghiên cứu sau V1 (`5022057`, `V2-04`, `PCA`, `RQ1–RQ3`) trong ranh giới tập phát triển đã ngăn chặn triệt để tình trạng rò rỉ thử nghiệm (*test-set overfitting*), đồng thời phơi bày rõ ràng đâu là bằng chứng đã kiểm chứng độc lập và đâu là giả thuyết cần vòng đánh giá mới.

### 8.2. Tổng hợp các giới hạn của nghiên cứu

| Hạng mục | Giới hạn cụ thể | Ảnh hưởng tới diễn giải & cách kiểm soát |
|---|---|---|
| **Cỡ mẫu & một lần chia** | Holdout Cleveland chỉ `61` ca, CKD `80` ca, ILPD `114` ca, Pima `154` ca; toàn nghiên cứu dùng một holdout `seed=42`. | Dao động mẫu cao (ví dụ AUC Cleveland holdout chỉ `0,5335` vs `0,6620` CV; Fold 5 V2-04 giảm `−0,0836`). Không suy rộng kết quả như chuẩn lâm sàng tổng quát. |
| **Quần thể & khái quát hóa** | Pima chỉ gồm phụ nữ gốc Pima $\ge 21$ tuổi gần Phoenix, Arizona; bốn bộ đến từ các bệnh viện/thời điểm khác nhau. | Mọi số liệu chỉ đại diện cho phân phối nhãn của chính bộ dữ liệu tương ứng. |
| **Đơn vị & ngữ nghĩa chưa xác minh** | Chưa xác minh đơn vị cột `plas` (Pima), `TB`/`ALB` (ILPD) và kiểu tâm thu/tâm trương của `bp` (CKD). | Đã chủ động loại các trường chưa xác minh khỏi luật đích V1 và đánh dấu `null` trong metadata thay vì giả định đơn vị. |
| **Thiếu dữ liệu (CKD)** | Trên UCI CKD, quy trình `mrmr_3` đạt AUC `0,9982` và có đủ ba chỉ số trong `246/320` hồ sơ. Bộ `hemo, sg, htn` thu được khi chạy lại bước chọn biến trên toàn tập phát triển. | Cần kiểm tra hiệu năng trên dữ liệu thận độc lập và xem mức độ đầy đủ theo từng lớp. |
| **Điểm số chưa hiệu chỉnh & CF đồ án** | Không áp dụng hiệu chỉnh xác suất (Platt/Isotonic); giá trị CF (`0,50/0,55` ở V1, `0,35` ở Hậu V1) là lựa chọn thiết kế đồ án. | Giao diện và báo cáo luôn gọi là *điểm hỗ trợ lớp dương*, không gọi là xác suất mắc bệnh cá nhân. |
| **Miền nhập biểu mẫu GUI** | Dù đã mở `ckd.bp` về `[50, 200]` (`0` ca ngoài miền), một số trường khác vẫn hẹp hơn ngoại lai thực tế trên train (như `ilpd.bilirubin` tới `75,0` so với form tối đa `10,0`). | Cần ghi nhận sự khác biệt giữa phạm vi nhập liệu GUI demo và phạm vi đọc của loader ngoại tuyến. |
| **Hạng mục con người V2 còn mở** | Toàn bộ phần kỹ thuật `V2-01..V2-07` đã đạt (`124/124` test), còn mở lượt tập đổi vai 5–7 phút và ghi giờ công thực tế (`V2-06`), cùng lượt partner tự kiểm độc lập và cả nhóm tập demo có trợ lý (`V2-07`). | Cần hoàn tất và ghi vào [docs/v2/STATUS.md](../v2/STATUS.md) trước ngày bảo vệ chính thức. |

### 8.3. Đạo đức dữ liệu và trách nhiệm sử dụng

1. **Không sử dụng cho chẩn đoán lâm sàng:** Toàn bộ giao diện trang chủ, mục kiến thức, kết quả suy luận và trợ lý hội thoại đều hiển thị rõ cảnh báo sản phẩm học thuật, không thay thế bác sĩ.
2. **Tôn trọng điều khoản nguồn Pima và quyền riêng tư:** Do `mlbench` ghi nhận khả năng bộ dữ liệu Pima gốc được chia sẻ thiếu đồng thuận cộng đồng và quyền tái phân phối trên OpenML #37 chưa được xác minh, kho mã nguồn **không lưu trữ bất kỳ tệp dữ liệu thô nào** mà chỉ lưu loader, manifest ID và thống kê tổng hợp. Tương tự, vì `results/t06-cv-seed42/models.json` chứa ma trận `X_train` đã chuẩn hóa của KNN, thư mục `results/` được giữ cục bộ ngoài Git.
3. **Minh bạch với dữ liệu minh họa:** Danh sách chuyên gia, khung giờ hẹn và 6 ca demo đều là dữ liệu tự tạo để kiểm thử; đặt lịch chỉ lưu mã hẹn ẩn danh, không thu thập thông tin cá nhân nhạy cảm hay hồ sơ bệnh án thật.

---

## CHƯƠNG 9. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 9.1. Tổng kết các kết quả đạt được

Báo cáo đã trình bày trọn vẹn hành trình thiết kế, xây dựng, tự kiểm định và nghiên cứu thực nghiệm cho **Medical Expert System** trên bốn bộ dữ liệu lâm sàng thật với tổng cộng **124/124 bài kiểm thử tự động** đạt chuẩn tái lập:

- **Về nền tảng hệ thống & đánh giá V1 đã khóa:** Hoàn thiện pipeline chống rò rỉ dữ liệu, 4 thuật toán ML tự viết bằng NumPy, hệ luật MYCIN cùng phép gộp chống lặp điểm ML và trace đầy đủ; thiết lập bộ số liệu chuẩn hóa cho cả 4 bộ bệnh từ 5-fold CV (`t06-cv-seed42`), validation (`t09-validation-seed42`) đến holdout độc lập đã khóa mã băm (`t10-test-seed42`).
- **Về kiểm định logic & hoàn thiện ứng dụng V2:** Tự phát hiện và khắc phục triệt để 5 lỗi logic suy luận–giao diện (nâng cấp luật mờ liên tục chống phủ quyết ML, sửa lá hòa Decision Tree, mở miền `bp` CKD); hoàn thiện ứng dụng web ngoại tuyến có trang kiến thức nguồn chuẩn, 3 biểu đồ Matplotlib, đặt lịch SQLite an toàn đồng thời (`201/409`) và trợ lý hội thoại tiếng Việt đồng nhất API.
- **Về kết luận nghiên cứu thực nghiệm (`V2-04` & `RQ1–RQ3`):**
  - *Cleveland V2-04:* Không triển khai thêm `thalach` vào biểu mẫu phổ thông do dao động fold tăng mạnh và yêu cầu nghiệm pháp gắng sức.
  - *RQ1 (PCA):* ROC-AUC qua các mức giữ phương sai thay đổi theo bộ dữ liệu. Pima tăng mạnh nhất khi thêm `PC7` và ILPD đạt AUC cao nhất ở mốc `85%` trong các cấu hình đã thử.
  - *RQ2 (Chọn 3 biến):* Khuyến nghị **giữ nguyên `glucose–BMI–tuổi` cho Pima** (vượt `insulin` `+0,0837` AUC trên `5/5` fold và giữ `97,72%` vs `51,14%` hồ sơ đủ dữ kiện); đề xuất đưa **`DB, Sgpt, ALB` cho ILPD** (`+0,0234` AUC, đủ `100%`) và cân nhắc **`hemo, sg, htn` cho CKD** (kèm kiểm chứng missing) vào vòng xác nhận độc lập; giữ tách biệt biểu mẫu cơ bản và chuyên khoa cho Cleveland.
  - *RQ3 (Luật tại cùng mục tiêu độ nhạy):* Ở mục tiêu `75%`, KNN Pima đạt `76,17%` với `118` FP và hệ kết hợp đạt `78,04%` với `140` FP. Cả hai phương án Cleveland đều hụt mục tiêu. Giá trị bổ sung của luật mờ liên tục và của luật hai chiều vẫn là câu hỏi cho vòng xác nhận tiếp theo.

### 9.2. Hướng phát triển và lộ trình đánh giá độc lập (V3)

Mọi thay đổi về tập đặc trưng, mô hình hoặc luật đề xuất từ Chương 5 và Chương 6 cần tuân theo một **giao thức xác nhận độc lập mới (V3)** trước khi đưa vào vận hành hoặc báo cáo hiệu năng tổng quát:

1. **Xác minh đơn vị & thu thập tập kiểm chứng độc lập (External Validation):** Đối chiếu tài liệu gốc cho đơn vị `plas` (Pima), `TB`/`DB`/`Sgpt`/`ALB` (ILPD) và kiểu huyết áp `bp` (CKD); thu thập tập dữ liệu độc lập (hoặc tách giao thức đánh giá mới trên nguồn mở rộng) để chấm cố định các ứng viên đã đề xuất (`DB, Sgpt, ALB` trên ILPD; `hemo, sg, htn` trên CKD; `age, exang, oldpeak` hoặc `thal, ca, cp` cho chế độ chuyên khoa Cleveland).
2. **Hoàn thiện hệ luật mờ hai chiều (`CF ∈ [-1, 1]`) & kiểm soát mô hình:** Đánh giá độc lập hệ luật mờ liên tục có bằng chứng âm (vùng bảo vệ) nhằm giảm báo động giả thực sự tại cùng mức độ nhạy; xử lý tính phi đơn điệu của Gaussian NB (hoặc ưu tiên Logistic/Ensemble có ràng buộc đơn điệu trên Cleveland), thêm biến đổi `log(1 + bilirubin)` và cân bằng trọng số lớp cho ILPD, và bổ sung `min_samples_leaf` chống lá overfit 1 mẫu cho Decision Tree trên CKD.
3. **Báo cáo điểm vận hành đã khóa.** Chọn trước ngưỡng trên tập phát triển. Trên tập xác nhận, công bố độ nhạy thực đạt, FP, FN và tỷ lệ hồ sơ có đủ chỉ số. Dùng cùng tiêu chí cho ML thuần và hệ kết hợp để đối chiếu giá trị thêm của luật.

---

## TÀI LIỆU THAM KHẢO

1. **Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R.** (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository (`#45`, `processed.cleveland.data`). DOI: `10.24432/C52P4X`. URL: https://archive.ics.uci.edu/dataset/45/heart+disease
2. **Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S.** (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the Annual Symposium on Computer Application in Medical Care*, 261–265. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318/
3. **OpenML.** (2014). *diabetes* (Dataset `#37`, version 1, `diabetes.arff`). URL: https://www.openml.org/d/37 · Điều khoản: https://docs.openml.org/intro/terms/
4. **Leisch, F., & Dimitriadou, E.** *mlbench: Machine Learning Benchmark Problems* (`PimaIndiansDiabetes` / `PimaIndiansDiabetes2` missing-value conventions and data-consent notes). CRAN. URL: https://search.r-project.org/CRAN/refmans/mlbench/html/PimaIndiansDiabetes.html
5. **Ramana, B. V., & Venkateswarlu, N. B.** (2022). *ILPD (Indian Liver Patient Dataset)* [Dataset]. UCI Machine Learning Repository (`#225`). DOI: `10.24432/C5D02C`. URL: https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset
6. **Rubini, L., Soundarapandian, P., & Eswaran, P.** (2015). *Chronic Kidney Disease* [Dataset]. UCI Machine Learning Repository (`#336`). DOI: `10.24432/C5G020`. URL: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
7. **Jolliffe, I. T.** (1982). A Note on the Use of Principal Components in Regression. *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, 31(3), 300–303. [Bài báo trên Oxford Academic](https://academic.oup.com/jrsssc/article/31/3/300/6985100)
8. **Peng, H., Long, F., & Ding, C.** (2005). Feature Selection Based on Mutual Information: Criteria of Max-Dependency, Max-Relevance, and Min-Redundancy. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 27(8), 1226–1238. [IEEE Xplore](https://ieeexplore.ieee.org/document/1453511/)
9. **Shortliffe, E. H., & Buchanan, B. G.** (1975). A model of inexact reasoning in medicine. *Mathematical Biosciences*, 23(3–4), 351–379. *(Nền tảng mô hình Hệ số chắc chắn CF kiểu MYCIN)*
10. **NHLBI (National Heart, Lung, and Blood Institute).** *Coronary Heart Disease — Risk Factors*. URL: https://www.nhlbi.nih.gov/health/coronary-heart-disease/risk-factors
11. **MedlinePlus.** *Cholesterol Levels: What You Need to Know*. URL: https://medlineplus.gov/cholesterollevelswhatyouneedtoknow.html
12. **USPSTF (U.S. Preventive Services Task Force).** *Screening for Prediabetes and Type 2 Diabetes*. URL: https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/screening-for-prediabetes-and-type-2-diabetes
13. **CDC (Centers for Disease Control and Prevention).** *Adult BMI Categories*. URL: https://www.cdc.gov/bmi/adult-calculator/bmi-categories.html
14. **KDIGO (Kidney Disease: Improving Global Outcomes).** *CKD Evaluation and Management Clinical Practice Guideline*. URL: https://kdigo.org/guidelines/ckd-evaluation-and-management/

---

## PHỤ LỤC A. ĐỐI CHIẾU BẰNG CHỨNG, MÃ BĂM SHA-256 VÀ LỆNH TÁI LẬP

### A.1. Mã băm SHA-256 xác minh tính toàn vẹn dữ liệu và kết quả khóa V1

| Tệp / Hiện vật | SHA-256 đã đối chiếu | Tài liệu / Đường dẫn lưu trữ |
|---|---|---|
| `processed.cleveland.data` (UCI #45) | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` | [T03_DATA_SOURCES.md](../tasks/T03_DATA_SOURCES.md) · [t10_lock.json](../../manifests/t10_lock.json) |
| `diabetes.arff` (OpenML #37 v1) | `4eddd5b2b64679e8888348e306520a393d6a28e1ddc9643cfb76fc5d912d6d40` | [T03_DATA_SOURCES.md](../tasks/T03_DATA_SOURCES.md) · [t10_lock.json](../../manifests/t10_lock.json) |
| `Indian Liver Patient Dataset (ILPD).csv` (UCI #225) | `84feac16488de5cf89bd22bd802c77f25841fe93e9ddd32355683e94d46c3425` | [T05_DATA_SOURCES.md](../tasks/T05_DATA_SOURCES.md) · [t10_lock.json](../../manifests/t10_lock.json) |
| `data.csv` (CKD, UCI #336) | `0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694` | [T05_DATA_SOURCES.md](../tasks/T05_DATA_SOURCES.md) · [t10_lock.json](../../manifests/t10_lock.json) |
| `results/t10-test-seed42/metrics.csv` (380 dòng) | `283e57b2480b5ed826dc5bf9706f0090cad9bcc4591ddf7b69a5e90599fd7d25` | [T10_HOLDOUT.md](../tasks/T10_HOLDOUT.md) |
| `results/t10-test-seed42/predictions.csv` (3.314 dòng) | `5ba8baa377a8828ce92cbd49af5e9f8d12d8b042af55cf989e9af8b6a00751c5` | [T10_HOLDOUT.md](../tasks/T10_HOLDOUT.md) |
| `results/t09-validation-seed42/predictions.csv` | `0e037dd78a05fcf4d81b200e794974224a8d5dae1be67a13c069d829089f0635` | `results/feature-study-all-v1/metadata.json` |
| `results/t06-cv-seed42/predictions.csv` | `97a5d4978c732bf7aeb5fc49de797806cec9d569056fa558cfec7dc9b17cf849` | `results/feature-study-all-v1/metadata.json` |

### A.2. Kiểm tra các kết quả đã lưu và chạy lại thí nghiệm

Các lệnh dưới đây chạy từ thư mục gốc của repo. `$MEDICAL_DATA_DIR` là đường dẫn tuyệt đối chứa bốn tệp nguồn đúng phiên bản ở Mục A.1. Các kết quả đã lưu trong `results/` là đầu vào để dựng lại biểu đồ và đối chiếu RQ3. Xem [hồ sơ nguồn Cleveland/Pima](../tasks/T03_DATA_SOURCES.md) và [hồ sơ nguồn ILPD/CKD](../tasks/T05_DATA_SOURCES.md).

**Kiểm thử và chạy ứng dụng hiện hành**

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.txt
report_demo_dir=$(mktemp -d)
MEDICAL_HISTORY_DB="$report_demo_dir/tests.db" \
  .venv/bin/python -B -m unittest discover -s tests -q

MEDICAL_HISTORY_DB="$report_demo_dir/demo.db" MEDICAL_MODEL_RUN=results/t06-cv-seed42 \
  .venv/bin/python -B -m flask --app app run --host 127.0.0.1 --port 5000
```

**Đối chiếu kết quả V1 đã lưu**

```bash
sha256sum results/t06-cv-seed42/predictions.csv \
  results/t09-validation-seed42/predictions.csv \
  results/t10-test-seed42/metrics.csv \
  results/t10-test-seed42/predictions.csv
```

Đối chiếu bốn giá trị với Mục A.1. Để tái lập T06/T09 V1 từ dữ liệu gốc, dùng ảnh chụp mã `b24a03c` ở thư mục tạm vì `scripts.validate_ablation` của checkout hiện tại gọi hệ luật mờ liên tục. T10 là mốc holdout lịch sử, được kiểm tra qua tệp đã lưu và 17 mã băm phương pháp gắn với đường dẫn ở `b24a03c`. [Hồ sơ T10](../tasks/T10_HOLDOUT.md) · [Bảng ánh xạ khi tái cấu trúc](../STATUS.md#tái-cấu-trúc-thư-mục-mã-nguồn)

```bash
report_v1_dir=$(mktemp -d)
git archive b24a03c | tar -xf - -C "$report_v1_dir"
(
  cd "$report_v1_dir" || exit
  uv venv --python 3.12 .venv
  uv pip sync --python .venv/bin/python requirements.txt
  .venv/bin/python -B -m scripts.train --dataset all --seed 42 --data-dir "$MEDICAL_DATA_DIR"
  .venv/bin/python -B -m scripts.validate_ablation --data-dir "$MEDICAL_DATA_DIR"
)
```

**Tái lập nghiên cứu phát triển và biểu đồ V2**

Ghi kết quả mới vào thư mục riêng. Lệnh dựng biểu đồ dưới đây dùng số đếm holdout V1 đã công bố để vẽ lại Hình 4.2. Các bước chọn biến, PCA, huấn luyện và chọn ngưỡng dựa trên tập phát triển. `results/feature-study-all-v1/metadata.json` · [Bằng chứng V2](../v2/STATUS.md)

```bash
report_repro_dir=$(mktemp -d)
.venv/bin/python -B -W error -m scripts.v2_train_summary \
  --cleveland "$MEDICAL_DATA_DIR/processed.cleveland.data" \
  --pima "$MEDICAL_DATA_DIR/diabetes.arff" \
  --out-dir "$report_repro_dir/v2-artifacts"
.venv/bin/python -B -W error -m scripts.v2_cleveland_ab \
  --cleveland "$MEDICAL_DATA_DIR/processed.cleveland.data" \
  --seed 42 --run-id v2-cleveland-ab-seed42 \
  --results-dir "$report_repro_dir" --artifacts-dir "$report_repro_dir/v2-artifacts"
.venv/bin/python -B -W error -m scripts.v2_build_charts \
  --cleveland-folds "$report_repro_dir/v2-artifacts/v2_cleveland_ab_folds.csv" \
  --cleveland-summary "$report_repro_dir/v2-artifacts/v2_cleveland_ab_summary.json" \
  --train-labels "$report_repro_dir/v2-artifacts/v2_train_labels.csv" \
  --train-missing "$report_repro_dir/v2-artifacts/v2_train_missing.csv" \
  --charts-dir "$report_repro_dir/charts" --artifacts-dir "$report_repro_dir/v2-artifacts"

OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m scripts.pca_feature_audit \
  --cleveland "$MEDICAL_DATA_DIR/processed.cleveland.data" \
  --pima "$MEDICAL_DATA_DIR/diabetes.arff" \
  --ilpd "$MEDICAL_DATA_DIR/Indian Liver Patient Dataset (ILPD).csv" \
  --ckd "$MEDICAL_DATA_DIR/data.csv" \
  --output "$report_repro_dir/pca-train-seed42"
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m scripts.feature_study \
  --stage all --dataset all --data-dir "$MEDICAL_DATA_DIR" \
  --output "$report_repro_dir/feature-study-all-v1"
```

### A.3. Bản đồ tài liệu chi tiết trong kho nghiên cứu

- **Đặc tả & Nhật ký nghiệm thu:** [AGENTS.md](../../AGENTS.md) · [docs/SPEC.md](../SPEC.md) · [docs/TASKS.md](../TASKS.md) · [docs/STATUS.md](../STATUS.md) · [docs/v2/SPEC.md](../v2/SPEC.md) · [docs/v2/STATUS.md](../v2/STATUS.md) · [docs/v2/REVIEW.md](../v2/REVIEW.md)
- **Hồ sơ từng mốc V1:** [T03](../tasks/T03_DATA_SOURCES.md) · [T04](../tasks/T04_DATA_PIPELINE.md) · [T05](../tasks/T05_DATA_SOURCES.md) · [T06](../tasks/T06_TRAINING.md) · [T07](../tasks/T07_RULES.md) · [T09](../tasks/T09_VALIDATION.md) · [T10](../tasks/T10_HOLDOUT.md) · [T12](../tasks/T12_ERROR_ANALYSIS.md) · [T13](../tasks/T13_DEMO.md)
- **Báo cáo thành phần & Tài liệu bảo vệ:** [BAO_CAO_DU_AN.md](BAO_CAO_DU_AN.md) · [GHI_CHU_CAI_TIEN_BAO_CAO.md](GHI_CHU_CAI_TIEN_BAO_CAO.md) · [PCA_BA_DAC_TRUNG.md](PCA_BA_DAC_TRUNG.md) · [KET_QUA_NGHIEN_CUU_DAC_TRUNG_VA_LUAT.md](KET_QUA_NGHIEN_CUU_DAC_TRUNG_VA_LUAT.md) · [GHI_CHU_BAO_VE.md](GHI_CHU_BAO_VE.md) · [VAN_DAP_BAO_VE.md](VAN_DAP_BAO_VE.md)

---

## PHỤ LỤC B. CHECKLIST CHUYỂN TỪ BẢN NHÁP SANG BẢN NỘP CHÍNH THỨC

- [ ] Điền đầy đủ thông tin trang bìa (họ tên sinh viên, MSSV, GVHD, tên học phần/khoa, ngày nộp).
- [x] Bổ sung ảnh V2 cho Trang chủ, Ca 5 Pima, Thực nghiệm, đặt lịch `201/409` và Trợ lý. Đặt kết quả Ca 5 V1 cạnh kết quả mờ liên tục trong Chương 7.
- [ ] Tập trình bày đổi vai 5–7 phút, ghi giờ công, để partner tự kiểm trợ lý với SQLite tạm và tập demo có trợ lý. Ghi kết quả vào [docs/v2/STATUS.md](../v2/STATUS.md).
- [ ] Cập nhật lời thoại Ca 5 Pima trong [GHI_CHU_BAO_VE.md](GHI_CHU_BAO_VE.md) nếu trình bày trực tiếp trên phiên bản luật mờ liên tục hiện hành (`14,3% → 18,6%` thay vì mốc V1 `14,3% → 57,1%`).
- [ ] Xuất định dạng Word (`.docx`) hoặc LaTeX (`.pdf`) theo quy chuẩn trình bày của khoa (căn lề, đánh số bảng/hình tự động, mục lục và danh mục hình/bảng).
