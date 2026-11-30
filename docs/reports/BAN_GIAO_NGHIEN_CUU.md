# Bàn giao Antigravity — Chọn ba chỉ số đầu vào và đánh giá giá trị của luật chuyên gia

**Bắt đầu với biểu mẫu tiểu đường Pima.** Khi người dùng chỉ nhập ba chỉ số, giữ glucose hay thay bằng insulin sẽ giúp dự đoán nhãn tốt hơn? Bao nhiêu hồ sơ thực sự có đủ ba giá trị? Sau Pima, mở rộng phép chọn biến sang ILPD, Cleveland và CKD, khảo sát PCA trên cả bốn bộ, rồi so sánh ML với ML kết hợp luật trên Cleveland và Pima.

Sản phẩm bàn giao là mã NumPy chạy lại được, kết quả theo từng fold và một báo cáo tiếng Việt có khuyến nghị cho từng bộ. Đợt này là nghiên cứu trên dữ liệu phát triển. Tập test T10 đã dùng cho V1. Việc thay mô hình, luật, ngưỡng hoặc biểu mẫu trong Flask cần một đợt xác nhận độc lập sau khi khóa phương án. [Đặc tả đánh giá](../SPEC.md) · [Trạng thái V1](../STATUS.md) · [Quy ước repo](../../AGENTS.md)

## Chuẩn bị dữ liệu

- Dùng seed 42 và đúng năm fold trong [manifest Cleveland/Pima](../../manifests/t04_split_manifest.json) và [manifest ILPD/CKD](../../manifests/t05_split_manifest.json). Tập phát triển lần lượt có **242, 614, 456 và 320** ID cho Cleveland, Pima, ILPD và CKD. Giữ các tệp nguồn ngoài Git. Nếu thiếu, lấy đúng bản và đúng thành viên trong kho nén theo [hồ sơ T03](../tasks/T03_DATA_SOURCES.md) và [hồ sơ T05](../tasks/T05_DATA_SOURCES.md).
- Kiểm SHA-256 toàn tệp, sau đó lọc theo `train_ids` **trước khi phân tích giá trị hoặc nhãn của dòng**. Hàm `development_data` hiện trả ma trận đủ biến theo thứ tự ID của manifest và bỏ cột nhãn. Để lấy nhãn, đối chiếu SHA nguồn và manifest của T06, rồi ghép `y_true` từ các dòng `split=validation`, `experiment=ml`, `variant=logistic` theo `sample_id`. Kiểm tra đúng một nhãn nhị phân cho mỗi ID. Nếu thiếu T06, đọc nhãn từ dòng nguồn đã qua bộ lọc ID theo ánh xạ trong SPEC. [Dự đoán T06](../../results/t06-cv-seed42/predictions.csv) · [Mã đọc dữ liệu phát triển](../../scripts/pca_feature_audit.py)
- Với hai hướng chọn đầu vào, dùng cùng `new_model("logistic")` của repo, tốc độ học 0,1 và 300 epoch. Ở Pima, số 0 ở `plas, pres, skin, insu, mass` biểu thị thiếu. Số lần mang thai `preg=0` hợp lệ. Mỗi fold học trung vị, mode, tâm và tỷ lệ từ phần huấn luyện. Mã hóa one-hot biến phân loại và chuẩn hóa để mỗi biến gốc có tổng phương sai bằng 1. Đếm mỗi biến gốc là một ô nhập, kể cả khi sinh nhiều cột one-hot. [Cấu hình mô hình](../../medical_expert/ml/runtime.py) · [Quy ước mã hóa đã dùng](PCA_BA_DAC_TRUNG.md)

## RQ2 · Chọn ba chỉ số gốc cho biểu mẫu

Với cùng ba ô nhập và cùng mô hình, cách chọn nào dự đoán tốt hơn và dùng được trên nhiều hồ sơ có đủ dữ kiện hơn? Mỗi lượt fit trên bốn fold và dự đoán fold còn lại. Mỗi hồ sơ có đúng một dự đoán ngoài fold (OOF).

| Phương án | Việc Antigravity cần thực hiện bên trong phần huấn luyện của từng fold |
|---|---|
| Ba biến hiện tại | Cố định đúng bộ ba trong `SCHEMAS`. Trên Pima là `plas, mass, age` tương ứng glucose, BMI và tuổi. |
| Ba biến tái tạo tốt nhất | Thử mọi bộ ba cột gốc trên dữ liệu huấn luyện đã mã hóa. Dùng bộ giải mã tuyến tính hạng tối đa 3 của `reconstruct`, chọn bộ có tổng sai số bình phương tái tạo trên phần fit nhỏ nhất. Dùng ba biến đã chọn để huấn luyện logistic. Bảng hạng cũ gộp cả năm fold chỉ dùng làm mốc lịch sử. |
| Ba biến chọn theo nhãn bằng mRMR | Chọn biến đầu có thông tin tương hỗ với nhãn cao nhất. Mỗi bước kế chọn biến tối đa hóa `I(Xj; y) − trung bình I(Xj; Xs)` trên các biến đã chọn. Ước lượng thông tin tương hỗ bằng bảng tần số. Với biến số, dùng các mốc 25%, 50%, 75% học trên phần fit sau điền thiếu, gộp các mốc trùng. Với biến phân loại, dùng mức gốc. Logistic nhận giá trị số và các cột one-hot theo bộ tiền xử lý chung. |
| Đối chứng riêng cho Pima | Cố định thêm `insu, mass, age` ở cả năm fold để so trực tiếp insulin với glucose. Giữ toàn bộ ID khi tính hiệu năng cho cả hai phương án. |

Nếu hai ứng viên có điểm bằng nhau trong sai số số học, ưu tiên thứ tự cột gốc trong schema. Ghi ba tên biến được chọn ở mỗi fold. Chỉ số chính là **ROC-AUC trung bình qua năm fold**. Báo thêm chênh lệch AUC từng fold so với bộ hiện tại, F1 ở ngưỡng 0,5, số ca bỏ sót và số ca âm bị báo nhầm. Tính **tỷ lệ điền đủ** bằng số hồ sơ validation có cả ba giá trị thật trước điền thiếu chia cho tổng số hồ sơ validation. Báo thêm số fold mỗi biến được chọn, từ 0 đến 5. [Phương pháp mRMR của Peng và cộng sự](https://home.penglab.com/papersall/docpdf/2005_TPAMI_FeaSel.pdf)

**Quyết định cần viết trong báo cáo.** Nêu phương án đáng xác nhận tiếp khi AUC tăng và tỷ lệ điền đủ ít nhất bằng bộ hiện tại. Nếu hai tiêu chí trái chiều, ghi chênh lệch AUC và số hồ sơ điền đủ. Khi các fold chọn các bộ ba khác nhau, điểm OOF đánh giá **quy trình chọn biến**. Để đề xuất ba tên cụ thể, fit lại quy trình đã chọn trên toàn bộ tập phát triển và dành việc chấm bộ ba cố định đó cho dữ liệu mới. Ghi yêu cầu thu thập của từng chỉ số. Chẳng hạn, ở Cleveland, `thalach` cần kết quả nghiệm pháp gắng sức. [Đối chứng Cleveland](../v2/STATUS.md)

Mốc kiểm tra Pima là **299/614** ca thiếu insulin và **4/614** ca thiếu glucose. Điểm tái tạo lịch sử của bộ glucose là **49,11%**, của bộ insulin là **50,44%**. Câu hỏi còn mở là chênh lệch dự đoán nhãn trên cùng các ca. [Bảng tái tạo và số liệu thiếu](PCA_BA_DAC_TRUNG.md)

## RQ1 · Đo quan hệ giữa phương sai PCA và khả năng dự đoán

Khi tăng tỷ lệ phương sai được giữ, ROC-AUC thay đổi ra sao trên từng bộ bệnh? Với mỗi fold, chạy logistic trên đủ biến đã mã hóa làm mốc. Tính SVD trên cùng ma trận huấn luyện. Chọn số thành phần nhỏ nhất có tổng bình phương giá trị suy biến đạt **50%, 70%, 85%, 95%** tổng bình phương cả phổ, lần lượt cho bốn cấu hình. Chiếu validation bằng tâm, tỷ lệ và trục đã học từ train. Hàm `pca()` của đợt cũ chỉ trả ba trục đầu nên runner mới cần tính đủ phổ. [Mã PCA hiện có](../../scripts/pca_feature_audit.py) · [Jolliffe về vai trò dự đoán của thành phần phương sai nhỏ](https://doi.org/10.2307/2348005)

Lưu mức yêu cầu, tỷ lệ phương sai thực đạt và số thành phần của từng fold. Vẽ một hình gồm bốn ô, mỗi ô là đường ROC-AUC theo mức phương sai của một bộ và đường ngang của logistic dùng đủ biến. Giữ cả các mốc dẫn đến cùng số thành phần. Báo mức tăng, giảm hoặc chững lại cùng chênh lệch từng fold. Kết luận từ thí nghiệm này nói về số chiều biểu diễn khi đã có đủ đầu vào.

## RQ3 · So ML và ML kết hợp luật ở cùng mục tiêu độ nhạy

Khi đặt cùng mục tiêu phát hiện ca dương, hệ kết hợp có giảm báo động giả so với ML thuần? Dùng schema và tiền xử lý ba biến V1, Gaussian NB cho Cleveland, KNN với `k=7` cho Pima và các luật V1 đã khóa. Ánh xạ tên trường về `feature_order` của manifest trước khi gọi luật. Luật nhận dữ kiện gốc với giá trị thiếu là chưa biết. Hai phương án dùng cùng mô hình ML đã fit. [Cấu hình V1](../../manifests/t10_lock.json) · [Cách gộp điểm và nhận biết ca có luật](../../scripts/ablation.py)

Trước tiên, tái lập mốc lịch sử T09, chỉ dùng `validation/ablation` và ghép theo ID. Mỗi ô dưới đây ghi **số ca dương phát hiện được / số ca âm bị báo nhầm**. Cột cuối lấy ngưỡng ML cao nhất phát hiện ít nhất số ca dương của cột giữa trên cùng bảng điểm. [Dự đoán T09](../../results/t09-validation-seed42/predictions.csv)

| Bộ | ML ở 0,5 | ML + luật ở 0,5 | ML tại mức phát hiện của hệ kết hợp |
|---|---:|---:|---:|
| Cleveland | 62 / 38 | 77 / 54 | 77 / 52 |
| Pima | 138 / 62 | 166 / 119 | 170 / 114 |

Sau đó chạy phép so sánh mới với **mục tiêu độ nhạy 75%** cho cả hai bộ. Mức này là lựa chọn thiết kế cho đồ án. Mỗi nhóm ID validation trong manifest làm tập chấm đúng một lượt.

1. Dùng fold kế tiếp fold chấm để chọn ngưỡng, sau fold 5 quay về fold 1. Ba fold còn lại dành cho fit tiền xử lý và mô hình. Ví dụ, lượt đầu fit trên fold 3, 4, 5, chọn ngưỡng trên fold 2, rồi chấm fold 1. Tạo lại điểm từ mô hình của lượt này và so hai phương án trong cùng lượt. Mỗi mô hình của T09 đã được fit trên bốn fold.
2. Trên fold chọn ngưỡng, với từng phương án riêng, xếp điểm của các ca dương từ cao xuống và lấy điểm ở vị trí `ceil(0,75 × số ca dương)`, đếm từ 1. Khi dự đoán, dùng `score >= ngưỡng` và nhận toàn bộ trường hợp hòa điểm. Áp chính mô hình và ngưỡng vừa chọn sang fold chấm.
3. Báo kết quả ở ngưỡng 0,5 và ngưỡng đã chọn trên cùng fold chấm. Ghi ngưỡng từng lượt, độ nhạy thực đạt, TP, FP, FN, TN và số ca có luật khớp. Gộp số đếm của năm fold. Nếu độ nhạy thực tế hụt 75%, ghi rõ mức hụt. Chỉ kết luận có lợi rõ về số ca khi hệ kết hợp bắt ít nhất bằng số ca dương của ML và tạo ít báo động giả hơn, ở các mức đạt mục tiêu.

**Ứng dụng cho mô hình gan.** Làm thêm một bảng ILPD với đúng cách chia ba phần trên. So logistic dùng bộ ba hiện tại với logistic chọn ba biến bằng mRMR, đặt mục tiêu độ nhạy **90%**. Fit cả mRMR trên đúng ba fold huấn luyện. Mốc lịch sử của logistic là **293/325** ca dương phát hiện được và **96/131** ca âm báo nhầm khi chọn ngưỡng trên toàn bộ điểm OOF cũ. Câu trả lời cần giao là chênh lệch FP và độ nhạy thực đạt giữa hai phương án trong phép so sánh mới. [Dự đoán T06](../../results/t06-cv-seed42/predictions.csv)

## Chạy lại và nghiệm thu

Tạo runner nghiên cứu `scripts/feature_study.py` với **giao diện cần triển khai** dưới đây. Trỏ `MEDICAL_DATA_DIR` đến thư mục nguồn. Lệnh đầu chỉ cần tệp Pima. Khi đủ bốn nguồn, lệnh thứ hai chạy toàn bộ vào thư mục riêng.

```bash
.venv/bin/python -B -m scripts.feature_study --stage features --dataset pima --data-dir "$MEDICAL_DATA_DIR" --output results/feature-study-pima-v1
.venv/bin/python -B -m scripts.feature_study --stage all --dataset all --data-dir "$MEDICAL_DATA_DIR" --output results/feature-study-all-v1
```

- Mỗi lần chạy xuất `metadata.json`, `metrics.csv`, `predictions.csv` theo SPEC, cùng `fold_details.csv` ghi bộ biến, số thành phần, độ đầy đủ hay ngưỡng tương ứng với từng nhánh. Metadata ghi SHA-256 nguồn và mã chạy, seed, cấu hình, cách gộp điểm và lệnh chạy. Giữ riêng các lần chạy lịch sử. [Schema đầu ra](../SPEC.md)
- Kiểm tra mỗi ID phát triển có đúng một dự đoán ngoài fold cho từng phương án áp dụng, tập ID giữa các phương án trùng nhau, và số đếm tính lại từ dự đoán khớp bảng metric. Dùng fixture tự tạo để kiểm tra trường hợp hòa điểm và kiểm tra rằng thay nhãn fold chấm vẫn cho cùng bộ biến, trục PCA, ngưỡng và điểm dự đoán của chính fold đó. Chạy bộ test với SQLite tạm bằng `MEDICAL_HISTORY_DB="$(mktemp -d)/history.db" .venv/bin/python -B -m unittest discover -s tests -q`.
- Giao báo cáo tại `docs/reports/KET_QUA_NGHIEN_CUU_DAC_TRUNG_VA_LUAT.md`. Mở đầu bằng khuyến nghị cho biểu mẫu Pima. Kèm bảng bộ ba và tỷ lệ điền đủ từng bộ, hình PCA, bảng so sánh luật và bảng ILPD. Mỗi kết luận dẫn tới CSV hoặc JSON của lần chạy. Kết quả bằng hoặc kém mốc hiện tại vẫn hoàn tất thí nghiệm khi các kiểm tra đạt.
- Tại thời điểm bàn giao, script và báo cáo PCA đang ở dạng tệp local chưa được Git theo dõi. Mở đúng checkout và kiểm tra `git status --short` trước khi sửa. Nếu một nguồn thiếu hoặc sai SHA, ghi tên tệp, hash mong đợi và phần bị chặn. Tiếp tục các bộ có nguồn hợp lệ và phần tái lập T09 từ CSV. Khi bàn giao, ghi lệnh đã chạy, kết quả test, đường dẫn báo cáo và phần còn cần dữ liệu độc lập.
