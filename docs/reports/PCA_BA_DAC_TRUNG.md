# Ba đặc trưng hiện tại đại diện được bao nhiêu cho dữ liệu gốc?

Trong cả bốn bộ, ba đầu vào của ứng dụng đều khác ít nhất một biến so với bộ ba đứng đầu về khả năng tái tạo các cột gốc. Pima gần nhất, xếp thứ 3/56, kém bộ dẫn đầu 1,32 điểm phần trăm. Thí nghiệm này chỉ đo phương sai trong các đầu vào. Muốn kết luận về khả năng phát hiện bệnh cần một phép so sánh có sử dụng nhãn.

## Ba thành phần chính và các biến đóng góp nhiều nhất

PCA được khớp trên toàn bộ phần phát triển của từng bộ. Tỷ lệ ở cột thứ ba là tổng phương sai do ba thành phần chính giải thích. Ba tên biến ở cột kế tiếp được xếp theo đóng góp vào cả ba thành phần, có trọng số theo phương sai của từng thành phần.

| Bộ | Ca phát triển / số cột gốc | Phương sai của 3 PC | Ba biến đóng góp nhiều nhất | Biến trùng với ứng dụng |
|---|---:|---:|---|---|
| Tim · Cleveland | 242 / 13 | 43,57% | Giới tính, chỉ báo đường huyết lúc đói vượt ngưỡng, nhịp tim tối đa khi gắng sức | 0/3 |
| Tiểu đường · Pima | 614 / 8 | 61,65% | BMI, tuổi, số lần mang thai | 2/3 · BMI và tuổi |
| Gan · ILPD | 456 / 10 | 62,43% | ALT (SGPT), AST (SGOT), albumin | 1/3 · albumin |
| Thận · CKD | 320 / 24 | 41,63% | Hematocrit (PCV), hemoglobin, tình trạng đái tháo đường | 0/3 |

## Tái tạo toàn bộ đầu vào khi chỉ biết ba cột gốc

Kiểm tra tất cả 2.486 tổ hợp. Trong mỗi bộ, cùng một bộ ba được đánh giá trên đúng năm fold phát triển đã khóa. Bảng xếp hạng dùng tỷ lệ phương sai tái tạo ngoài fold, gộp các sai số bình phương trên cả năm fold. Tỷ lệ bao gồm cả ba biến đầu vào trong đối tượng tái tạo.

| Bộ | Bộ ba hiện tại | Tái tạo ngoài fold | Hạng hiện tại | Bộ ba đứng đầu | Tái tạo ngoài fold |
|---|---|---:|---:|---|---:|
| Tim | Tuổi, huyết áp lúc nghỉ, cholesterol | 25,48% | 222/286 | Tuổi, giới tính, mức chênh xuống đoạn ST khi gắng sức so với lúc nghỉ (`oldpeak`) | 30,65% |
| Tiểu đường | Glucose, BMI, tuổi | 49,11% | 3/56 | Insulin, BMI, tuổi | 50,44% |
| Gan | Bilirubin toàn phần, albumin, tuổi | 47,34% | 42/120 | Bilirubin trực tiếp, AST, albumin | 58,10% |
| Thận | Creatinine, huyết áp, tuổi | 18,22% | 1.767/2.024 | Natri, kali, hematocrit | 29,01% |

Ba biến đóng góp lớn cho PCA có thể mang thông tin trùng nhau. Ví dụ ở Gan, ba biến đứng đầu về đóng góp là ALT, AST và albumin. Khi dùng chính bộ ba này để tái tạo dữ liệu, tỷ lệ đạt 43,94%. Dùng bilirubin trực tiếp, AST và albumin đạt 58,10%.

- **Tiểu đường.** Insulin thiếu ở 299/614 ca phát triển và glucose thiếu ở 4/614 ca. Điểm tái tạo được tính trên ma trận sau điền thiếu. Chênh lệch nhỏ giữa hai bộ ba cần được đọc cùng mức thiếu này.
- **Thận.** Nếu tính điểm cho từng fold rồi lấy trung bình cộng với trọng số bằng nhau, bộ ba dẫn đầu đổi thành tế bào mủ trong nước tiểu (`pc`), hemoglobin và tình trạng đái tháo đường, đạt 29,24% theo cách tính này. Thứ hạng dẫn đầu nhạy với cách gộp điểm.
- **Độ chính xác dự đoán bệnh.** Quá trình xếp hạng không đọc nhãn bệnh. Kết quả cao thể hiện khả năng xấp xỉ các đầu vào. Hạng nhất được chọn trên cùng năm fold đã dùng để so các tổ hợp, nên đây là một kết quả thăm dò trong mẫu phát triển.

## Cách tính và tái lập

1. Kiểm tra SHA-256 của bản Cleveland, Pima, ILPD và CKD so với manifest. Chỉ phân tích các dòng thuộc `train_ids` sau loại trùng. Nhãn và dòng holdout không tham gia tính toán. Dùng seed và năm fold sẵn có trong [manifest T04](../../manifests/t04_split_manifest.json) và [manifest T05](../../manifests/t05_split_manifest.json).
2. Điền biến số bằng trung vị và biến phân loại bằng giá trị phổ biến nhất trong phần fit. Áp dụng quy ước Pima cho số 0 ở glucose, huyết áp, nếp gấp da, insulin và BMI. Số lần mang thai bằng 0 vẫn hợp lệ. [Tài liệu của mlbench](https://search.r-project.org/CRAN/refmans/mlbench/html/PimaIndiansDiabetes.html)
3. Mã hóa one-hot các biến phân loại, gồm các mã `cp`, `restecg`, `slope`, `thal` của Cleveland và `sg`, `al`, `su` của CKD. Trừ trung bình và chia tỷ lệ để mỗi biến gốc có tổng phương sai bằng 1 trên phần fit, kể cả khi một biến tạo nhiều cột one-hot. Kết quả phụ thuộc cách mã hóa, điền thiếu và tỷ lệ đã chọn. [Mô tả biến Cleveland](https://archive.ics.uci.edu/dataset/45/heart+disease) · [Mô tả biến CKD](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)
4. Tính PCA bằng SVD. Với từng biến gốc, cộng bình phương hệ số của các cột mã hóa thuộc biến đó trên PC1–PC3, có trọng số là phương sai của từng PC. Để xếp hạng các bộ ba gốc, dùng hồi quy tuyến tính tái tạo toàn bộ ma trận với hạng tối đa bằng 3. Giới hạn hạng giữ ngân sách ba chiều ngay cả khi chọn biến phân loại nhiều mức.
5. Với điểm ngoài fold, khớp tất cả phép biến đổi và bộ tái tạo trong phần train của từng fold. Áp dụng vào validation rồi tính `1 − tổng sai số bình phương / tổng bình phương khoảng cách tới trung bình train tương ứng`. Nếu cho PCA đọc đủ các biến của từng ca và chỉ giữ ba tọa độ, tỷ lệ tái tạo ngoài fold lần lượt đạt 40,18% (Tim), 60,70% (Tiểu đường), 62,36% (Gan), 36,32% (Thận). Các điểm này khác với tỷ lệ phương sai khớp trên toàn bộ phần phát triển ở bảng đầu.

Để tái lập từ gốc repo, tải các tệp được mô tả trong [hồ sơ Cleveland/Pima](../tasks/T03_DATA_SOURCES.md) và [hồ sơ ILPD/CKD](../tasks/T05_DATA_SOURCES.md), rồi thay bốn đường dẫn nguồn trong lệnh sau.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m scripts.pca_feature_audit \
  --cleveland /path/to/processed.cleveland.data \
  --pima /path/to/diabetes.arff \
  --ilpd "/path/to/Indian Liver Patient Dataset (ILPD).csv" \
  --ckd /path/to/data.csv \
  --output results/pca-train-seed42
```

[Mã phân tích](../../scripts/pca_feature_audit.py) · `results/pca-train-seed42/summary.json` · `results/pca-train-seed42/triplets.csv`
