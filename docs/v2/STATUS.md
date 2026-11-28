# Trạng thái giai đoạn 2

**Ngày 25/11/2026, nhóm chốt bàn giao website demo vào cuối ngày 3.** Ngày 4 dành cho trợ lý hội thoại nếu có thêm thời gian và luồng trực tiếp đã chạy đạt. Sản phẩm phục vụ ba học phần bằng một kịch bản chung gồm đọc chỉ số, giải thích suy luận, xem bằng chứng thực nghiệm và đặt lịch mẫu. “Ngày 1” là ngày nhóm bắt đầu triển khai. [Kế hoạch đã duyệt](../reports/KE_HOACH_PHAT_TRIEN_3_4_NGAY.md)

| Hạng mục | Trạng thái | Bằng chứng hoặc việc tiếp theo |
|---|---|---|
| Website và suy luận V1 | Đã kiểm tra lại. Bốn nhóm chạy ML, Cleveland và Pima có luật đích. Có lịch sử SQLite và sáu ca demo tự tạo | Bộ kiểm thử đạt 50/50 trên DB tạm. [Ca demo](../tasks/T13_DEMO.md) |
| Kết quả nghiên cứu V1 | Đã có mô hình và bảng CV cục bộ. Đối chiếu SHA-256 khớp 17/17 tệp phương pháp và tệp mô hình với khóa T10 | [Khóa V1](../../manifests/t10_lock.json) · [Kết quả CV](../tasks/T06_TRAINING.md) · [Kết quả holdout đã công bố](../REVIEW.md) |
| Dữ liệu và thư viện cho V2 | **V2-01 đã đạt (`41e995e`).** Đã ghim `pandas==3.1.1` và `matplotlib==3.11.2` cùng dependency vào `requirements.txt` (19 gói). Đã đối chiếu SHA-256 nguồn Cleveland và Pima ngoài repo khớp `t03`/`t04` và xuất bảng nhãn, missing trên train trước điền thiếu | [Summary JSON](artifacts/v2_train_summary.json) · [Bảng nhãn](artifacts/v2_train_labels.csv) · [Bảng missing](artifacts/v2_train_missing.csv) · [Hồ sơ nguồn](../tasks/T03_DATA_SOURCES.md) |
| Thực nghiệm Cleveland V2 | **V2-04 đã đạt (`abfd2e8`).** Chạy trên đúng 242 ID train, 5 fold seed 42, Gaussian NB (không chạm holdout T10). Mốc A khớp T06 (`0,5868 ± 0,0263`, lệch `0,0`). B (`+thalach`) đạt `0,6164 ± 0,0768` (`ΔF1 = +0,0296`, `4W/1L/0T`, fold 5 giảm `-0,0836`, FP `38→38`, FN `49→44`). Kết luận: cải thiện trung bình nhưng dao động fold tăng mạnh và `thalach` cần nghiệm pháp gắng sức → chưa đưa vào luồng suy luận khi chưa đánh giá độc lập | [Script A/B](../../scripts/v2_cleveland_ab.py) · [Bảng 5 fold](artifacts/v2_cleveland_ab_folds.csv) · [Tóm tắt JSON](artifacts/v2_cleveland_ab_summary.json) · [Giao thức](SPEC.md#thực-nghiệm-cleveland) |
| Trang giới thiệu, kiến thức, đồ thị và đặt lịch | **V2-02 (`5a184ea`), V2-03 (`dd281ad`), V2-05 (`b695544`) đạt; V2-06 (`4e7d68e`) đạt phần kỹ thuật tích hợp E2E.** Toàn bộ luồng ngày 3 chạy thông từ Trang chủ → Kiến thức → Suy luận 4 nhóm → Thực nghiệm 3 đồ thị → Đặt lịch 201/409 + khởi động lại Flask trên DB tạm (`111/111` test, 94 liên kết nội bộ hợp lệ). Còn mở 2 hạng mục con người của V2-06 (tập đổi vai 5–7 phút và ghi giờ thực tế) | [Kiểm thử E2E](../../tests/test_v2_integration_e2e.py) · [Kịch bản demo](DEMO_SCRIPT.md) · [Phiếu nghiệm thu](REVIEW.md) |
| Trợ lý hội thoại | **V2-07 đạt phần kỹ thuật khi kiểm lại ngày 28/11.** Đã sửa lỗi lượt tải lại giờ cũ mở khóa một lượt xác nhận mới (`cc3dcd6`). | Partner chạy lại hai luồng trên DB tạm và ghi kết quả. Hai thành viên tập demo có trợ lý. [Bằng chứng kiểm lại](#kiểm-lại-v2-07) · [Phiếu nghiệm thu](REVIEW.md) |

## Nhân lực và quyết định

- **Bạn** phụ trách hệ chuyên gia, giao diện, lịch hẹn và tích hợp. **Partner** phụ trách dữ liệu, phân tích bằng pandas, mô hình và biểu đồ Matplotlib. Hai người đổi vai một lượt khi tập vấn đáp.
- Ngân sách là **ước lượng** 5–6 giờ/người/ngày, tương ứng 30–36 giờ công cho ba ngày, 40–48 giờ công nếu làm đủ bốn ngày. Giờ thực tế sẽ ghi cuối từng ngày.
- Dùng Flask, SQLite và NumPy hiện có. Chuyên gia, ca nhập và lịch hẹn dùng dữ liệu minh họa. Kết quả hiệu năng lấy từ dữ liệu nghiên cứu thật. MySQL và kết nối lịch phòng khám thật để sau đợt demo. Bài socket của Chapter 6 là phần điểm khuyến khích nếu còn thời gian. [Phạm vi đã duyệt](../reports/KE_HOACH_PHAT_TRIEN_3_4_NGAY.md)
- Nếu hết ngày 1 vẫn thiếu đúng nguồn Cleveland, ghi rõ đầu vào còn thiếu, tiếp tục phần Python và vấn đáp bằng bảng CV V1. Giữ thí nghiệm Cleveland ở trạng thái chờ nguồn cho đến khi tái lập được mốc A.
- **Ranh giới logic suy luận sau `5022057`:** Động cơ luật hiện chạy mờ liên tục (`base_cf = 0,35`, `bmi_elevated = [25, 32]`), nên Ca 5 Pima (`glucose=90, bmi=26, age=45`) trả `14,3%` ML, `5,0%` luật, `18,6%` kết hợp (khác mốc V1 khóa tại `b24a03c` là `14,3% / 50,0% / 57,1%`). UI và bảng thuật ngữ nêu rõ sự tách biệt này; các số holdout V1 (`FN 30 → 14`, `FP 19 → 31`) vẫn chỉ gắn với phiên bản V1 đã khóa.

## Sổ bàn giao

| Mốc | Kiểm tra và bằng chứng | Kết quả | Bước tiếp |
|---|---|---|---|
| 25/11, đối chiếu nền V1 tại `f189b3e` | Chạy `.venv/bin/python -B -m unittest discover -s tests -q` với `MEDICAL_HISTORY_DB` trỏ vào thư mục tạm. Đối chiếu SHA-256 theo `docs/t10_lock.json` | 50/50 đạt và các mã kiểm tra nêu trên khớp | Bắt đầu phần dữ liệu và luồng website theo [TASKS](TASKS.md) |
| 25/11, V2-00 tại `6ebd587` | Đọc thay đổi của kế hoạch và bốn tệp SSTR, đối chiếu bảng, mốc, mã task và 44 liên kết nội bộ bằng Python. Chạy `git diff --cached --check` trước commit | Đạt nghiệm thu tài liệu. Các task triển khai V2-01 đến V2-07 còn mở | Partner bắt đầu V2-01. Bạn bắt đầu V2-02 và thiết kế lịch hẹn cho V2-03 |
| 27/11, V2-01 tại `41e995e` | Chạy `.venv/bin/python -B -W error -m scripts.v2_train_summary` với Cleveland (`a74b7efa...`) và Pima (`4eddd5b2...`) trong thư mục tạm, đối chiếu `diff -ru` giống từng byte. Tái tạo `uv pip sync requirements.txt` (19 gói, `pandas==3.1.1`, `matplotlib==3.11.2`) trên venv sạch và chạy `MEDICAL_HISTORY_DB=<tmp> .venv/bin/python -B -m unittest discover -s tests -q`. [Script](../../scripts/v2_train_summary.py) · [Test](../../tests/test_v2_data_summary.py) · [Artifacts](artifacts/v2_train_summary.json) | Đạt (63/63 test pass). Cleveland train: 242 mẫu (131 âm, 111 dương; 0 missing trên `age, bp, chol, thalach`). Pima train: 614 mẫu (400 âm, 214 dương; missing trước điền thiếu: `glucose` 4/614 và `bmi` 10/614 đều từ sentinel 0, `age` 0/614) | Triển khai V2-02 (trang chủ, kiến thức, điều hướng) |
| 27/11, V2-02 tại `5a184ea` | Chạy `node --check medical_expert/web/static/workspace.js`, `git diff --check`, `MEDICAL_HISTORY_DB=<tmp> .venv/bin/python -B -m unittest discover -s tests -q` và kiểm tra Chrome headless CDP (1280–390px, sáng/tối, skip-link, hash phụ `#knowledgeMeasurements`, `Xem toàn trang`, Ca 5, Ca thiếu dữ kiện, Ca ngoài miền, 4 nhóm bệnh, nạp lại từ lịch sử). [Template](../../medical_expert/web/templates/index.html) · [JS](../../medical_expert/web/static/workspace.js) · [Test](../../tests/test_v2_navigation_ui.py) | Đạt (69/69 test pass, 0 lỗi console Chrome, masthead 390px cao 89px = 10,6% viewport). Ca 5 hiện hành (mờ liên tục `5022057`) cho `14,3% ML / 5,0% luật / 18,6% kết hợp`; Ca ngoài miền trả 400 không ghi lịch sử | Triển khai V2-03 (đặt lịch trực tiếp SQLite và API `/api/experts`, `/api/appointments`) |
| 27/11, V2-03 tại `dd281ad` | Chạy `node --check medical_expert/web/static/workspace.js`, `git diff --check`, `MEDICAL_HISTORY_DB=<tmp> .venv/bin/python -B -m unittest discover -s tests -q`, stress test đa tiến trình (4–8 tiến trình đua cùng `slot_id`, nâng cấp DB V1 giữ `history`) và Chrome headless CDP kèm khởi động lại tiến trình Flask trên cùng DB tạm. [Appointments](../../medical_expert/web/appointments.py) · [API](../../medical_expert/web/app.py) · [Test](../../tests/test_v2_appointments.py) | Đạt (80/80 test pass). Đua đồng thời trả đúng một 201 và các yêu cầu còn lại 409 với đúng 1 hàng `appointments`; sau khởi động lại Flask, mã hẹn vẫn tra được (`200`), giờ đã đặt biến mất khỏi giờ trống và lịch sử suy luận còn nguyên; chuyên gia số 5 hiện trạng thái hết giờ | Triển khai V2-04 (đối chứng A/B Cleveland 3 vs 4 đặc trưng với `thalach`) |
| 27/11, V2-04 tại `abfd2e8` | Chạy `.venv/bin/python -B -W error -m scripts.v2_cleveland_ab --cleveland /tmp/mes_v2_raw/processed.cleveland.data --seed 42 --run-id v2-cleveland-ab-seed42`, đối chiếu lặp 2 lần khớp từng byte (`results/v2-cleveland-ab-seed42/predictions.csv` 484 dòng OOF = 242 × 2, `split` ghi `cv_fold_1..5`), đối chiếu A với T06 (`max_abs_diff=0.0`), và chạy `MEDICAL_HISTORY_DB=<tmp> .venv/bin/python -B -m unittest discover -s tests -q`. [Script](../../scripts/v2_cleveland_ab.py) · [Test](../../tests/test_v2_cleveland_ab.py) · [Bảng 5 fold](artifacts/v2_cleveland_ab_folds.csv) · [Tóm tắt JSON](artifacts/v2_cleveland_ab_summary.json) | Đạt (90/90 test pass). A: F1 `0,5868 ± 0,0263`, recall `0,5589`, OOF FP=38/FN=49. B (`+thalach`): F1 `0,6164 ± 0,0768`, recall `0,6036`, OOF FP=38/FN=44. Chênh cặp `B − A = +0,0296` (`4W/1L/0T`, fold 5 `-0,0836`, std tăng ~3×). Chưa đưa B vào suy luận khi chưa đánh giá độc lập | Triển khai V2-05 (dựng 3 biểu đồ pandas/Matplotlib và tích hợp mục Thực nghiệm trên website) |
| 27/11, V2-05 tại `b695544` | Chạy `.venv/bin/python -B -W error -m scripts.v2_build_charts`, đối chiếu số liệu trên cả 3 hình với CSV nguồn (`KNN 0,6655 ± 0,0644`, `majority 0,0000`, Pima holdout V1 `FN 30→14`, `FP 19→31`, `F1 0,495→0,640`, Cleveland Fold 1 `0,6364→0,7111`, Fold 5 `0,5714→0,4878`, OOF `FP 38→38`, `FN 49→44`), kiểm thử chế độ `--v1-only`, chạy `MEDICAL_HISTORY_DB=<tmp> .venv/bin/python -B -m unittest discover -s tests -q` và Chrome headless CDP (1280px dark, 390px sticky table, kiểm ảnh PNG trực tiếp). [Script](../../scripts/v2_build_charts.py) · [Manifest](artifacts/v2_charts_manifest.json) · [Test](../../tests/test_v2_charts.py) | Đạt (106/106 test pass, 3 PNG tải chuẩn `naturalWidth > 0`, chữ tiếng Việt rõ không đè nhãn, 0 lỗi console, hỗ trợ dự phòng V1-only khi thiếu Cleveland) | Chạy kiểm tra tích hợp V2-06 (trọn luồng demo 5–7 phút trên DB tạm, đối chiếu phiếu nghiệm thu) |
| 27/11, V2-06 (phần kỹ thuật) tại `4e7d68e` | Chạy `MEDICAL_HISTORY_DB=<tmp> .venv/bin/python -B -m unittest discover -s tests -q` (`111/111` pass + 5/5 fallback không có `t06`), kiểm tra 94 liên kết nội bộ trong `docs/v2/*.md` (`0` hỏng), `node --check`, `git diff --check`, và Chrome headless CDP trọn luồng ngày 3 (1280px sáng/tối/`Xem toàn trang` + 390px tất cả 6 view, chạy đúng đoạn đua 201/409 trong [DEMO_SCRIPT](DEMO_SCRIPT.md), khởi động lại Flask giữ mã hẹn và 4 dòng `history`, 0 lỗi console nhờ favicon SVG nội tuyến). [Test E2E](../../tests/test_v2_integration_e2e.py) · [Kịch bản demo](DEMO_SCRIPT.md) | **Đạt phần kỹ thuật tích hợp** (`111/111` test, `0` lỗi console/HTTP). **Giữ mở phần con người của V2-06:** hai sinh viên tự tập demo đổi vai 5–7 phút và ghi giờ công thực tế theo mục 7 của [DEMO_SCRIPT](DEMO_SCRIPT.md) | Triển khai V2-07 (trợ lý hội thoại có hướng dẫn tiếng Việt, dùng chung API suy luận & đặt lịch) |
| 27/11, V2-07 (phần kỹ thuật) tại `ab3f9c4` | Chạy `MEDICAL_HISTORY_DB=<tmp> .venv/bin/python -B -m unittest discover -s tests -q`, `node --check` cho hai tệp JavaScript và chạy thử Chrome headless 1280px/390px với SQLite tạm. [Kiểm thử trợ lý](../../tests/test_v2_assistant.py) · [Kịch bản demo](DEMO_SCRIPT.md#8-lượt-tập-có-trợ-lý-ngày-4) | **115/115 đạt.** Ca 5 trùng toàn bộ trace với form, mở chi tiết giữ nguyên số dòng lịch sử. Xác nhận rõ tạo một lịch, câu hỏi và đổi ý tạo 0 lịch. 409 tải lại giờ và yêu cầu xác nhận mới. Mã vẫn tra được sau khi khởi động lại Flask. Lượt thử có 3 dòng suy luận và 3 lịch gồm 2 lịch qua trợ lý và 1 lịch do yêu cầu cạnh tranh. | Partner kiểm tra độc lập và tập demo có trợ lý. V2-06 còn chờ lượt tập đổi vai và giờ công thực tế. |
| 27/11, kiểm tra bản bàn giao `027ad69` | Giải nén `git archive 027ad69` vào thư mục tạm, chạy lại toàn bộ kiểm thử và chạy Chrome 1280px/390px từ bản này. Dùng `MEDICAL_MODEL_RUN` trỏ tới artifact T06 cục bộ cho lượt Chrome. | **115/115 đạt** khi bản sao dùng fixture cho các bài thử cần mô hình. Lượt Chrome với T06 đạt cả suy luận, đặt lịch và tra mã sau khi khởi động lại. | [Chuẩn bị artifact trên máy demo](DEMO_SCRIPT.md#1-chuẩn-bị-trước-khi-trình-bày-chỉ-dùng-db-tạm) |
| 28/11, kiểm lại V2-07 tại `cc3dcd6` | Chạy hồi quy với lần tải giờ của màn Chuyên gia trả chậm sau 409, chạy bộ test và đối chiếu hai luồng trên Chrome. [Lệnh và kết quả từng bước](#kiểm-lại-v2-07) | **115/115 đạt.** Chrome 1280×900 và 390×844 cùng cho trace ca 5 khớp form, đúng số lịch qua các bước 201/409 và tra lại mã sau khởi động. | Partner tự kiểm và ghi phiếu nghiệm thu. Hai thành viên tập lượt demo ngày 4. [Kịch bản V2-07](DEMO_SCRIPT.md#8-lượt-tập-có-trợ-lý-ngày-4) |

Mỗi task hoàn thành thêm một dòng với mã task, commit, lệnh đã chạy, kết quả và đường dẫn bằng chứng. Ghi số giờ thực tế khi tổng kết ngày. Bất kỳ kết quả V2 nào bị mất hiệu lực cần được ghi ở đây cùng lý do và các bảng hoặc hình bị ảnh hưởng trước khi sửa.

## Kiểm lại V2-07

Ngày 28/11/2026, mỗi lượt Chrome 157 headless qua DevTools dùng một SQLite tạm mới và mô hình tại `results/t06-cv-seed42`. Hai lượt thực hiện trực tiếp trên form, giao diện trợ lý và giao diện tra mã. Đối chiếu phản hồi HTTP và đếm bản ghi sau từng thao tác theo [kịch bản ngày 4](DEMO_SCRIPT.md#8-lượt-tập-có-trợ-lý-ngày-4).

| Kiểm tra | Kết quả ở cả 1280×900 và 390×844 |
|---|---|
| Pima ca 5 trên form và trợ lý | Hai phản hồi 200 có cùng toàn bộ `trace`, gồm luật `PIMA_TARGET_01` và điểm ML 14,3%, luật 5,0%, kết hợp 18,6%. Sau khi mở chi tiết từ trợ lý, `history` vẫn có 2 bản ghi. |
| Nhập sai và trường chưa biết | Tuổi `45,5` và cholesterol `900` đều được hỏi lại, mỗi lần phát sinh 0 request suy luận và 0 dòng `history`. Tuổi sửa thành `45` và BMI từ `25` thành `26` trước khi chạy. Chọn **Chưa biết** ở ca Tim mạch gửi `chol: null`. Chi tiết hiện fact luật **Chưa biết**, còn ML dùng trung vị train và cho điểm 55,4%. |
| Kiến thức trong trợ lý | Câu hỏi về glucose OGTT mở được liên kết tới phần nhận biết tên phép đo. |
| Hỏi cách xác nhận, đổi ý, xác nhận | Câu hỏi và **Đổi ý / Hủy** phát sinh 0 POST đặt lịch, giờ vẫn chọn được và DB có 0 lịch. Xác nhận giờ đó trả 201, tạo đúng 1 bản ghi. |
| Cạnh tranh cùng giờ | Hai yêu cầu đồng thời nhận một 201 và một 409, đưa tổng số lịch lên 2. Trợ lý xác nhận giờ vừa bị lấy nhận 409, bỏ giờ đó khỏi danh sách. Sau khi chọn giờ khác, số lịch vẫn là 2. Xác nhận giờ mới trả 201, đưa tổng lên 3. |
| Khởi động lại Flask | Tra mã đầu tiên qua trợ lý trả 200 trên cùng DB tạm. Cuối lượt có 3 bản ghi `history`, 3 bản ghi `appointments` và 0 ngoại lệ JavaScript trên trang. |

Kiểm thử hồi quy trì hoãn đồng bộ màn Chuyên gia sau 409 cho đến khi lượt xác nhận giờ mới đang chờ. Bản cũ mở khóa nhầm nút **Cuộc thoại mới**. Bản sửa giữ nút này và thao tác **Đổi ý / Hủy** bị khóa cho đến khi lượt xác nhận mới xử lý xong. Test thất bại trước bản sửa và đạt sau bản sửa. [Kiểm thử trợ lý](../../tests/test_v2_assistant.py) · [Kiểm thử cạnh tranh và khởi động lại](../../tests/test_v2_appointments.py)

Chạy từ gốc repo để tái kiểm bộ test và mở Flask với một DB riêng cho trình duyệt.

```bash
audit_dir=$(mktemp -d)
MEDICAL_HISTORY_DB="$audit_dir/test.sqlite" TMPDIR="$audit_dir" \
  .venv/bin/python -B -m unittest discover -s tests -p test_v2_assistant.py -k requires_explicit_confirmation -v
MEDICAL_HISTORY_DB="$audit_dir/test.sqlite" TMPDIR="$audit_dir" \
  .venv/bin/python -B -m unittest discover -s tests -q
node --check medical_expert/web/static/assistant.js
node --check medical_expert/web/static/workspace.js
git diff --check

printf '%s\n' "$audit_dir/demo.sqlite"
MEDICAL_HISTORY_DB="$audit_dir/demo.sqlite" MEDICAL_MODEL_RUN=results/t06-cv-seed42 \
  .venv/bin/python -B -m flask --app app run --host 127.0.0.1 --port 0
```

Mở URL loopback Flask in ra. Dùng URL đó cho `DEMO_URL` khi chạy lệnh cạnh tranh ở mục 5 của kịch bản. Trong terminal thứ hai, thay giá trị `DEMO_DB` bằng đường dẫn SQLite vừa in để kiểm đếm trên DB đang chạy.

```bash
DEMO_DB=/duong/dan/den/demo.sqlite .venv/bin/python -B - <<'PY'
import os
import sqlite3
from pathlib import Path

path = Path(os.environ["DEMO_DB"]).resolve()
with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
    for table in ("history", "appointments"):
        count = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(table, count)
PY
```
