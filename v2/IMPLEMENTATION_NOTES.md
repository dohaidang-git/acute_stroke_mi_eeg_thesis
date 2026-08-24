# V2 implementation notes

## Công việc đã thực hiện

V2 được tạo như một pipeline độc lập dưới `v2/`; code và artifact legacy không bị sửa hoặc ghi đè. Pipeline gồm data contract, raw audit, canonical dataset builder, condition A/B/C, nested LOSO, aggregate statistics, class-conditional domain-shift, clinical error analysis và ERD tùy chọn.

## File chính và lý do

| File/khu vực | Vai trò | Điều xảy ra khi sử dụng |
|---|---|---|
| `configs/data_contract*.yaml` | Freeze schema, event timing, sampling, cleaning và baseline gate | Dataset sai subject/trial/channel/rate/timing sẽ fail trước experiment. |
| `configs/experiments/*.yaml` | Freeze Tangent Logistic, CSP-LDA hoặc MDM, band, inner CV, seed, search grid và inference | Experiment fingerprint đổi khi protocol đổi; fold cũ không được resume nhầm. |
| `src/eeg_benchmark_v2/inventory.py` | Audit EDF/TSV mà không dùng model performance | Sinh subject/channel/event inventory và dừng nếu schema không đúng. |
| `builder.py` và `recording_cleaning.py` | Tạo canonical NPZ -2--6 s, raw hoặc ICA sensitivity | MI classifier có padding filter; output có hash/manifest/QC và không overwrite legacy. |
| `conditions.py` | Recode A/B và full reflection C | `T3/T4`, `T5/T6` được swap đúng; midline giữ nguyên; mapping được kiểm tra bijective. |
| `preprocessing.py` | Filter padded epoch, crop MI 0--4 s, train-only robust scaling | Model luôn nhận 29 x 512; test subject không fit scaler hoặc rejection threshold. |
| `models.py` | Tangent Logistic, CSP-LDA và MDM | Mọi supervised/reference transform được fit trong inner/outer training scope. |
| `evaluation.py` | Inner GroupKFold + outer LOSO + fold artifacts | Mỗi subject có trial IDs, predictions, probabilities, params và full inner scores; resume fail-closed. |
| `statistics.py` | Complete-run validation và paired inference | Không aggregate run thiếu fold hoặc trộn dataset/model/seed/config. |
| `analysis/` | Domain mechanism, clinical errors và ERD | Các phân tích hậu nghiệm không ảnh hưởng confirmatory tuning. |
| `scripts/01...07` | Các gate chạy tuần tự | Có thể kiểm tra output từng giai đoạn trước khi đi tiếp. |
| `scripts/run_core_pipeline.sh` | Orchestrator 01--06 | Chạy toàn bộ core khi người nghiên cứu chủ động gọi; không tự chạy lúc cài đặt. |
| `tests/test_contract_logic.py` | Invariant tests không cần dataset thật | Bắt lỗi config, reflection, recoding, grouped split và crop 512 samples. |

## Quyết định khoa học quan trọng

- Epoch MI được thống nhất là 0--4 s theo event `value=2`; config cũ 0.5--3.5 không được mang sang V2.
- Canonical epoch giữ -2--6 s để filter có context trước/sau MI. Model crop 0--4 s sau filtering.
- P0/P1 không được tái sử dụng để chỉ scaling. V2 dùng hai trục semantic `cleaning_variant` và `feature_preprocessing`.
- Domain shift A/B dùng class-conditional covariance; unconditional covariance không thể phân biệt A/B vì tensor tín hiệu giống nhau.
- ERD bị khóa đến khi semantics của đoạn trước MI được xác nhận bằng protocol nguồn.
- Stage 2 không overwrite mặc định; `--reuse-existing` đòi contract + manifest + SHA-256 khớp để fold-level resume không bị phá bởi việc nén lại NPZ.

## Thuật toán `raw_resampled + tangent_logistic`

Tên `raw` chỉ cleaning variant: chọn 29 EEG channels từ EDF, không ICA và không average reference, rồi resample continuous signal từ 500 xuống 128 Hz. Nó không có nghĩa classifier nhận waveform thô trực tiếp.

Trong mỗi outer/inner fold, pipeline là:

```text
padded epoch -2--6 s
-> A/B/C label-layout transform
-> Butterworth band-pass bậc 4, 8--30 Hz, zero-phase
-> crop MI 0--4 s = 29 x 512
-> channel median/IQR scaling fit bằng training epochs
-> OAS hoặc Ledoit-Wolf covariance cho từng trial (29 x 29 SPD)
-> trace normalization + epsilon regularization
-> Riemannian tangent-space mapping fit bằng training covariances
-> StandardScaler fit trên training tangent features
-> class-balanced Logistic Regression
-> prediction cho held-out subject
```

Ma trận covariance 29 x 29 được vector hóa thành 29 x 30 / 2 = 435 tangent features. Inner `GroupKFold(3)` chọn một trong 8 cấu hình: hai covariance estimators (`oas`, `ledoit_wolf`) nhân bốn giá trị Logistic `C` (`0.01`, `0.1`, `1`, `10`). Sau lựa chọn, toàn bộ transform/model được fit lại trên 49 outer-training subjects và dự đoán 40 trial của subject còn lại. Quy trình lặp 50 outer folds; metric chính là balanced accuracy theo subject rồi macro-average.

### Sigmoid và softmax

`tangent_logistic` là bài toán nhị phân. Với tangent feature vector `z`, Logistic Regression tính score `a = w^T z + b`, rồi xác suất lớp 1 theo sigmoid `p(y=1|z) = 1 / (1 + exp(-a))`; xác suất lớp 0 là `1 - p(y=1|z)`. Code gọi `sklearn.LogisticRegression.predict_proba`, không tự nối thêm một lớp softmax sau sigmoid.

Softmax là dạng tổng quát cho nhiều lớp. Với đúng hai lớp, softmax trên hai logits tương đương một sigmoid trên hiệu hai logits, nhưng không cần áp dụng cả hai lần. Trong V2, softmax thủ công chỉ là fallback biến khoảng cách âm của MDM thành score tương đối; output đó được ghi rõ là `distance_softmax_not_calibrated_probability`, không phải xác suất đã calibration như Logistic Regression.

## Kiểm tra đã thực hiện

- `compileall` thành công cho toàn bộ Python trong V2.
- AST parse thành công cho 24 Python files; YAML và TOML parse thành công.
- Import thành công 15 package modules.
- Bảy unit tests invariant đều pass.
- Canonical `raw_resampled` NPZ đã được tạo cục bộ; file dữ liệu không được đưa vào Git.
- Tangent Logistic A/B/C đã hoàn tất 50/50 outer LOSO folds mỗi condition và được aggregator V2 xác thực.
- Kết quả gần nhất: A BA/F1 56,15/52,09%; B 52,05/48,18%; C 54,95/50,88%.
- H1 B−A = −4,10 điểm %, H2 C−B = +2,90 điểm %; cả hai sign-flip p sau BH-FDR là 0,0166.
- CSP-LDA và MDM có implementation/config nhưng chưa có kết quả hoàn chỉnh được xác nhận tại thời điểm cập nhật 2026-08-24.
- Validation tài liệu/config phải chạy bằng `.venv/bin/python`; Python hệ thống không import package editable của V2 nếu môi trường chưa được activate.

## Cập nhật tài liệu GitHub ngày 2026-08-24

- File dùng: `README.md` ở repository root, `v2/README.md`, `v2/configs/experiments/core_mdm.yaml`, kết quả cục bộ `v2/results/raw_tangent/{A,B,C}` và báo cáo `v2/RESULTS_RAW_TANGENT_ABC.md`.
- Lý do: đồng bộ tài liệu công khai với model thực sự được code hỗ trợ và lần chạy gần nhất, thay cho trạng thái cũ nói rằng chưa chạy benchmark.
- Thay đổi: thêm bảng ba baseline, lệnh A/B/C riêng cho Tangent/CSP/MDM, config MDM, lệnh aggregate và bảng kết quả mới nhất.
- Tác động: người dùng GitHub có thể tái tạo đúng từng model mà không trộn output; raw dataset và fold predictions vẫn không bị commit do `.gitignore`.

## Bước tiếp theo khi chủ động chạy

Đọc `README.md`. Với máy mới, chạy Stage 1 audit và Stage 2 build trước. Với dataset canonical đã được xác thực, bước benchmark tiếp theo là chạy CSP-LDA A/B/C, aggregate riêng, rồi chạy MDM A/B/C. ERD không thuộc core Definition of Done.

## Git handoff ngày 2026-08-24

- Đã kiểm tra repository đang ở branch `master`, remote `origin` trỏ tới `dohaidang-git/acute_stroke_mi_eeg_thesis`.
- Working tree trước commit gồm `README.md` đã sửa và toàn bộ thư mục `v2/` chưa được track.
- Lệnh handoff dùng `git add README.md v2` để chỉ stage phần repository trong phạm vi công việc này; `.gitignore` của V2 tiếp tục loại dataset, results, EDF và NPZ.
- Sau commit, `git push -u origin master` sẽ đưa commit lên branch `master` của GitHub. Người dùng cần xem `git status` và `git diff --cached` trước khi commit để xác nhận nội dung.
- `git pull --rebase origin master` được đặt sau local commit để lấy các commit mới trên remote, rồi phát lại local commit lên trên chúng. Cách này tránh một merge commit chỉ dùng để đồng bộ lịch sử; nếu remote không đổi thì lệnh gần như không làm gì. Khi có conflict, rebase dừng để người dùng giải quyết và tiếp tục bằng `git rebase --continue`, hoặc hủy bằng `git rebase --abort`.
