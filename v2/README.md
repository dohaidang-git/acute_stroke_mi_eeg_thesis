# Acute-stroke MI-EEG benchmark V2

V2 là pipeline độc lập, có version và fail-closed cho câu hỏi:

> Clinical laterality normalization có giảm inter-subject shift và cải thiện giải mã motor imagery trên bệnh nhân acute-stroke chưa từng thấy hay không?

V2 không ghi đè code, NPZ hay kết quả của pipeline cũ. Dữ liệu, metadata bệnh nhân và output đều bị loại khỏi Git.

## Những bảo đảm của V2

- 50 subject, 40 MI trial/subject, hai lớp 20/20 và đúng 29 EEG channel.
- Event `value=2` được định nghĩa là MI 0--4 s.
- Canonical epoch lưu -2--6 s quanh MI; filter chạy trên toàn epoch có padding rồi crop 0--4 s thành 512 sample ở 128 Hz.
- Reflection C có đủ `T3/T4`, `T5/T6`, 10 cặp lateral còn lại và giữ nguyên năm midline channels.
- Outer LOSO giữ riêng hoàn toàn một bệnh nhân.
- Inner CV dùng `GroupKFold` theo subject chỉ trong outer-training set.
- Sensor scaling, tangent reference, CSP và classifier chỉ fit từ training indices của fold tương ứng.
- Test rejection chỉ cho non-finite epoch; canonical builder fail trước nếu phát hiện non-finite.
- Mỗi prediction lưu `trial_id`, `y_true`, `y_pred`, `y_prob`, preprocessing manifest, selected params và toàn bộ inner candidate scores.
- Mỗi outer fold ghi atomically; resume chỉ chấp nhận đúng dataset hash/condition/model/seed.
- Subject-macro balanced accuracy là metric chính. H1/H2 là paired subject-level comparisons.
- Domain-shift, clinical association và ERD được tách khỏi confirmatory model fitting.

## Cấu trúc

```text
v2/
  configs/
    data_contract.yaml
    data_contract_ica.yaml
    experiments/core_tangent.yaml
    experiments/core_csp.yaml
    experiments/core_mdm.yaml
  scripts/
    01_audit_raw.py
    02_build_dataset.py
    03_run_experiment.py
    04_aggregate_results.py
    05_domain_shift_analysis.py
    06_error_analysis.py
    07_erd_analysis.py
  src/eeg_benchmark_v2/
  tests/
```

## Mô hình baseline

V2 hiện hỗ trợ ba baseline chạy qua cùng một nested-LOSO evaluator. Mọi lựa chọn hyperparameter đều diễn ra trong inner `GroupKFold` theo subject; model cuối chỉ được đánh giá trên held-out subject của outer fold.

| Config | Model | Biểu diễn và bộ phân loại | Grid được chọn trong inner CV |
|---|---|---|---|
| `core_tangent.yaml` | `tangent_logistic` | Covariance SPD → Riemannian tangent space → balanced Logistic Regression | OAS/Ledoit-Wolf × Logistic `C={0.01,0.1,1,10}` |
| `core_csp.yaml` | `csp_lda` | CSP → log normalized variance → shrinkage LDA | OAS/Ledoit-Wolf × `2/4/6` CSP components |
| `core_mdm.yaml` | `mdm` | Covariance SPD → Riemannian Minimum Distance to Mean | OAS/Ledoit-Wolf |

Tangent Logistic là primary model hiện tại. CSP-LDA là baseline EEG/BCI cổ điển; MDM là baseline Riemannian đơn giản để kiểm tra liệu tangent-space classifier có thực sự cần thiết. FgMDM, FBCSP-SVM, EEGNet và LSTM chưa thuộc implementation V2 này.

## Cài đặt

Chạy từ thư mục `v2`:

```bash
cd ~/graduate/github/acute-stroke-mi-eeg-benchmark/v2
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Dataset gốc được giả định nằm ở `~/graduate/21679035`. Không copy dataset vào repository.

## Pipeline tuần tự

Nếu muốn chạy toàn bộ core 01--06 bằng một command sau khi đã đọc các gate bên dưới:

```bash
bash scripts/run_core_pipeline.sh ~/graduate/21679035 raw
```

Thay `raw` bằng `ica` để chạy sensitivity dataset. Script này có thể chạy lâu vì bao gồm ba full nested-LOSO runs; nó không chạy tự động khi cài đặt. Cách an toàn cho lần đầu vẫn là chạy từng stage dưới đây.

### 1. Audit dữ liệu gốc

```bash
python scripts/01_audit_raw.py \
  --root ~/graduate/21679035 \
  --contract configs/data_contract.yaml \
  --output-dir artifacts/raw_audit
```

Output:

- `subject_inventory.csv`;
- `data_audit_summary.json`;
- `channels_used.json`;
- `channel_order.txt`;
- `reflection_mapping.json`.

Script dừng ngay nếu không đủ 50 EDF, 40 MI event, 20/20 class, 29 EEG channel hoặc có channel thiếu.

### 2. Build canonical V2 dataset

Primary cleaning là `raw_resampled`:

```bash
python scripts/02_build_dataset.py \
  --root ~/graduate/21679035 \
  --contract configs/data_contract.yaml \
  --output data/processed/acute_stroke_mi_v2_raw_resampled.npz \
  --artifact-dir artifacts/build_raw_resampled
```

Sensitivity cleaning ICA heuristic + average reference dùng contract riêng và output riêng:

```bash
python scripts/02_build_dataset.py \
  --root ~/graduate/21679035 \
  --contract configs/data_contract_ica.yaml \
  --output data/processed/acute_stroke_mi_v2_ica_heuristic_avgref.npz \
  --artifact-dir artifacts/build_ica_heuristic_avgref
```

Stage 2 không overwrite mặc định. Nếu dataset đã tồn tại, thêm `--reuse-existing`; script chỉ reuse khi contract, manifest và SHA-256 khớp. `--overwrite` là lựa chọn có chủ đích để build lại dataset và sẽ làm các fold checkpoint theo hash cũ không còn tương thích.

Không gọi ICA heuristic là MARA hoặc ICLabel. ICA được fit riêng trên continuous recording của mỗi subject, label-free, trước epoching; đây là subject-local target-session preprocessing.

### 3. Chạy A/B/C nested LOSO

Ví dụ primary raw-resampled + tangent logistic:

```bash
python scripts/03_run_experiment.py \
  --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
  --data-contract configs/data_contract.yaml \
  --experiment configs/experiments/core_tangent.yaml \
  --condition A \
  --run-dir results/raw_tangent/A

python scripts/03_run_experiment.py \
  --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
  --data-contract configs/data_contract.yaml \
  --experiment configs/experiments/core_tangent.yaml \
  --condition B \
  --run-dir results/raw_tangent/B

python scripts/03_run_experiment.py \
  --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
  --data-contract configs/data_contract.yaml \
  --experiment configs/experiments/core_tangent.yaml \
  --condition C \
  --run-dir results/raw_tangent/C
```

Mỗi run tạo `run_manifest.json`, `resolved_config.json` và `folds/sub-XX.json`. Chạy lại cùng command sẽ resume các fold có context khớp; artifact không khớp làm pipeline dừng thay vì trộn kết quả.

Để chạy toàn bộ A/B/C cho từng baseline, dùng các lệnh sau. Luôn dùng output directory riêng cho từng model; không ghi hai model vào cùng run directory.

Tangent Logistic:

```bash
for condition in A B C; do
  python scripts/03_run_experiment.py \
    --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
    --data-contract configs/data_contract.yaml \
    --experiment configs/experiments/core_tangent.yaml \
    --condition "$condition" \
    --run-dir "results/raw_tangent/$condition"
done
```

CSP-LDA:

```bash
for condition in A B C; do
  python scripts/03_run_experiment.py \
    --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
    --data-contract configs/data_contract.yaml \
    --experiment configs/experiments/core_csp.yaml \
    --condition "$condition" \
    --run-dir "results/raw_csp/$condition"
done
```

Riemannian MDM:

```bash
for condition in A B C; do
  python scripts/03_run_experiment.py \
    --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
    --data-contract configs/data_contract.yaml \
    --experiment configs/experiments/core_mdm.yaml \
    --condition "$condition" \
    --run-dir "results/raw_mdm/$condition"
done
```

### 4. Aggregate và kiểm định H1/H2

```bash
python scripts/04_aggregate_results.py \
  --data-contract configs/data_contract.yaml \
  --experiment configs/experiments/core_tangent.yaml \
  --run-a results/raw_tangent/A \
  --run-b results/raw_tangent/B \
  --run-c results/raw_tangent/C \
  --output results/raw_tangent/aggregate.json
```

Aggregate chỉ chạy khi cả ba run hoàn tất đúng 50 subject. Output có subject-macro BA/F1/kappa, bootstrap CI, H1 B-A, H2 C-B, sign-flip, Wilcoxon, effect size, win/tie/loss và BH-FDR cho hai kiểm định chính.

Khi aggregate CSP-LDA hoặc MDM, thay đồng thời `--experiment`, ba `--run-*` và `--output` bằng đường dẫn tương ứng của model. Không aggregate ba condition đến từ các model khác nhau.

## Kết quả lần chạy gần nhất

Cập nhật ngày **2026-08-24**. Kết quả dưới đây là `raw_resampled + tangent_logistic`, seed 1001, 8–30 Hz, nested LOSO gồm đủ 50 held-out subjects. Cả A/B/C có cùng dataset SHA-256 và experiment fingerprint; aggregator V2 đã xác thực hoàn tất đủ 50 fold mỗi condition.

| Condition | Ý nghĩa | Subject-macro BA | Bootstrap 95% CI | Subject-macro F1 |
|---|---|---:|---:|---:|
| A | Trái/phải giải phẫu | **56,15%** | 53,45–59,05% | **52,09%** |
| B | Liệt/không liệt, chưa phản xạ | 52,05% | 49,50–54,95% | 48,18% |
| C | Liệt/không liệt + phản xạ điện cực | **54,95%** | 52,60–57,35% | 50,88% |

Kết quả paired confirmatory:

- H1, B−A: **−4,10 điểm phần trăm**, 95% CI `[-7,10; -1,10]`, BH-FDR `p=0,0166`.
- H2, C−B: **+2,90 điểm phần trăm**, 95% CI `[0,65; 5,15]`, BH-FDR `p=0,0166`.
- C−A là phân tích bổ sung: `−1,20` điểm phần trăm, CI chứa 0; chưa có bằng chứng C khác A.

Diễn giải hiện tại: đổi nhãn theo bên liệt mà chưa căn chỉnh không gian làm giảm khả năng khái quát; phản xạ điện cực khôi phục phần lớn mức giảm nhưng chưa vượt baseline giải phẫu A. Kết quả chưa đủ để tuyên bố đã tìm được biomarker liệt đặc hiệu. Báo cáo audit chi tiết nằm tại [`RESULTS_RAW_TANGENT_ABC.md`](RESULTS_RAW_TANGENT_ABC.md).

`data/`, `results/`, EDF, NPZ và metadata bệnh nhân vẫn bị loại khỏi Git. README chỉ công bố thống kê tổng hợp; raw fold predictions được giữ cục bộ để bảo vệ dữ liệu và audit nội bộ.

### 5. Class-conditional domain-shift analysis

```bash
python scripts/05_domain_shift_analysis.py \
  --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
  --data-contract configs/data_contract.yaml \
  --experiment configs/experiments/core_tangent.yaml \
  --run-a results/raw_tangent/A \
  --run-b results/raw_tangent/B \
  --run-c results/raw_tangent/C \
  --output-dir results/raw_tangent/domain_shift
```

Phân tích dùng Riemannian mean covariance theo **subject và semantic class**. Không dùng unconditional covariance để so A/B vì A và B có cùng tín hiệu nên unconditional distance bắt buộc giống nhau. Test labels chỉ được dùng hậu nghiệm để giải thích cơ chế, không ảnh hưởng model fitting.

### 6. Clinical error analysis

```bash
python scripts/06_error_analysis.py \
  --participants ~/graduate/21679035/participants.tsv \
  --data-contract configs/data_contract.yaml \
  --run-a results/raw_tangent/A \
  --run-b results/raw_tangent/B \
  --run-c results/raw_tangent/C \
  --output-dir results/raw_tangent/error_analysis
```

Analysis đăng ký trước bốn biến Age, Duration, NIHSS và mRS; dùng Spearman + BH-FDR. Đây là exploratory, cross-sectional và không được diễn giải nhân quả, dự báo hồi phục hay hiệu quả điều trị. `StrokeLocation` không đưa vào regression mặc định vì có 27 giá trị trong 50 subject.

### 7. ERD/ERS tùy chọn

ERD bị khóa mặc định vì `value=1` trước MI chưa được xác nhận là baseline sinh lý phù hợp. Chỉ sau khi đối chiếu protocol bài báo:

1. đặt `baseline_semantics_confirmed: true` trong một contract mới có version;
2. không sửa contract đã dùng cho confirmatory run;
3. chạy:

```bash
python scripts/07_erd_analysis.py \
  --dataset data/processed/acute_stroke_mi_v2_raw_resampled.npz \
  --data-contract configs/data_contract_erd_confirmed.yaml \
  --condition A \
  --confirm-baseline-semantics \
  --output results/raw_tangent/erd_A.csv
```

ERD dùng interior baseline -1.5---0.5 s để giảm ảnh hưởng edge filtering. Nó là mechanism analysis, không dùng để chọn lại epoch/band cho confirmatory A/B/C.

## Kiểm tra logic cục bộ

Các test bao phủ config, full reflection, label recoding, inner subject disjointness và padded-filter/crop 512 samples:

```bash
python -m unittest discover -s tests -v
```

## Definition of Done

Một condition chỉ là confirmatory khi:

- `run_manifest.status == complete`;
- có đúng 50 fold `status=ok`;
- dataset hash và resolved config được lưu;
- test subject không xuất hiện trong train/inner train/inner validation không đúng vai trò;
- mỗi fold chứa đúng 40 `trial_id`, hai class và raw predictions;
- không synthetic data, budget stop hoặc complete-case fallback;
- mọi learned transform ghi rõ `training_indices_only`;
- kết quả v2 không ghi đè artifact legacy.

## Trạng thái triển khai

Mã V2 đã được viết theo processing contract. Canonical `raw_resampled` dataset đã được tạo cục bộ và Tangent Logistic A/B/C đã hoàn tất đủ 50 fold mỗi condition. CSP-LDA và MDM đã có config chạy nhưng chưa có kết quả được xác nhận trong lần cập nhật này. Repository không tự chạy benchmark hoặc tiêu tốn nhiều giờ khi cài đặt.
