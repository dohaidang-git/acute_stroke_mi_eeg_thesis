# Kiểm tra kết quả Raw Tangent: điều kiện A, B và C

Ngày kiểm tra: 2026-08-19

## Phạm vi và tệp được sử dụng

- `results/raw_tangent/A/run_manifest.json` và `results/raw_tangent/B/run_manifest.json`: xác nhận trạng thái chạy, cấu hình, fingerprint và số subject hoàn thành.
- `results/raw_tangent/A/folds/*.json` và `results/raw_tangent/B/folds/*.json`: kiểm tra đủ 50 outer folds, trial ID, nhãn, confusion matrix, dự đoán và kết quả inner CV.
- `results/raw_tangent/A/summary.json` và `results/raw_tangent/B/summary.json`: đối chiếu các thống kê tổng hợp đã xuất.
- `src/stroke_mi_v2/evaluation/aggregate.py`: đối chiếu cách tính subject-macro metric, bootstrap CI và so sánh ghép cặp.

Việc kiểm tra này nhằm xác nhận rằng A và B dùng cùng dữ liệu/cấu hình đánh giá, kết quả không đến từ fold bị thiếu hoặc sai schema, và xác định kết luận nào hiện được dữ liệu hỗ trợ.

## Tính toàn vẹn của lần chạy

- Cả A và B đều có trạng thái `complete` và đủ 50/50 subject.
- Mỗi outer fold chứa 40 trial riêng biệt, có đủ hai lớp và có 8 cấu hình được đánh giá trong inner CV.
- Hai điều kiện dùng cùng dataset SHA-256, cùng dataset shape `(2000, 29, 1024)`, cùng fingerprint tiền xử lý/mô hình, seed 1001 và protocol `nested_loso_v2`.
- Vì vậy, A và B có thể được so sánh ghép cặp theo cùng held-out subject. Khác biệt chính giữa hai lần chạy là cách định nghĩa nhãn.

## Kết quả

| Chỉ số | A: trái/phải giải phẫu | B: liệt/không liệt |
|---|---:|---:|
| Subject-macro balanced accuracy | 56.15% | 52.05% |
| Bootstrap 95% CI | 53.45–59.05% | 49.50–54.95% |
| Độ lệch chuẩn BA giữa subject | 10.08 điểm % | 9.92 điểm % |
| Median subject BA | 55.00% | 50.00% |
| Subject-macro F1 | 52.09% | 48.18% |
| Cohen's kappa | 0.123 | 0.041 |
| Sensitivity | 55.70% | 53.30% |
| Specificity | 56.60% | 50.80% |
| Brier score, thăm dò | 0.277 | 0.306 |
| Subject trên/bằng/dưới mức 50% | 30 / 8 / 12 | 21 / 10 / 19 |
| Subject có dự đoán sụp về một lớp | 1 | 4 |

Confusion matrix mô tả gộp trial:

- A: `[[566, 434], [443, 557]]`
- B: `[[508, 492], [467, 533]]`

## So sánh ghép cặp B trừ A

- Chênh lệch BA trung bình: **-4.10 điểm phần trăm**.
- Paired bootstrap 95% CI: **[-7.10, -1.10] điểm phần trăm**.
- Sign-flip permutation test: `p = 0.0107`.
- Wilcoxon signed-rank: `p = 0.0192`.
- Cohen's dz: `-0.369`.
- Với tolerance số học `1e-12`, B tốt hơn A ở 15 subject, bằng ở 7 và kém hơn ở 28.

## Diễn giải

Trong cấu hình Raw Tangent V2 hiện tại, điều kiện A tốt hơn B. A có CI bootstrap nằm trên mức cơ hội 50%, trong khi CI của B chứa 50%. Việc đổi nhãn từ trái/phải giải phẫu sang liệt/không liệt chưa tạo ra khả năng khái quát cross-subject tốt hơn; trái lại, BA giảm khoảng 4.1 điểm phần trăm và F1 cũng giảm.

Kết quả này **không chứng minh** rằng chuẩn hóa theo bên liệt luôn vô ích. Nó chỉ bác bỏ lợi ích của riêng phép đổi nhãn B trong pipeline Raw Tangent hiện tại. Có thể cần thêm phép phản xạ/chuẩn hóa không gian ở điều kiện C để các mẫu bên liệt được đặt vào cùng hệ tọa độ trước khi học.

Brier score của cả hai điều kiện lớn hơn mốc 0.25 của dự đoán xác suất 0.5 trên dữ liệu cân bằng. Vì vậy xác suất của Logistic Regression chưa được hiệu chỉnh tốt, đặc biệt ở B; chỉ số này hiện nên được coi là thăm dò, không phải kết luận chính.

## Điểm cần sửa trước phân tích cuối

Hàm tổng hợp hiện dùng so sánh chính xác `difference == 0` để đếm tie. Một subject có sai khác số thực khoảng `5.55e-17` bị đếm là B thắng thay vì tie; thống kê cũ là 16/6/28, còn đếm đúng với tolerance là 15/7/28. Sai số này không thay đổi BA, CI hoặc các kiểm định, nhưng nên sửa bằng `np.isclose` hoặc tolerance trước khi xuất báo cáo cuối.

Chưa nên tuyên bố kết luận confirmatory cuối cùng cho họ giả thuyết H1/H2 cho tới khi chạy xong C và thực hiện hiệu chỉnh BH-FDR trên toàn bộ họ kiểm định đã đăng ký.

## Tác động của việc kiểm tra

- Xác nhận hai lần chạy A/B là hoàn chỉnh, đồng nhất và có thể so sánh trực tiếp.
- Xác định A là baseline mạnh hơn ở thời điểm hiện tại.
- Chỉ ra rằng B có nhiều fold sụp về một lớp hơn, F1 thấp hơn và xác suất kém hiệu chỉnh hơn.
- Cung cấp tiêu chí để tiếp tục: chạy C, sửa cách đếm tie và sau đó tổng hợp A/B/C bằng cùng một thủ tục thống kê.

## 2026-08-19 — Các giả thuyết sinh học giải thích A tốt hơn B

### 1. Nhãn B trộn hai hệ tọa độ vận động

Tín hiệu motor imagery thường gắn với tay giải phẫu và mạng vận động đối bên: tưởng tượng tay trái và tay phải có xu hướng tạo phân bố không gian khác nhau quanh vùng cảm giác-vận động. Điều kiện A giữ nguyên hệ tọa độ này. Điều kiện B đổi ý nghĩa lớp theo bên liệt nhưng chưa phản xạ vị trí điện cực, nên một lớp `paretic` có thể chứa cả trial tay trái của nhóm liệt trái lẫn trial tay phải của nhóm liệt phải. Mô hình cross-subject vì thế phải học hai mẫu không gian gần đối xứng dưới cùng một nhãn.

Đây không phải mất cân bằng số mẫu: mỗi subject vẫn có 20 trial mỗi lớp sau đổi nhãn. Vấn đề là sự không đồng nhất sinh lý bên trong lớp. Điều kiện C được thiết kế để kiểm tra trực tiếp cơ chế này bằng cách phản xạ điện cực về cùng hệ tọa độ.

### 2. Bên liệt không định nghĩa một kiểu hoạt hóa não duy nhất

Sau đột quỵ, MI có thể tạo hoạt hóa đối bên, hai bên hoặc tăng huy động bán cầu cùng bên tùy tổn thương và mức hồi phục. Dataset gồm tổn thương vỏ não, dưới vỏ, thân não, tiểu não, đa ổ và hai bên; do đó `ParalysisSide` không tương đương một cách đơn giản với `lesioned cortical hemisphere`. Phép đổi nhãn B giả định một đối xứng sinh học mạnh hơn mức dữ liệu hỗ trợ.

### 3. Giai đoạn cấp có tính không đồng nhất cao

Các bệnh nhân được ghi trong khoảng 1–30 ngày sau đột quỵ. Ở giai đoạn này, phù nề, diaschisis, mất cân bằng ức chế giữa hai bán cầu và quá trình tái tổ chức sớm có thể làm ERD/ERS khác nhau đáng kể giữa bệnh nhân. Điều này phù hợp với độ lệch chuẩn BA gần 10 điểm phần trăm và khoảng kết quả rất rộng giữa các subject.

### 4. Tay thuận có thể giúp A nhưng làm B kém nhất quán

Metadata hiện tại có 48/50 người thuận tay phải, trong khi có 28 người liệt trái và 22 người liệt phải. A luôn giữ tay trái/tay phải ở cùng lớp, nên có thể tận dụng khác biệt ổn định liên quan tay thuận hoặc bất đối xứng bán cầu. B trộn trạng thái tay thuận/không thuận vào cả hai lớp paretic/non-paretic, làm mất tín hiệu chung này. Đây có thể là confound sinh học chứ chưa chắc là biomarker đột quỵ mong muốn.

### 5. Vị trí và mức độ tổn thương có thể lấn át bên liệt

Phân tích thăm dò chênh lệch B−A chưa thấy liên hệ đơn biến rõ với tuổi, số ngày sau đột quỵ, NIHSS, MBI hoặc mRS (mọi Spearman `p > 0.20`). Mức giảm xuất hiện ở cả liệt trái và liệt phải: trung bình lần lượt -3,12 và -5,34 điểm phần trăm. Điều này không loại trừ ảnh hưởng sinh học; nó cho thấy một biến `ParalysisSide` duy nhất không đủ mô tả tính dị thể của bệnh nhân.

### Cách phân biệt các giải thích

1. Chạy C. Nếu C cải thiện rõ so với B, nguyên nhân chính có khả năng là sai hệ tọa độ không gian sau đổi nhãn.
2. Tính ERD/ERS và lateralization index ở ROI C3/C4 cho từng subject, rồi kiểm tra dấu/chuyển bên theo tay tưởng tượng và bên liệt.
3. Phân tầng thăm dò theo tổn thương vỏ não/dưới vỏ/thân não-tiểu não, tổn thương một bên/đa ổ, mức NIHSS và tay thuận; không dùng các phân tầng nhỏ này làm kiểm định khẳng định nếu không đủ cỡ mẫu.
4. So sánh A/B/C trên cùng outer folds và xem thay đổi theo từng subject, thay vì chỉ nhìn trung bình toàn bộ.

Các cơ chế trên là giả thuyết sinh học hợp lý, chưa phải bằng chứng nhân quả. Muốn kết luận cần kết quả C và phân tích topo/ERD theo subject; chỉ riêng BA A/B không cho biết mô hình đang dùng ERD vận động, đặc điểm tay thuận hay một nguồn khác.

## 2026-08-19 — Giới hạn về nhận diện đặc trưng bên liệt

Kết quả B ở mức 52,05% BA với CI chứa 50% cho thấy pipeline hiện tại **chưa chứng minh được** rằng Tangent Space + Logistic Regression học được một biểu diễn paretic/non-paretic ổn định để dự đoán bệnh nhân mới. Điều này không đồng nghĩa tín hiệu EEG hoàn toàn không chứa thông tin về bên liệt: mô hình có thể học yếu ở một số subject, nhưng tín hiệu không nhất quán giữa subject hoặc bị mất khi hai topo trái/phải được gom chung mà chưa phản xạ không gian.

Covariance/tangent features hiện cũng không trực tiếp cho biết điện cực hay dải tần nào tạo quyết định. Muốn tuyên bố nhận diện được biomarker bên liệt cần ít nhất: chạy C, phân tích ERD/ERS và lateralization C3/C4, kiểm tra feature importance ổn định qua outer folds, và xác nhận hiệu ứng trên held-out subjects.

## 2026-08-24 — Cập nhật kết quả đầy đủ A/B/C

### Xác thực artifact

- A, B và C đều có `run_manifest.status = complete` và đủ 50 fold.
- Cả ba dùng cùng dataset SHA-256, experiment fingerprint, seed 1001, model `tangent_logistic`, dải 8–30 Hz và protocol `nested_loso_v2`.
- Script aggregate chính thức của V2 đọc và kiểm tra thành công cả ba run. Aggregate trong lần audit này được ghi tạm ở `/tmp/v2_raw_tangent_aggregate.json`, không thay đổi artifact kết quả gốc.

### Chỉ số theo condition

| Chỉ số | A: giải phẫu | B: đổi nhãn | C: đổi nhãn + phản xạ |
|---|---:|---:|---:|
| Subject-macro BA | 56,15% | 52,05% | 54,95% |
| Bootstrap 95% CI | 53,45–59,05% | 49,50–54,95% | 52,60–57,35% |
| Subject-macro F1 | 52,09% | 48,18% | 50,88% |
| Kappa | 0,123 | 0,041 | 0,099 |
| Sensitivity | 55,70% | 53,30% | 55,20% |
| Specificity | 56,60% | 50,80% | 54,70% |
| BA median | 55,00% | 50,00% | 52,50% |
| BA range | 40,00–80,00% | 32,50–80,00% | 32,50–75,00% |
| Fold sụp về một lớp | 1 | 4 | 2 |
| Subject trên/bằng/dưới 50% | 30/8/12 | 21/10/19 | 35/7/8 |

### Hai kiểm định đã đăng ký

- **H1, B−A:** -4,10 điểm %, bootstrap CI [-7,10; -1,10], sign-flip `p=0,0107`, BH-FDR `p=0,0166`, Cohen's dz `-0,369`. Đổi nhãn đơn thuần làm kết quả giảm.
- **H2, C−B:** +2,90 điểm %, bootstrap CI [0,65; 5,15], sign-flip `p=0,0166`, BH-FDR `p=0,0166`, Cohen's dz `0,359`. Phản xạ không gian cải thiện B.

So sánh thăm dò C−A là -1,20 điểm %, bootstrap CI xấp xỉ [-3,20; 0,65], Wilcoxon `p=0,587`. C chưa tốt hơn A và khác biệt hiện tương thích với không có hiệu ứng.

### Kết luận được phép

Ba condition hỗ trợ một câu chuyện nhất quán: đổi semantic label mà giữ nguyên hệ tọa độ điện cực tạo ra sự không đồng nhất topo và làm giảm hiệu năng; phản xạ không gian khôi phục phần lớn mức giảm đó. C nằm trên mức cơ hội theo bootstrap CI và tốt hơn B sau hiệu chỉnh FDR.

Tuy nhiên, kết quả chưa chứng minh C học được biomarker bệnh lý đặc hiệu cho liệt. C có thể chỉ đưa các mẫu MI trái/phải về cùng hướng giải phẫu dễ học hơn. Vì C không vượt A và F1 chỉ 50,88%, nên kết luận đúng là **spatial orientation hữu ích cho chuẩn hóa paretic/non-paretic**, không phải **chuẩn hóa bên liệt ưu việt hơn giải mã trái/phải giải phẫu**.

### Baseline model hiện có trong V2

Mã `src/eeg_benchmark_v2/models.py` và validation config hiện hỗ trợ ba model:

1. `tangent_logistic`: covariance SPD → Riemannian tangent space → StandardScaler → balanced Logistic Regression. Đây là model đã chạy A/B/C.
2. `csp_lda`: CSP → log normalized variance → shrinkage LDA. Config `configs/experiments/core_csp.yaml` đã sẵn sàng; đây là baseline cổ điển nên chạy tiếp đầu tiên.
3. `mdm`: covariance SPD → Riemannian Minimum Distance to Mean. Code và nested hyperparameter selection đã có, nhưng chưa có YAML experiment dựng sẵn; cần thêm một config riêng trước khi chạy.

FgMDM, FBCSP-SVM, EEGNet và LSTM chưa được triển khai trong V2 hiện tại. Để giữ phạm vi khóa luận chặt, bộ baseline tối thiểu nên là CSP-LDA, MDM và Tangent-Logistic trên cùng A/B/C; deep learning chỉ nên là exploratory sau khi ba baseline trên hoàn tất.

### Hai lưu ý báo cáo

- `brier_status` trong aggregate hiện luôn ghi cảnh báo về xác suất MDM kể cả khi model là Tangent Logistic. Đây là lỗi wording của báo cáo, không làm thay đổi Brier score hay prediction.
- `win_tie_loss` dùng so sánh float chính xác nên có thể phân loại sai các chênh lệch cỡ `1e-16`; BA, CI và kiểm định không bị thay đổi, nhưng cần dùng tolerance trước bảng cuối.
