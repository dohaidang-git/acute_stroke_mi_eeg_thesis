# Đưa repository lên GitHub

Chạy các lệnh từ `~/graduate/github/acute-stroke-mi-eeg-benchmark`. Trước khi `git add`, kiểm tra `git status --ignored` để đảm bảo `data/`, `results/*.json`, virtual environment và cache đang bị ignore. Không commit EDF, NPZ, archive `edffile.zip`, `participants.tsv` hoặc kết quả chứa dự đoán theo bệnh nhân.

Tạo một empty repository trên GitHub trước (không chọn README/.gitignore/license), sau đó dùng URL SSH hoặc HTTPS của repository đó:

```bash
cd ~/graduate/github/acute-stroke-mi-eeg-benchmark
git init -b main
git status --ignored
git add README.md LICENSE requirements.txt .gitignore src preprocessing docs
git status
git commit -m "Initial reproducible acute-stroke MI EEG benchmarks"
git remote add origin git@github.com:YOUR_GITHUB_USERNAME/acute-stroke-mi-eeg-benchmark.git
git push -u origin main
```

Nếu dùng HTTPS thay SSH:

```bash
git remote set-url origin https://github.com/YOUR_GITHUB_USERNAME/acute-stroke-mi-eeg-benchmark.git
git push -u origin main
```

GitHub không chấp nhận password tài khoản qua HTTPS; khi được hỏi password, dùng Personal Access Token thay password, hoặc đăng nhập bằng GitHub CLI (`gh auth login`) trước khi push.

Sau khi có thay đổi, kiểm tra `git diff`/`git status`, rồi commit và push:

```bash
git add src preprocessing docs README.md requirements.txt
git commit -m "Describe change briefly"
git push
```

Trước khi publish checkpoint support, đồng bộ bản runner cập nhật từ `runs/eeg-thesis/stage-10/experiment/main.py` và `training.py` vào `src/`; hiện code source trong thư mục GitHub chưa có checkpoint implementation.
