# Metaheuristic Feature Selection cho Phishing Website Detection

So sánh SA, GA, PSO, ACO và Random Search trong bài toán chọn đặc trưng kiểu wrapper.

## Dữ liệu

| Tên trong config | Bộ dữ liệu | Mẫu / đặc trưng gốc | File đặt vào `data/raw/` | Nhãn |
|---|---|---|---|---|
| `hannousse` | [Web Page Phishing Detection](https://data.mendeley.com/datasets/c2gw7fy2j4/3) (Hannousse & Yahiouche), Dataset B | 11.430 / 87 (chưa kể cột `url`) | `dataset_B_05_2020.csv` | `status` (`phishing`/`legitimate`) |
| `vrbancic` | [Phishing Websites Dataset](https://data.mendeley.com/datasets/72ptz43s9v/1) (Vrbančič), bản small | 58.645 / 111 | `dataset_small.csv` | `phishing` (0/1) |

## Cài đặt và chạy

```bash
pip install -r requirements.txt

python -m src.main --scenario compare
python -m src.main --scenario no_post_analysis
python -m src.main --scenario compare --w 0.9
```

| Tham số | Ý nghĩa |
|---|---|
| `--scenario` | Kịch bản (mặc định `quick`) |
| `--datasets` | Chỉ chạy các dataset được liệt kê |
| `--wrapper` | Classifier trong vòng wrapper: `logreg`, `svm`, `rf` |
| `--extra-final` | Classifier thêm ở bước đánh giá cuối |
| `--w` | Trọng số chất lượng trong fitness, thuộc (0, 1] |

| Kịch bản | Khác biệt so với cấu hình mặc định |
|---|---|
| `quick` | 2 seed, ngân sách 40, search set tối đa 1.500 mẫu, quần thể 8 |
| `compare` | Không (10 seed, ngân sách 2.000) |
| `no_post_analysis` | Bỏ các cột trong `POST_ANALYSIS_DROP` (`config.py`) |
| `compare_svm`, `compare_rf` | Wrapper SVM hoặc Random Forest; logreg chuyển sang đánh giá cuối |
| `compare_early_stop` | Dừng sớm với `patience = 300` |
| `compare_unique_budget` | Ngân sách đếm theo số lần huấn luyện thật |

Lưu ý: `--wrapper svm` chỉ đổi wrapper và giữ nguyên `extra_final_models`, nên logreg không được đánh giá cuối. Kịch bản `compare_svm` có đánh giá logreg.

`no_post_analysis` mô phỏng dự đoán trước khi truy cập website: bỏ các đặc trưng lấy từ nội dung trang và dịch vụ ngoài, cùng một số cột do nhóm quyết định.

## Cấu trúc

```
data/raw/          dữ liệu gốc
data/processed/    báo cáo tiền xử lý
src/
  config.py        cấu hình và kịch bản
  preprocess.py    tiền xử lý riêng từng dataset
  pipeline.py      kiểm tra, chia dữ liệu, impute/scale, chạy một (dataset, thuật toán, seed)
  optimizers.py    SA, GA, PSO, ACO, RS và Tracker
  models.py        logreg, SVM, RF, LightGBM
  metrics.py       metric và hàm fitness
  evaluate.py      tổng hợp, biểu đồ, báo cáo
  main.py          điều phối thí nghiệm, CLI
results/           kết quả
```

## Quy trình (mỗi dataset, mỗi seed)

Seed quyết định cách chia dữ liệu, các fold CV và tính ngẫu nhiên của thuật toán.

1. **Chia dữ liệu:** 20% test, 80% train (stratified). Search set lấy từ train: 50%, tối đa 4.000 mẫu.
2. **Tìm kiếm:** mỗi mask được đánh giá bằng CV 3-fold trên search set với classifier wrapper (mặc định `logreg`). Cần tối thiểu hóa:
   `fitness = w × (1 − metric_CV) + (1 − w) × (số đặc trưng chọn / tổng số đặc trưng)`, mặc định `metric = f1`, `w = 0.99`.
3. **Đánh giá cuối:** huấn luyện lại trên toàn bộ train với đặc trưng đã chọn, chấm trên test bằng classifier wrapper và `extra_final_models` (mặc định SVM, RF, LightGBM).
4. **Baseline:** dùng toàn bộ đặc trưng, cùng dữ liệu với các thuật toán.

Baseline và mọi thuật toán dùng chung một bộ dữ liệu đã xử lý.

## Thuật toán và tiêu chí dừng

| Thuật toán | Mô tả |
|---|---|
| SA | Lật `n_flip` bit mỗi bước, làm lạnh hình học |
| GA | Tournament, lai ghép đồng nhất, đột biến lật bit, giữ elite |
| PSO | PSO nhị phân với hàm sigmoid |
| ACO | Pheromone cho "chọn"/"bỏ", giới hạn kiểu MAX-MIN |
| RS | Sinh mask ngẫu nhiên |

- Ngân sách mặc định là 2.000 lần gọi fitness, tính cả cache hit. Dừng sớm mặc định tắt.
- Fitness được cache theo mask trong từng lần chạy.
- Siêu tham số của thuật toán và classifier chưa được tinh chỉnh; kết quả là so sánh ở cấu hình trong `config.py`.

## Kết quả

Mỗi lần chạy lưu vào `results/<kịch bản>[_w<giá trị>]_<thời gian>[_partial]/`. Hậu tố `_w` xuất hiện khi `w` khác mặc định, `_partial` khi dừng bằng Ctrl+C.

| File | Nội dung |
|---|---|
| `report.txt` | Báo cáo tổng hợp (mean ± std qua seed) |
| `runs.csv`, `summary.csv` | Từng lần chạy và bảng tổng hợp |
| `stability.csv` | Độ lệch chuẩn và Jaccard của tập đặc trưng giữa các seed |
| `cross_dataset.csv` | Giá trị và hạng trung bình qua dataset |
| `selected_features.json`, `feature_frequency_<dataset>.csv` | Đặc trưng được chọn và tần suất chọn |
| `convergence_<dataset>.png`, `comparison_<dataset>.png` | Biểu đồ |
| `preprocess_report.json`, `raw_results.pkl` | Báo cáo tiền xử lý và kết quả thô |

