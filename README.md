# Metaheuristic Feature Selection cho Phishing Website Detection

So sánh 4 thuật toán tối ưu metaheuristic (SA, GA, PSO, ACO) trong bài toán chọn đặc trưng kiểu wrapper, chạy trên 2 bộ dữ liệu:

| Tên trong config | Bộ dữ liệu | Mẫu / đặc trưng | File cần đặt vào `data/raw/` |
|---|---|---|---|
| `hannousse` | Web Page Phishing Detection (Hannousse & Yahiouche) | 11.430 / 87 (+ cột `url`), nhãn chữ `status` | `dataset_B_05_2020.csv` |
| `vrbancic` | Datasets for phishing websites detection (Vrbančič et al.) | 58.645 (`dataset_small`) hoặc 88.647 (`dataset_full`) / 111, nhãn 0/1 `phishing` | `dataset_small.csv` |

## Cấu trúc

```
data/
  raw/                 dữ liệu gốc
  processed/           dữ liệu sau tiền xử lý (tự tạo khi chạy)
src/
  config.py            toàn bộ cấu hình + các kịch bản
  preprocess.py        CHỈ phần riêng từng dataset: hàm prepare_<dataset> trả về X, nhãn 0/1, imputer/scaler từng cột
  optimizers.py        SA, GA, PSO, ACO (+ RS) và Tracker (cache, đếm, dừng, đo thời gian fitness)
  models.py            classifier: logreg, SVM, RF (dùng được trong wrapper), LightGBM (chỉ đánh giá cuối)
  metrics.py           metric chọn cho fitness + công thức fitness
  pipeline.py          phần chung: kiểm tra, bỏ cột, chia train/test, impute/scale; chạy MỘT (dataset, thuật toán, seed), TRẢ VỀ kết quả thô
  evaluate.py          đọc kết quả thô, in, so sánh, vẽ biểu đồ, xuất báo cáo
  main.py              điều phối: vòng lặp dataset x seed x thuật toán, lưu kết quả, gọi evaluate
results/               mỗi lần chạy: results/<kịch bản>_<thời gian>/ (thêm hậu tố _partial nếu bị Ctrl+C)
requirements.txt
README.md
.gitignore
```

## Cách chạy

```bash
pip install -r requirements.txt

python -m src.main --scenario quick                      # chạy thử nhanh (vài phút)
python -m src.main --scenario compare                    # so sánh đầy đủ: 2 dataset, 10 seed, wrapper logreg
python -m src.main --scenario no_post_analysis           # bỏ biến hậu kiểm (điền POST_ANALYSIS_DROP trong config.py)
python -m src.main --scenario compare_svm                # wrapper dùng SVM (compare_rf: Random Forest)
python -m src.main --scenario compare --datasets hannousse         # chỉ chạy một dataset
python -m src.main --scenario compare --wrapper svm
python -m src.evaluate results/<thư mục kết quả>         # tạo lại báo cáo từ kết quả đã lưu, không chạy lại thí nghiệm
```

Chạy từ thư mục gốc. Các kịch bản khác (`compare_early_stop`, `compare_unique_budget`) xem `SCENARIOS` trong `config.py`.

## Luồng hoạt động (cho mỗi dataset, mỗi seed)

1. **Chia dữ liệu** (`pipeline.split_data`, stratified theo seed): 20% là **test** (không đụng tới khi tìm kiếm); 80% còn lại là **train**. Impute và scale được **fit trên train**, test chỉ được transform bằng tham số của train. Sau đó `pipeline.py` chọn một phần train làm **search set**: `min(search_ratio x |train|, search_max_samples)` mẫu, để giữ chi phí fitness chấp nhận được trên dataset lớn. Baseline và mọi thuật toán của cùng (dataset, seed) dùng chung đúng một bộ dữ liệu này (mảng đặt chỉ đọc; `evaluate` kiểm tra lại bằng mã băm dữ liệu).
2. **Vòng wrapper**: thuật toán sinh mask nhị phân -> huấn luyện classifier wrapper (`logreg` mặc định, hoặc `svm`/`rf`, chọn bằng `wrapper_model`) qua **CV k-fold** trên search set (mặc định k = 3, fold cố định trong suốt lần chạy) -> fitness -> thuật toán cập nhật, đến khi dừng.
   `fitness = w x (1 - metric_CV) + (1 - w) x (số feature chọn / tổng feature)`, cần **tối thiểu hóa**. Mặc định `metric = f1`, `w = 0.99`.
3. **Đánh giá cuối**: huấn luyện lại với feature đã chọn trên phần train (`final_train_scope`), chấm trên test, cho `wrapper_model` và các classifier trong `extra_final_models` (mặc định `svm`, `rf`, `lightgbm`). logreg và svm nhạy với feature nhiễu nên là trọng tâm đánh giá chất lượng FS; rf và lightgbm bền với nhiễu nên chủ yếu để kiểm tra tập feature đã chọn có làm giảm hiệu năng so với baseline hay không.
4. **Baseline** dùng toàn bộ feature chạy 1 lần cho mỗi (dataset, seed), ngoài vòng lặp thuật toán, cùng train/test với các thuật toán của seed đó.
5. `seeds` (mặc định 10) quyết định cùng lúc cách chia dữ liệu, các fold CV và random của thuật toán.


## Tiền xử lý và chuẩn bị dữ liệu

**Riêng từng dataset (`preprocess.py`)**: mỗi dataset có một hàm `prepare_<dataset>(df, spec)` trả về dict gồm `X_df` (chỉ cột feature, toàn số, NaN được phép), `y` (0/1), `imputers` và `scalers` (cách impute/scale cho TỪNG cột: `mean|median|most_frequent|zero|None` và `standard|minmax|robust|None`), `label_map` (tùy chọn). Hàm chạy trước khi chia nên chỉ làm việc không học gì từ dữ liệu (bỏ dòng trùng, bỏ cột như `url`, đổi giá trị đặc biệt như -1/số âm thành NaN, clip, log1p). Cột không khai báo imputer/scaler dùng mặc định `impute_strategy`/`scale` trong config.

**Phần chung (`pipeline.load_data`)**, một lần cho mỗi dataset, sai thì báo lỗi ngay chứ không âm thầm bỏ:
1. Gọi hàm prepare của dataset; kiểm tra nhãn gồm đủ {0, 1}, cùng số dòng, mọi cột feature là số (cột không phải số làm báo lỗi kèm tên và ví dụ giá trị).
2. Bỏ cột theo kịch bản (`cfg["drop_cols"][dataset]`): chỉ bỏ cột có trong dữ liệu và có trong danh sách; tên không tồn tại chỉ được ghi vào báo cáo. Bỏ sau preprocess nên số dòng và cách chia giống hệt giữa các kịch bản.
3. Bỏ cột hằng số (`drop_constant_features`, mặc định bật).

Báo cáo của từng dataset (in khi bắt đầu chạy, có trong `report.txt`, lưu ở `preprocess_report.json`): số feature ban đầu (mọi cột trừ nhãn), **danh sách feature bị loại kèm lý do** (bởi preprocess, bởi kịch bản, hằng số), số feature còn lại, số dòng bị loại, số ô NaN, cách impute/scale. Việc loại feature giống nhau ở mọi seed để so sánh tập feature giữa các seed.

**Chia và transform theo seed (`pipeline.split_data`)**: chia train/test, impute + scale fit trên train rồi chỉ transform test (bản này dùng cho bước đánh giá cuối). Trong CV của fitness, để fold validation không ảnh hưởng tham số, impute + scale được fit lại **cho từng fold** (chỉ trên phần train của fold, qua `pipeline.fit_transform_pair`), rồi cache trong `data["fold_data"]` và dùng lại cho mọi lần đánh giá mask (chọn cột theo mask sau khi transform, vì impute/scale làm theo từng cột độc lập). Chi phí là `cv_folds` lần cho mỗi (dataset, seed). Train/test đã xử lý của các seed trong `save_processed_seeds` (mặc định rỗng vì file lớn) được lưu ở `data/processed/<dataset>/seed<k>.npz`.

**Kịch bản bỏ biến hậu kiểm** (`no_post_analysis`): mô phỏng dự đoán trước khi nhấp vào website, chỉ dùng thông tin có ngay từ URL, không dùng biến lấy được sau khi truy cập/phân tích trang (nội dung trang, dịch vụ ngoài như WHOIS, traffic, index). Điền danh sách cột cần bỏ vào `POST_ANALYSIS_DROP` ở đầu `config.py`.

## Thuật toán

- **SA**: một nghiệm, mỗi bước lật `n_flip` bit; nhận nghiệm xấu hơn với xác suất exp(-delta/T); T giảm hình học (`t0`, `cooling`).
- **GA**: tournament, lai ghép đồng nhất, đột biến lật bit, giữ elite.
- **PSO**: PSO nhị phân (Kennedy & Eberhart): vận tốc thực, vị trí = 1 với xác suất sigmoid(v).
- **ACO**: mỗi feature có pheromone cho "chọn" / "bỏ"; kiến xây nghiệm theo xác suất từ pheromone; bay hơi `rho`, kiến tốt nhất vòng đó thêm pheromone, cắt trong `[tau_min, tau_max]` (kiểu MAX-MIN).
- **RS** (random search, bật trong config): mốc so sánh ngẫu nhiên (baseline của thuật toán tìm kiếm).

Tham số nằm trong `CONFIG["optimizers"]`; dùng giá trị mặc định thông dụng, chưa tinh chỉnh siêu tham số (cũng như các classifier); kết quả là so sánh ở cấu hình mặc định cùng ngân sách, nên ghi rõ trong báo cáo. Cần chỉnh theo ngân sách (đặc biệt `t0` của SA, cỡ chênh lệch fitness giữa các nghiệm lân cận).

## Dừng, ngân sách và hội tụ

- **Ngân sách** `max_evals`: mặc định đếm theo **số lần gọi fitness** (`budget_on = "calls"`, kể cả cache hit), công bằng giữa các thuật toán. `"unique"` chỉ đếm lần huấn luyện thật.
- **Dừng sớm** `patience`: mặc định **tắt**. Tốc độ hội tụ vẫn được ghi (`evals_to_best`, `time_to_best_s`) và vẽ trong `convergence_<dataset>.png`.
- **Cache** theo mask, luôn bật cho mọi thuật toán, mỗi lần chạy một cache riêng; mask đã có kết quả thì không tính lại. Không đổi quỹ đạo hay nghiệm, chỉ giảm thời gian. `n_fits` là số lần huấn luyện thật, `cache_hit_rate` = 1 - n_fits/n_evals. GA hưởng lợi nhiều nhất, các thuật toán còn lại (kể cả RS) gần như không trúng cache.

## Kết quả và so sánh

Báo cáo (`report.txt`, in ra màn hình) gồm, cho từng dataset, mean ± std qua các seed:

1. **Chất lượng nghiệm**: `best_fitness`, `search_score` (metric CV lúc tìm kiếm), metric trên test (`final_<model>_<metric>`), `gen_gap` = search_score - test.
2. **Giảm feature**: `n_selected`, `reduction_pct`.
3. **Chi phí và hội tụ**: `n_evals`, `n_fits`, `cache_hit_rate`, `evals_to_best`, `time_to_best_s`, `time_s`.
4. **Tổng quát hóa qua seed**: std của metric test, std số feature, độ ổn định tập feature (Jaccard trung bình các cặp seed; 1 = giống hệt).
5. **Tổng quát hóa qua dataset** (khi chạy 2 dataset): metric trung bình, metric của dataset tệ nhất, hạng trung bình (hạng 1 = tốt nhất trong từng dataset) cho chất lượng, giảm feature và thời gian.

Báo cáo còn có phần tiền xử lý từng dataset và dòng kiểm tra nhất quán dữ liệu (mọi kết quả cùng dataset và seed dùng cùng dấu vân tay dữ liệu).

File xuất ra: `report.txt`, `preprocess_report.json`, `summary.csv`, `stability.csv`, `cross_dataset.csv`, `runs.csv` (từng lần chạy, kèm `swap_delta_mb`, `ram_avail_mb` nếu có psutil), `selected_features.json`, `feature_frequency_<dataset>.csv`, `convergence_<dataset>.png`, `comparison_<dataset>.png`, `raw_results.pkl`.

Lưu ý: Jaccard giữa các seed đo cả tính ngẫu nhiên của thuật toán lẫn độ nhạy với cách chia dữ liệu. Hạng trung bình qua 2 dataset chỉ có 2 mốc nên mang tính mô tả.

## Mở rộng

- **Thêm thuật toán** (vd GWO, WOA): trong `optimizers.py`, kế thừa `BaseOptimizer`, cài `search(self, evaluate, n_features, rng)`, thêm vào `OPTIMIZERS` và `CONFIG["optimizers"]`.
- **Thêm classifier**: trong `models.py`, viết hàm `make_xxx(params)`, thêm vào `MODELS` (và `WRAPPER_POOL` nếu cho dùng trong wrapper) và `CONFIG["models"]`. Cố định `random_state` (cần cho cache).
- **Thêm metric**: thêm hàm `f(y_true, y_pred)` vào `METRICS` trong `metrics.py`, rồi đặt `CONFIG["metric"]`.
- **Thêm bộ dữ liệu**: thêm mục vào `CONFIG["dataset_specs"]` (`raw_path`, `target_col`, `positive_label`), viết hàm `prepare_<tên>` trong `preprocess.py` và đăng ký vào `PREPROCESSORS`, thêm tên vào `CONFIG["datasets"]` (và `POST_ANALYSIS_DROP` nếu cần).
- **Xử lý riêng cho dataset**: sửa hàm `prepare_<tên>` (xem phần Tiền xử lý). Việc fit impute/scale, chia train/test, bỏ cột theo kịch bản đã có sẵn ở `pipeline.py`.
