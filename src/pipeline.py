"""
pipeline.py - Luồng chạy cho MỘT (dataset, thuật toán, seed): chỉ chạy và TRẢ VỀ kết quả (không in, không so sánh).
Việc điều phối vòng lặp nằm ở main.py; việc đọc, in, so sánh kết quả nằm ở evaluate.py.

Pipeline ĐỘC LẬP với cách từng dataset tiền xử lý: preprocess.py (riêng từng dataset) trả về bảng feature, nhãn 0/1 và
cách impute/scale cho từng cột; pipeline làm phần chung: kiểm tra, bỏ cột theo kịch bản, bỏ cột hằng, chia train/test,
fit impute/scale (chỉ trên train), chọn search set, tạo fold CV.

Chuẩn bị dữ liệu:
  0. load_data       : MỘT lần cho mỗi dataset (không phụ thuộc seed): đọc CSV -> preprocess riêng -> kiểm tra
                       (nhãn {0,1}, toàn số) -> bỏ cột theo kịch bản (cfg["drop_cols"]) -> bỏ cột hằng -> báo cáo

Các bước của một lần chạy (run_one):
  1. split_data      : chia train/test (stratified, theo seed), fit impute/scale trên train, chọn search set, tạo các
                       fold CV; impute + scale được fit lại cho TỪNG fold (chỉ trên phần train của fold) và cache một lần.
                       Mọi thuật toán cùng (dataset, seed) dùng chung đúng một đối tượng dữ liệu này (mảng chỉ đọc)
  2. build_fitness   : fitness(mask) = trung bình metric qua k fold (dữ liệu fold đã cache), cộng phạt số feature
  3. optimizer.run   : thuật toán tìm mask tốt nhất (có cache, đo thời gian)
  4. evaluate_subset : huấn luyện lần cuối trên phần train với feature đã chọn, chấm trên test (cho mỗi classifier cuối)
"""
import gc
import hashlib
import json
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.config import final_models
from src.metrics import EMPTY_PENALTY, METRICS, fitness_value, get_metric, score_from_fitness
from src.models import MODELS, WRAPPER_POOL, get_model
from src.optimizers import OPTIMIZERS, get_optimizer
from src.preprocess import PREPROCESSORS


IMPUTERS = ("mean", "median", "most_frequent", "zero")
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def default_scaler(cfg):
    """cfg['scale'] -> tên scaler mặc định (True = standard, False/None = không scale)."""
    s = cfg["scale"]
    return "standard" if s is True else (None if s in (False, None) else s)


# ----------------------------------------------------------------------------
# Kiểm tra cấu hình (chạy một lần ở đầu, để lỗi cấu hình báo ngay thay vì sau nhiều giờ)
# ----------------------------------------------------------------------------
def check_config(cfg):
    if cfg["wrapper_model"] not in WRAPPER_POOL:
        raise ValueError(f"wrapper_model phải thuộc {WRAPPER_POOL}, hiện là '{cfg['wrapper_model']}'")
    for m in final_models(cfg):
        if m not in MODELS or m not in cfg["models"]:
            raise ValueError(f"Classifier '{m}' chưa được đăng ký trong models.MODELS hoặc thiếu trong cfg['models']")
        get_model(m, cfg["models"][m])      # tạo thử: thiếu thư viện (vd lightgbm) hoặc sai tham số thì báo ngay
    for o in cfg["optimizers"]:
        if o not in OPTIMIZERS:
            raise ValueError(f"Thuật toán '{o}' chưa được đăng ký trong optimizers.OPTIMIZERS: {list(OPTIMIZERS)}")
    for d in cfg["datasets"]:
        if d not in cfg["dataset_specs"] or d not in PREPROCESSORS:
            raise ValueError(f"Dataset '{d}' cần có trong cfg['dataset_specs'] và preprocess.PREPROCESSORS")
    for d, cols in cfg["drop_cols"].items():
        if d not in cfg["dataset_specs"]:
            raise ValueError(f"cfg['drop_cols'] có dataset '{d}' không tồn tại trong dataset_specs")
        if not isinstance(cols, (list, tuple)):
            raise ValueError(f"cfg['drop_cols']['{d}'] phải là list tên cột")
    if cfg["impute_strategy"] is not None and cfg["impute_strategy"] not in IMPUTERS:
        raise ValueError(f"impute_strategy phải là None hoặc một trong {IMPUTERS}")
    if default_scaler(cfg) is not None and default_scaler(cfg) not in SCALERS:
        raise ValueError(f"scale phải là None hoặc một trong {list(SCALERS)}")
    if cfg["metric"] not in METRICS:
        raise ValueError(f"metric phải thuộc {list(METRICS)}")
    if not 0 < cfg["w"] <= 1:
        raise ValueError("w phải nằm trong (0, 1]")
    if cfg["cv_folds"] < 2:
        raise ValueError("cv_folds phải >= 2")
    if cfg["final_train_scope"] not in ("full_train", "rest"):
        raise ValueError("final_train_scope phải là 'full_train' hoặc 'rest'")
    if cfg["budget_on"] not in ("calls", "unique"):
        raise ValueError("budget_on phải là 'calls' hoặc 'unique'")


# ----------------------------------------------------------------------------
# Dữ liệu
# ----------------------------------------------------------------------------
def _check_numeric(X_df, context):
    """Mọi cột feature phải là số. Cột không phải số làm báo lỗi (kèm ví dụ giá trị) thay vì bị âm thầm bỏ."""
    bad = [c for c in X_df.columns if not (pd.api.types.is_numeric_dtype(X_df[c]) or pd.api.types.is_bool_dtype(X_df[c]))]
    if bad:
        detail = "; ".join(f"'{c}' (vd {X_df[c].dropna().unique()[:3].tolist()})" for c in bad[:10])
        raise ValueError(
            f"{context}: {len(bad)} cột feature không phải số: {detail}.\n"
            f"Cột định danh (URL, id...) cần được bỏ, cột số bị đọc thành chuỗi cần được sửa, "
            f"trong hàm prepare_<dataset> của preprocess.py.")


def load_data(name, cfg):
    """Chuẩn bị dữ liệu của một dataset (gọi 1 lần, không phụ thuộc seed). Trả về
    base = {'name', 'X_df', 'y', 'feature_names', 'col_specs', 'report'}.

    1. đọc CSV, gọi hàm preprocess riêng của dataset (preprocess.PREPROCESSORS)
    2. kiểm tra kết quả: nhãn đúng {0, 1}, cùng số dòng, cột feature toàn số
    3. bỏ cột theo kịch bản (cfg['drop_cols'][name]): chỉ cột có thật và có trong danh sách; tên không có chỉ báo cáo
    4. bỏ cột hằng số (tùy chọn drop_constant_features)
    5. gom cách impute/scale của từng cột còn lại (col_specs) và lập báo cáo
    """
    spec = cfg["dataset_specs"][name]
    path = spec["raw_path"]
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu gốc của '{name}': {path}\n"
            f"Hãy đặt file CSV vào đúng đường dẫn trên (xem README), hoặc chạy bộ còn lại bằng "
            f"--datasets <tên> / overrides={{'datasets': [...]}}.")
    df = pd.read_csv(path)
    n_raw_rows, n_raw_cols = df.shape
    target = spec["target_col"]
    if target not in df.columns:
        raise KeyError(f"Dataset '{name}': không có cột nhãn '{target}'. Các cột: {list(df.columns)[:10]}...")
    raw_features = [c for c in df.columns if c != target]

    # 1. Tiền xử lý riêng của dataset
    out = PREPROCESSORS[name](df.copy(), spec)
    X_df, y = out["X_df"].reset_index(drop=True), np.asarray(out["y"]).astype(int)

    # 2. Kiểm tra
    if len(X_df) != len(y):
        raise ValueError(f"Preprocess của '{name}': số dòng feature ({len(X_df)}) khác số nhãn ({len(y)})")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Preprocess của '{name}': nhãn phải gồm đủ cả 2 lớp 0 và 1, hiện có {np.unique(y).tolist()}")
    if target in X_df.columns:
        raise ValueError(f"Preprocess của '{name}': X_df vẫn còn cột nhãn '{target}'")
    _check_numeric(X_df, f"Dataset '{name}'")
    n_inf = int(np.isinf(X_df.to_numpy(dtype=float)).sum())
    X_df = X_df.astype(float).replace([np.inf, -np.inf], np.nan)
    dropped = [{"name": c, "reason": "bị loại bởi preprocess riêng của dataset"} for c in raw_features if c not in X_df.columns]

    # 3. Bỏ cột theo kịch bản: chỉ cột tồn tại và có trong danh sách
    listed = list(cfg["drop_cols"].get(name, []))
    present = [c for c in listed if c in X_df.columns]
    absent = [c for c in listed if c not in X_df.columns]
    dropped += [{"name": c, "reason": "bị loại theo kịch bản (cfg['drop_cols'])"} for c in present]
    X_df = X_df.drop(columns=present)

    # 4. Cột hằng số (không dùng nhãn; hằng số trên toàn dữ liệu thì hằng số trên mọi cách chia)
    if cfg["drop_constant_features"]:
        const = [c for c in X_df.columns if X_df[c].nunique(dropna=True) <= 1]
        dropped += [{"name": c, "reason": "hằng số (chỉ 1 giá trị duy nhất)"} for c in const]
        X_df = X_df.drop(columns=const)
    if X_df.shape[1] == 0:
        raise ValueError(f"Dataset '{name}': không còn feature nào sau tiền xử lý")

    # 5. Impute/scale từng cột do preprocess khai báo; cột không khai báo dùng mặc định của config
    imputers, scalers = out.get("imputers", {}), out.get("scalers", {})
    col_specs = []
    for c in X_df.columns:
        imp, sc = imputers.get(c, cfg["impute_strategy"]), scalers.get(c, default_scaler(cfg))
        if imp is not None and imp not in IMPUTERS:
            raise ValueError(f"Preprocess của '{name}': cột '{c}' có imputer '{imp}' không hợp lệ ({IMPUTERS} hoặc None)")
        if sc is not None and sc not in SCALERS:
            raise ValueError(f"Preprocess của '{name}': cột '{c}' có scaler '{sc}' không hợp lệ ({list(SCALERS)} hoặc None)")
        col_specs.append((imp, sc))
    transforms = {}
    for imp, sc in col_specs:
        key = f"impute={imp}, scale={sc}"
        transforms[key] = transforms.get(key, 0) + 1

    label_map = out.get("label_map", {"1": "1", "0": "0"})
    report = {
        "dataset": name, "raw_path": str(path), "scenario_drop_cols": listed,
        "n_raw_rows": n_raw_rows, "n_raw_columns": n_raw_cols, "target_col": target,
        "n_features_initial": len(raw_features),              # mọi cột của file trừ cột nhãn
        "n_features_dropped": len(dropped),
        "dropped_features": dropped,                          # [{name, reason}]
        "scenario_drop_not_found": absent,                    # có trong cfg['drop_cols'] nhưng không có trong dữ liệu
        "n_features_final": X_df.shape[1],                    # số feature đưa vào thuật toán tối ưu
        "n_rows_final": len(y), "n_rows_dropped": n_raw_rows - len(y),
        "n_inf_cells_to_nan": n_inf,
        "n_nan_cells": int(X_df.isna().sum().sum()),          # sẽ được impute trên train
        "transforms": transforms,                             # {"impute=median, scale=standard": số cột}
        "label_encoding": label_map,
        "n_positive": int(y.sum()), "n_negative": int((1 - y).sum()),
    }
    out_dir = cfg["processed_dir"] / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preprocess_report.json").write_text(
        json.dumps({**report, "feature_names": list(X_df.columns)}, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    return {"name": name, "X": X_df.to_numpy(dtype=float), "y": y, "feature_names": list(X_df.columns),
            "col_specs": col_specs, "report": report}


def fit_transform_pair(X_fit, X_other, col_specs, name=""):
    """Impute + scale với tham số học CHỈ từ X_fit, áp cho cả X_fit và X_other. Trả về (X_fit', X_other').

    col_specs: list (imputer, scaler) cho từng cột (do preprocess của dataset khai báo). Các cột cùng cách xử lý
    được fit chung một lần; mỗi cột vẫn độc lập với nhau. Dùng cho (train, test) và cho (train của fold,
    validation của fold) nên fold validation không ảnh hưởng tham số.
    """
    A, B = np.empty(X_fit.shape), np.empty(X_other.shape)
    groups = {}
    for j, sp in enumerate(col_specs):
        groups.setdefault(sp, []).append(j)
    for (imp, sc), idx in groups.items():
        xf, xo = X_fit[:, idx], X_other[:, idx]
        steps = []
        if imp:
            steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)
                          if imp == "zero" else SimpleImputer(strategy=imp, keep_empty_features=True)))
        elif np.isnan(xf).any() or np.isnan(xo).any():
            raise ValueError(f"Dữ liệu '{name}': các cột {idx[:5]}... còn NaN nhưng không có imputer")
        if sc:
            steps.append(("scaler", SCALERS[sc]()))
        if steps:
            t = Pipeline(steps).fit(xf)
            xf, xo = t.transform(xf), t.transform(xo)
        A[:, idx], B[:, idx] = xf, xo
    return A, B


def split_data(base, cfg, seed):
    """Chia train/test, rồi chọn search set và tạo dữ liệu cho các fold CV (theo seed).

        tổng  = test (test_ratio, KHÔNG đụng tới khi tìm kiếm) + train; impute/scale fit trên train (cho bước cuối)
        train = search (min(search_ratio * |train|, search_max_samples), dùng cho wrapper) + rest
                final train = toàn bộ train ("full_train") hoặc chỉ rest ("rest")
        CV của fitness: với MỖI fold, impute + scale được fit lại chỉ trên phần train của fold đó
        (fold validation không ảnh hưởng tham số), rồi dữ liệu đã transform được CACHE trong
        data["fold_data"] và dùng lại cho mọi lần đánh giá mask. Chi phí preprocessing là
        cv_folds lần cho mỗi (dataset, seed), không lặp lại ở mỗi lần đánh giá fitness.
    """
    X_all, y_all = base["X"], base["y"]
    tr_idx, te_idx = train_test_split(np.arange(len(y_all)), test_size=cfg["test_ratio"],
                                      stratify=y_all, random_state=seed)
    X_raw, y = X_all[tr_idx], y_all[tr_idx]        # train CHƯA impute/scale: để fit lại preprocessing cho từng fold
    n_nan_train, n_nan_test = int(np.isnan(X_raw).sum()), int(np.isnan(X_all[te_idx]).sum())
    X, X_test = fit_transform_pair(X_raw, X_all[te_idx], base["col_specs"], base["name"])   # fit trên TOÀN train
    y_test = y_all[te_idx]
    train_idx = np.arange(len(y))

    n_search = int(round(cfg["search_ratio"] * len(train_idx)))
    if cfg["search_max_samples"]:
        n_search = min(n_search, cfg["search_max_samples"])
    if n_search >= len(train_idx):
        search_idx, rest_idx = train_idx, np.array([], dtype=int)
    else:
        search_idx, rest_idx = train_test_split(
            train_idx, train_size=n_search, stratify=y[train_idx], random_state=seed)

    if cfg["final_train_scope"] == "full_train":
        final_idx = train_idx
    else:  # "rest"
        if len(rest_idx) == 0:
            raise ValueError("final_train_scope='rest' cần search_ratio < 1")
        final_idx = rest_idx
    if cfg["final_max_samples"] and len(final_idx) > cfg["final_max_samples"]:
        final_idx, _ = train_test_split(final_idx, train_size=cfg["final_max_samples"],
                                        stratify=y[final_idx], random_state=seed)

    # Fold CV cho fitness: chia MỘT LẦN cho mỗi seed, mọi ứng viên dùng chung (tránh fitness bị nhiễu).
    # Mỗi fold: fit impute + scale chỉ trên phần train của fold, transform cả phần validation, rồi cache.
    X_search_raw, y_search = X_raw[search_idx], y[search_idx]
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    fold_data = []
    for tr, va in skf.split(X_search_raw, y_search):
        X_tr, X_va = fit_transform_pair(X_search_raw[tr], X_search_raw[va], base["col_specs"], base["name"])
        fold_data.append((X_tr, y_search[tr], X_va, y_search[va]))

    X_final, y_final = X[final_idx], y[final_idx]
    del X, X_raw, X_search_raw, X_all

    info = {"seed": seed, "n_train": len(tr_idx), "n_test": len(te_idx),
            "nan_imputed_train": n_nan_train, "nan_imputed_test": n_nan_test,
            "positive_rate_train": float(y.mean()), "positive_rate_test": float(y_test.mean()),
            "transforms": base["report"]["transforms"], "fit_on": "train (test chỉ được transform)",
            "fold_preprocess": f"impute/scale fit lại trên phần train của từng fold ({cfg['cv_folds']} lần)"}
    data = {
        "y_search": y_search, "fold_data": fold_data,    # không giữ X_search đã scale bằng toàn train, tránh dùng nhầm
        "X_final": X_final, "y_final": y_final,
        "X_test": X_test, "y_test": y_test,
        "n_features": X_final.shape[1], "feature_names": base["feature_names"], "split_info": info,
    }
    if seed in cfg["save_processed_seeds"]:
        d = cfg["processed_dir"] / base["name"]
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"seed{seed}.npz", X_train=X_final, y_train=y_final, X_test=X_test, y_test=y_test,
                            feature_names=np.array(base["feature_names"]))
    # Dữ liệu dùng chung cho mọi thuật toán của (dataset, seed): đặt chỉ đọc để không thuật toán nào sửa được,
    # và lấy "dấu vân tay" để evaluate kiểm tra mọi kết quả cùng (dataset, seed) dùng đúng cùng dữ liệu.
    for a in _all_arrays(data):
        a.flags.writeable = False
    data["fingerprint"] = data_fingerprint(data)
    return data


def _all_arrays(data):
    """Mọi mảng thuật toán nhìn thấy: nhãn search, dữ liệu từng fold, train cuối, test."""
    arrays = [data[k] for k in ("y_search", "X_final", "y_final", "X_test", "y_test")]
    for fold in data["fold_data"]:
        arrays += list(fold)
    return arrays


def data_fingerprint(data):
    """Mã băm ngắn của toàn bộ dữ liệu thuật toán nhìn thấy: ma trận X (đã transform), nhãn, dữ liệu từng fold CV."""
    h = hashlib.sha1()
    for a in _all_arrays(data):
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()[:12]


def data_info(base, data):
    """Kích thước dữ liệu và các phần chia (để in trong báo cáo)."""
    return {"n_samples": len(base["y"]), "n_features": data["n_features"],
            "n_search": len(data["y_search"]), "n_final_train": len(data["y_final"]),
            "n_test": len(data["y_test"]), "phishing_rate": float(base["y"].mean())}


# ----------------------------------------------------------------------------
# Fitness
# ----------------------------------------------------------------------------
def build_fitness(model_name, data, cfg):
    """Trả về hàm fitness(mask) -> số (cần tối thiểu hóa)."""
    metric = get_metric(cfg["metric"])
    params = cfg["models"][model_name]
    fold_data = data["fold_data"]               # đã impute/scale riêng cho từng fold (cache, tính một lần)
    n_features = data["n_features"]

    def fitness(mask):
        k = int(mask.sum())
        if k == 0:
            return EMPTY_PENALTY
        scores = []
        for X_tr, y_tr, X_va, y_va in fold_data:
            model = get_model(model_name, params)
            model.fit(X_tr[:, mask], y_tr)      # impute/scale theo từng cột độc lập: chọn cột sau khi transform là đủ
            scores.append(metric(y_va, model.predict(X_va[:, mask])))
        return fitness_value(float(np.mean(scores)), k, n_features, cfg["w"])

    return fitness


def warm_up(model_name, data, cfg):
    """Chạy thử một lần fitness trước khi đo thời gian, để lần chạy đầu không bị chậm vì khởi động."""
    build_fitness(model_name, data, cfg)(np.ones(data["n_features"], dtype=bool))


# ----------------------------------------------------------------------------
# Đánh giá cuối
# ----------------------------------------------------------------------------
def evaluate_subset(mask, data, cfg):
    """Huấn luyện từng classifier cuối trên phần train với feature được chọn, chấm trên test.

    Trả về {tên_model: {tên_metric: giá_trị}}.
    """
    out = {}
    for name in final_models(cfg):
        model = get_model(name, cfg["models"][name])
        model.fit(data["X_final"][:, mask], data["y_final"])
        pred = model.predict(data["X_test"][:, mask])
        out[name] = {m: fn(data["y_test"], pred) for m, fn in METRICS.items()}
        del model, pred
        gc.collect()
    return out


# ----------------------------------------------------------------------------
# Một lần chạy thuật toán + baseline
# ----------------------------------------------------------------------------
def run_one(dataset, optimizer_name, data, cfg, seed):
    """Chạy một thuật toán một lần với một seed. Trả về dict kết quả (không in gì)."""
    model_name = cfg["wrapper_model"]
    fitness_fn = build_fitness(model_name, data, cfg)
    optimizer = get_optimizer(optimizer_name, cfg["optimizers"][optimizer_name])
    n_features = data["n_features"]

    gc.collect()                                       # tránh GC của lần trước chen vào phép đo
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    out = optimizer.run(fitness_fn, n_features, seed, cfg["max_evals"], cfg["patience"],
                        cfg["min_delta"], cfg["budget_on"])
    time_s = time.perf_counter() - t_wall
    cpu_s = time.process_time() - t_cpu

    # Hội tụ: lần gọi đầu tiên đạt nghiệm tốt nhất cuối cùng (sai lệch trong min_delta)
    hist = np.array(out["history"])
    best_idx = int(np.argmax(hist <= hist[-1] + cfg["min_delta"]))
    n_calls, n_fits = out["n_calls"], out["n_fits"]

    mask = out["best_mask"]
    k = int(mask.sum())
    return {
        "dataset": dataset, "optimizer": optimizer_name, "seed": seed, "wrapper_model": model_name,
        "data_fingerprint": data["fingerprint"],       # mã băm dữ liệu đã dùng (evaluate kiểm tra tính nhất quán)
        # Chất lượng nghiệm trong lúc tìm kiếm
        "best_fitness": out["best_fitness"],
        "search_score": score_from_fitness(out["best_fitness"], k, n_features, cfg["w"]),  # metric CV trên search set
        # Số feature
        "n_selected": k, "n_features": n_features,
        # Chi phí và tốc độ hội tụ
        "n_evals": n_calls,                            # số lần gọi fitness (tính cả cache hit)
        "n_fits": n_fits,                              # số lần huấn luyện thật
        "cache_hit_rate": 1.0 - n_fits / n_calls,
        "stop_reason": out["stop_reason"],
        "evals_to_best": best_idx + 1,
        "time_to_best_s": out["times"][best_idx],
        "time_s": time_s,                              # thời gian thật của phần tìm kiếm (cache luôn bật)
        "cpu_s": cpu_s,
        # Chất lượng trên test (cho từng classifier cuối): {model: {metric: value}}
        "final": evaluate_subset(mask, data, cfg),
        # Dữ liệu thô cho biểu đồ hội tụ và so sánh tập feature
        "history": out["history"], "times": out["times"], "mask": mask,
    }


def run_baseline(dataset, data, cfg, seed):
    """Mốc so sánh: dùng TOÀN BỘ feature, không tìm kiếm. Chạy 1 lần cho mỗi (dataset, seed),
    nằm ngoài vòng lặp thuật toán. Dùng cùng train/test với các thuật toán của seed đó."""
    mask = np.ones(data["n_features"], dtype=bool)
    nan = np.nan
    return {
        "dataset": dataset, "optimizer": "all_features", "seed": seed, "wrapper_model": cfg["wrapper_model"],
        "data_fingerprint": data["fingerprint"],
        "best_fitness": nan, "search_score": nan,
        "n_selected": data["n_features"], "n_features": data["n_features"],
        "n_evals": nan, "n_fits": nan, "cache_hit_rate": nan, "stop_reason": "-",
        "evals_to_best": nan, "time_to_best_s": nan, "time_s": nan, "cpu_s": nan,
        "final": evaluate_subset(mask, data, cfg),
        "history": [], "times": [], "mask": mask,
    }
