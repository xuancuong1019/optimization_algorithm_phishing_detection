"""
preprocess.py - Tiền xử lý RIÊNG TỪNG DATASET

Mỗi dataset có 1 hàm  prepare_xxx(df, spec) -> dict, nhận bảng gốc (DataFrame đọc từ CSV) và spec của dataset
(CONFIG["dataset_specs"][tên]), rồi trả về dict gồm:

    "X_df"       : DataFrame chỉ gồm các cột feature (đã loại cột nhãn, cột định danh như 'url', và mọi cột/dòng
                   dataset muốn bỏ). Phải toàn là số; NaN được phép (sẽ được impute bởi imputers bên dưới).
    "y"          : nhãn 0/1 (np.ndarray) cùng số dòng với X_df (1 = lớp dương, thường là phishing).
    "imputers"   : {tên cột: cách impute}  - mean | median | most_frequent | zero | None (không impute)
    "scalers"    : {tên cột: cách scale}   - standard | minmax | robust | None (không scale)
    "label_map"  : (tùy chọn) {"1": giá trị nhãn gốc ứng với 1, "0": giá trị nhãn gốc ứng với 0} để ghi báo cáo

Cột nào không có trong "imputers"/"scalers" thì pipeline dùng giá trị mặc định trong CONFIG (impute_strategy, scale).

Quy ước: hàm này chạy TRƯỚC khi chia train/test, nên chỉ được làm các việc KHÔNG học gì từ dữ liệu và không dùng nhãn
để quyết định: bỏ dòng trùng (nhớ bỏ cả phần tử tương ứng của y), bỏ cột, đổi giá trị đặc biệt (vd -1, số âm) thành NaN,
biến đổi từng giá trị (log1p, clip). Những gì cần HỌC từ dữ liệu (giá trị impute, tham số scaler) KHÔNG làm ở đây:
chỉ khai báo bằng "imputers"/"scalers", pipeline sẽ fit trên train (và trên train của từng fold CV, để tránh rò rỉ)
rồi áp cho phần còn lại. Impute và scale theo TỪNG CỘT độc lập (để chọn cột theo mask sau khi transform cho kết quả
giống transform riêng các cột được chọn).

Cột/dòng dataset bỏ ở đây sẽ được pipeline tự phát hiện (so với file gốc) và ghi vào báo cáo.

Thêm bộ dữ liệu mới: thêm mục vào CONFIG["dataset_specs"], viết hàm prepare_xxx ở đây, đăng ký vào PREPROCESSORS.
"""
# ----------------------------------------------------------------------------
# Hàm tiện ích dùng chung cho các hàm prepare_xxx
# ----------------------------------------------------------------------------
def encode_label(series, spec):
    """Nhãn phải có đúng 2 giá trị (không thiếu); positive_label -> 1, giá trị còn lại -> 0.
    Trả về (y, label_map)."""
    target = spec["target_col"]
    if series.isna().any():
        raise ValueError(f"Cột nhãn '{target}' có {int(series.isna().sum())} giá trị thiếu")
    values = series.unique().tolist()
    if len(values) != 2:
        raise ValueError(f"Cột nhãn '{target}' phải có đúng 2 giá trị, hiện có {len(values)}: {values[:10]}")
    if spec["positive_label"] not in values:
        raise ValueError(f"positive_label={spec['positive_label']!r} không nằm trong các giá trị nhãn {values}")
    y = (series == spec["positive_label"]).astype(int).to_numpy()
    label_map = {"1": spec["positive_label"], "0": [v for v in values if v != spec["positive_label"]][0]}
    return y, label_map


def uniform(columns, value):
    """{cột: value} cho mọi cột. Dùng để khai báo cùng một cách impute/scale cho cả bảng."""
    return {c: value for c in columns}


# ----------------------------------------------------------------------------
# Hannousse & Yahiouche (2021): cột 'url' (chuỗi định danh), nhãn chữ 'phishing'/'legitimate'
# ----------------------------------------------------------------------------
def prepare_hannousse(df, spec):
    import numpy as np  # chỉ dùng numpy/pandas; nếu đầu file đã import thì có thể bỏ dòng này

    df = df.copy()
    target = spec["target_col"]

    # ---------- Hằng số khai báo ----------
    CONST_COLS = ["nb_or", "ratio_nullHyperlinks", "ratio_intRedirection",
                  "ratio_intErrors", "submit_email", "sfh"]
    RATIO_100 = ["links_in_tags", "ratio_intMedia", "ratio_extMedia", "safe_anchor"]
    RATIO_01 = ["ratio_digits_url", "ratio_digits_host", "ratio_intHyperlinks",
                "ratio_extHyperlinks", "ratio_extErrors", "ratio_extRedirection"]
    LOG1P_COLS = [
        "domain_registration_length", "web_traffic",
        "char_repeat", "avg_word_path", "longest_word_path", "length_url", "nb_hyperlinks",
        "length_words_raw", "length_hostname", "shortest_word_path", "shortest_words_raw",
        "nb_slash", "shortest_word_host", "avg_word_host", "longest_word_host", "nb_redirection",
        "nb_extCSS", "longest_words_raw", "avg_words_raw", "nb_hyphens", "nb_dots",
        "nb_percent", "nb_dollar", "nb_comma", "nb_space", "nb_semicolumn", "nb_colon",
        "http_in_path", "nb_at", "nb_and", "nb_underscore", "nb_eq", "nb_com",
        "phish_hints", "nb_qm",
    ]
    BINARY_COLS = [
        "ip", "https_token", "punycode", "port", "tld_in_path", "tld_in_subdomain",
        "abnormal_subdomain", "prefix_suffix", "random_domain", "shortening_service",
        "path_extension", "domain_in_brand", "brand_in_subdomain", "brand_in_path",
        "suspecious_tld", "nb_tilde", "nb_star", "nb_dslash", "nb_external_redirection",
        "external_favicon", "login_form", "iframe", "popup_window", "onmouseover",
        "right_clic", "empty_title", "domain_in_title", "domain_with_copyright",
        "whois_registered_domain", "dns_record", "google_index",
    ]
    SCALE_STANDARD = [
        "domain_age", "char_repeat", "avg_word_path", "longest_word_path", "length_url",
        "nb_hyperlinks", "length_words_raw", "length_hostname", "shortest_word_path",
        "shortest_words_raw", "nb_slash", "shortest_word_host", "avg_word_host",
        "longest_word_host", "nb_redirection", "nb_www", "page_rank",
    ]
    SCALE_ROBUST = ["domain_registration_length", "web_traffic", "nb_extCSS",
                    "longest_words_raw", "avg_words_raw", "nb_hyphens", "nb_dots"]
    SCALE_MINMAX = [
        "nb_percent", "nb_dollar", "nb_comma", "nb_space", "nb_semicolumn", "nb_colon",
        "http_in_path", "nb_at", "nb_and", "nb_underscore", "nb_eq", "nb_com",
        "phish_hints", "nb_qm", "nb_subdomains", "statistical_report",
    ]
    IMPUTE_MEDIAN = ["domain_age", "domain_registration_length"]

    # ---------- 1. Bỏ dòng trùng (trước khi tách X_df / y) ----------
    df = df.drop_duplicates(subset=["url"], keep="last")
    raw_feat_cols = [c for c in df.columns if c not in (target, "url")]
    df = df.drop_duplicates(subset=raw_feat_cols, keep="first").reset_index(drop=True)
    y, label_map = encode_label(df[target], spec)

    # ---------- 2. Bỏ cột định danh, nhãn và 6 cột hằng số ----------
    X_df = df.drop(columns=[target, "url"] + CONST_COLS).astype(float)
    assert X_df.shape[1] == 81, f"Kỳ vọng 81 cột feature, hiện có {X_df.shape[1]}"

    # ---------- 3. Giá trị đặc biệt (TRƯỚC log1p) ----------
    X_df.loc[X_df["domain_age"] < 0, "domain_age"] = np.nan
    X_df.loc[X_df["domain_registration_length"] <= 0, "domain_registration_length"] = np.nan
    X_df.loc[X_df["web_traffic"] == 0, "web_traffic"] = 20_000_000.0

    # ---------- 4. Biến đổi tĩnh ----------
    for c in RATIO_100:
        X_df[c] = (X_df[c] / 100.0).clip(0.0, 1.0)
    for c in RATIO_01:
        X_df[c] = X_df[c].clip(0.0, 1.0)
    for c in LOG1P_COLS:
        # NaN được bỏ qua khi tính min; chỉ chặn giá trị <= -1 làm log1p ra NaN/-inf
        if X_df[c].min() <= -1:
            raise ValueError(f"Cột '{c}' có giá trị <= -1, không thể log1p")
        X_df[c] = np.log1p(X_df[c])

    # ---------- Khai báo imputers / scalers cho đủ 81 cột ----------
    imputers = uniform(X_df.columns, None)
    for c in IMPUTE_MEDIAN:
        imputers[c] = "median"

    scalers = uniform(X_df.columns, None)           # 31 nhị phân + 10 tỷ lệ giữ None
    for cols, how in ((SCALE_STANDARD, "standard"),
                      (SCALE_ROBUST, "robust"),
                      (SCALE_MINMAX, "minmax")):
        for c in cols:
            scalers[c] = how

    # ---------- Kiểm tra xác minh ----------
    feat = set(X_df.columns)
    assert set(imputers) == feat and set(scalers) == feat, "imputers/scalers chưa đủ 81 cột"
    assert len(LOG1P_COLS) == 35 and len(set(LOG1P_COLS)) == 35
    assert len(BINARY_COLS) == 31 and len(RATIO_100) + len(RATIO_01) == 10
    assert (len(SCALE_STANDARD), len(SCALE_ROBUST), len(SCALE_MINMAX)) == (17, 7, 16)
    assert sum(v is None for v in scalers.values()) == 41
    assert sum(v == "median" for v in imputers.values()) == 2
    assert sum(v is None for v in imputers.values()) == 79
    assert len(X_df) == len(y)
    assert set(BINARY_COLS) | set(RATIO_100) | set(RATIO_01) == {c for c, v in scalers.items() if v is None}
    assert not np.isinf(X_df.to_numpy()).any(), "X_df chứa giá trị vô cực"

    return {"X_df": X_df, "y": y, "label_map": label_map,
            "imputers": imputers, "scalers": scalers}


# ----------------------------------------------------------------------------
# Vrbancic et al. (2020): toàn bộ cột là feature số, nhãn 0/1 ở cột 'phishing'
# ----------------------------------------------------------------------------
def prepare_vrbancic(df, spec):
    y, label_map = encode_label(df[spec["target_col"]], spec)
    X_df = df.drop(columns=[spec["target_col"]])

    # TODO (nhóm chốt): giá trị -1 = thành phần URL không tồn tại (có thể đổi thành NaN hoặc giữ nguyên làm
    # mã đặc biệt); bỏ dòng trùng; khai báo impute/scale riêng cho từng cột nếu cần.
    return {"X_df": X_df, "y": y, "label_map": label_map,
            "imputers": uniform(X_df.columns, "median"),
            "scalers": uniform(X_df.columns, "standard")}


# Đăng ký: tên dataset -> hàm tiền xử lý riêng
PREPROCESSORS = {
    "hannousse": prepare_hannousse,
    "vrbancic": prepare_vrbancic,
}
