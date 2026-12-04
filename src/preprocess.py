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

Cấu trúc của file này
---------------------
  1. Hàm tiện ích chung (encode_label, uniform)
  2. Biến đổi tĩnh (stateless) + apply_plan: thực thi "bảng kế hoạch" xử lý từng nhóm cột
  3. prepare_hannousse : bảng chốt mục 4.2 của EDA 01 (dataset_B_05_2020)
  4. prepare_vrbancic  : bảng chốt mục 1.2 - 1.4 của EDA 02 (dataset_small)

Mỗi "kế hoạch" (plan) là danh sách các nhóm, mỗi nhóm = (tên nhóm, [cột], [biến đổi tĩnh], imputer, scaler).
apply_plan KIỂM TRA mọi cột còn lại của X_df đều có trong plan (và ngược lại): gõ sai tên cột hay sót cột sẽ báo lỗi
ngay thay vì âm thầm dùng cấu hình mặc định.
"""
import numpy as np


# ============================================================================
# 1. Hàm tiện ích dùng chung cho các hàm prepare_xxx
# ============================================================================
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


# ============================================================================
# 2. Biến đổi tĩnh (stateless): mỗi hàm nhận DataFrame/Series và trả về cùng kiểu.
#    Không học gì từ dữ liệu -> an toàn khi chạy trước lúc chia train/test.
# ============================================================================
def neg1_to_nan(x):          # -1 = "tra cứu thất bại" -> NaN (sẽ được impute trên train)
    return x.where(x != -1)


def neg_to_nan(x):           # mọi giá trị âm -> NaN
    return x.where(x >= 0)


def nonpos_to_nan(x):        # giá trị <= 0 -> NaN (gộp mã thiếu -1 và số 0 "thiếu ẩn")
    return x.where(x > 0)


def neg1_to_zero(x):         # -1 = "URL không có phần này" -> 0 (cột đếm của phần đó coi như 0 ký tự)
    return x.where(x != -1, 0.0)


def shift_up(x):             # mã {-1, 0} -> {0, 1}: chỉ báo "có phần này" (không được đổi -1 -> 0 vì cột thành hằng số)
    return x + 1.0


def log1p(x):                # nén đuôi phải; chỉ dùng cho cột min >= 0
    return np.log1p(x)


def clip01(x):               # chặn tỷ lệ về [0, 1]
    return x.clip(0.0, 1.0)


def div100(x):               # tỷ lệ thang 0-100 -> 0-1
    return x / 100.0


def zero_to(value):          # 0 -> value (vd web_traffic: 0 = không có trong bảng xếp hạng -> hạng rất xấu)
    return lambda x: x.where(x != 0, float(value))


def clip_upper(upper):       # chặn trên (cắt ngoại lai cực đoan)
    return lambda x: x.clip(upper=upper)


def apply_plan(X_df, plan, dataset):
    """Thực thi kế hoạch xử lý. Trả về (X_df đã biến đổi tĩnh, imputers, scalers).

    plan: list of (tên nhóm, [cột], [hàm biến đổi tĩnh theo thứ tự], imputer, scaler)
    """
    X_df = X_df.astype(float).copy()
    planned = [c for _, cols, _, _, _ in plan for c in cols]

    # Kiểm tra độ phủ: không trùng, không thiếu, không thừa
    dup = sorted({c for c in planned if planned.count(c) > 1})
    missing = [c for c in planned if c not in X_df.columns]
    extra = [c for c in X_df.columns if c not in set(planned)]
    if dup or missing or extra:
        raise KeyError(f"[{dataset}] kế hoạch xử lý không khớp dữ liệu: "
                       f"cột bị khai báo 2 lần={dup[:10]}; khai báo nhưng không có trong dữ liệu={missing[:10]}; "
                       f"có trong dữ liệu nhưng chưa khai báo={extra[:10]}")

    imputers, scalers = {}, {}
    for _, cols, ops, imp, sc in plan:
        block = X_df[cols]
        for op in ops:
            block = op(block)
        X_df[cols] = block
        imputers.update(uniform(cols, imp))
        scalers.update(uniform(cols, sc))
    return X_df, imputers, scalers


def drop_constant_columns(X_df):
    """Bỏ cột hằng số (chỉ 1 giá trị, không dùng nhãn). Hằng số trên toàn dữ liệu thì cũng hằng số trên mọi cách chia."""
    const = [c for c in X_df.columns if X_df[c].nunique(dropna=True) <= 1]
    return X_df.drop(columns=const), const


# ============================================================================
# 3. Hannousse & Yahiouche (2021): cột 'url' (chuỗi định danh), nhãn chữ 'phishing'/'legitimate'
#    EDA 01: 11.430 dòng x 87 đặc trưng -> 11.255 dòng x 81 đặc trưng
# ============================================================================
# ---- Danh sách cột theo nhóm xử lý (mục 4.2 của EDA 01) ----
H_BINARY = [  # 31 cột nhị phân {0, 1}: giữ nguyên, không impute, không scale (cả 13 cột gần hằng số: để FS quyết định)
    "ip", "https_token", "punycode", "port", "tld_in_path", "tld_in_subdomain", "abnormal_subdomain", "prefix_suffix",
    "random_domain", "shortening_service", "path_extension", "domain_in_brand", "brand_in_subdomain", "brand_in_path",
    "suspecious_tld", "nb_tilde", "nb_star", "nb_dslash", "nb_external_redirection", "external_favicon",
    "login_form", "iframe", "popup_window", "onmouseover", "right_clic", "empty_title", "domain_in_title",
    "domain_with_copyright", "whois_registered_domain", "dns_record", "google_index",
]
H_RATIO_CLIP = ["ratio_digits_url", "ratio_digits_host", "ratio_intHyperlinks", "ratio_extHyperlinks",
                "ratio_extErrors", "ratio_extRedirection"]                       # 6 cột tỷ lệ: clip(0, 1)
H_RATIO_PCT = ["links_in_tags", "ratio_intMedia", "ratio_extMedia", "safe_anchor"]  # 4 cột thang 0-100: /100 rồi clip
H_NEAR_NORMAL_LOG = [  # 14 cột gần chuẩn sau log1p -> standard
    "char_repeat", "avg_word_path", "longest_word_path", "length_url", "nb_hyperlinks", "length_words_raw",
    "length_hostname", "shortest_word_path", "shortest_words_raw", "nb_slash", "shortest_word_host", "avg_word_host",
    "longest_word_host", "nb_redirection",
]
H_NEAR_NORMAL_RAW = ["nb_www", "page_rank"]                                       # 2 cột miền nhỏ, không log1p -> standard
H_SKEW_LOG = ["nb_extCSS", "longest_words_raw", "avg_words_raw", "nb_hyphens", "nb_dots"]  # còn lệch phải sau log1p -> robust
H_SPARSE_LOG = [  # 14 cột thưa (IQR = 0 sau log1p) -> minmax
    "nb_percent", "nb_dollar", "nb_comma", "nb_space", "nb_semicolumn", "nb_colon", "http_in_path", "nb_at", "nb_and",
    "nb_underscore", "nb_eq", "nb_com", "phish_hints", "nb_qm",
]
H_SMALL_DISCRETE = ["nb_subdomains", "statistical_report"]                        # miền nhỏ {0..k}, không log1p -> minmax

HANNOUSSE_PLAN = [
    # (tên nhóm,                 cột,                          biến đổi tĩnh,                  imputer,  scaler)
    ("nhị phân",                 H_BINARY,                     [],                             None,     None),
    ("tỷ lệ [0,1]",              H_RATIO_CLIP,                 [clip01],                       None,     None),
    ("tỷ lệ thang 0-100",        H_RATIO_PCT,                  [div100, clip01],               None,     None),
    ("domain_age",               ["domain_age"],               [neg_to_nan],                   "median", "standard"),
    ("domain_registration_len",  ["domain_registration_length"], [nonpos_to_nan, log1p],       "median", "robust"),
    ("gần chuẩn sau log1p",      H_NEAR_NORMAL_LOG,            [log1p],                        None,     "standard"),
    ("gần chuẩn, không log1p",   H_NEAR_NORMAL_RAW,            [],                             None,     "standard"),
    ("web_traffic",              ["web_traffic"],              [zero_to(20_000_000), log1p],   None,     "robust"),
    ("lệch phải sau log1p",      H_SKEW_LOG,                   [log1p],                        None,     "robust"),
    ("thưa cực đoan",            H_SPARSE_LOG,                 [log1p],                        None,     "minmax"),
    ("rời rạc miền nhỏ",         H_SMALL_DISCRETE,             [],                             None,     "minmax"),
]


def prepare_hannousse(df, spec):
    # L1: bỏ dòng trùng url (giữ dòng cuối), rồi bỏ cột 'url' (chuỗi định danh, không phải feature)
    df = df.drop_duplicates(subset="url", keep="last").reset_index(drop=True)
    y, label_map = encode_label(df[spec["target_col"]], spec)
    X_df = df.drop(columns=[spec["target_col"], "url"])

    # L1: bỏ dòng trùng đặc trưng (giữ dòng đầu), mặt nạ áp đồng thời cho X_df và y để hai bên luôn thẳng hàng
    keep = ~X_df.duplicated(keep="first").to_numpy()
    X_df, y = X_df[keep].reset_index(drop=True), y[keep]

    # L3: bỏ 6 cột hằng số (nb_or, ratio_nullHyperlinks, ratio_intRedirection, ratio_intErrors, submit_email, sfh)
    X_df, _ = drop_constant_columns(X_df)

    # L5 - L21: biến đổi tĩnh + khai báo impute/scale từng cột theo HANNOUSSE_PLAN.
    # Giữ nguyên L13/L14/L15/L18 (cột ngữ nghĩa đảo): không đảo bit, không trích xuất lại, để công bằng với benchmark gốc.
    # Không loại cột dư thừa/tương quan (L16, L21): để các thuật toán Feature Selection tự sàng lọc.
    X_df, imputers, scalers = apply_plan(X_df, HANNOUSSE_PLAN, "hannousse")
    return {"X_df": X_df, "y": y, "label_map": label_map, "imputers": imputers, "scalers": scalers}


# ============================================================================
# 4. Vrbancic et al. (2020): toàn bộ cột là feature số, nhãn 0/1 ở cột 'phishing'
#    EDA 02: 88.647 dòng x 111 đặc trưng; -1 = "không có phần URL" (directory/file/params) hoặc "tra cứu thất bại"
# ============================================================================
# ---- Nhị phân ----
V_BINARY = ["qty_at_domain", "domain_in_ip", "server_client_domain", "url_shortened", "tls_ssl_certificate",
            "email_in_url"]                                                       # 6 cột {0, 1}: giữ nguyên
V_BINARY_NEG0 = ["qty_questionmark_directory", "qty_hashtag_directory", "qty_slash_file", "qty_questionmark_file",
                 "qty_hashtag_file", "qty_dollar_file", "qty_hashtag_params"]     # 7 cột {-1, 0}: ánh xạ {-1->0, 0->1}
# ---- Rời rạc (3-20 giá trị) ----
V_PARAMS_FLAG = ["tld_present_params", "qty_tilde_params"]                        # -1 -> 0 (không có params), giữ {0, 1}
V_LOOKUP_FLAG = ["domain_spf", "url_google_index", "domain_google_index"]         # -1 -> NaN, impute most_frequent
V_URL_DISC = ["qty_questionmark_url", "qty_equal_url", "qty_at_url", "qty_exclamation_url", "qty_space_url",
              "qty_tilde_url", "qty_comma_url", "qty_plus_url", "qty_asterisk_url", "qty_hashtag_url",
              "qty_dollar_url", "qty_tld_url"]                                    # 12 cột _url
V_DOMAIN_DISC = ["qty_hyphen_domain", "qty_underline_domain"]                     # 2 cột _domain
V_DIR_DISC = ["qty_underline_directory", "qty_equal_directory", "qty_at_directory", "qty_and_directory",
              "qty_exclamation_directory", "qty_space_directory", "qty_tilde_directory", "qty_comma_directory",
              "qty_plus_directory", "qty_asterisk_directory", "qty_dollar_directory"]   # 11 cột _directory
V_FILE_DISC = ["qty_dot_file", "qty_underline_file", "qty_equal_file", "qty_at_file", "qty_and_file",
               "qty_exclamation_file", "qty_space_file", "qty_tilde_file", "qty_comma_file", "qty_plus_file",
               "qty_asterisk_file"]                                               # 11 cột _file
V_PARAMS_DISC = ["qty_dot_params", "qty_underline_params", "qty_slash_params", "qty_questionmark_params",
                 "qty_at_params", "qty_and_params", "qty_exclamation_params", "qty_space_params", "qty_comma_params",
                 "qty_plus_params", "qty_asterisk_params", "qty_dollar_params", "qty_params"]   # 13 cột _params
# ---- Liên tục / đếm (> 20 giá trị) ----
V_URL_CONT_ROBUST = ["qty_dot_url", "qty_slash_url", "length_url", "qty_vowels_domain", "domain_length"]   # log1p -> robust
V_URL_CONT_STD = ["qty_hyphen_url", "qty_underline_url", "qty_and_url", "qty_percent_url"]                 # log1p -> standard
V_STRUCT_LEN = ["directory_length", "file_length"]                                # -1 -> 0, log1p -> robust
V_STRUCT_CONT = ["qty_hyphen_directory", "qty_percent_directory", "qty_hyphen_file", "qty_percent_file",
                 "qty_hyphen_params", "qty_equal_params", "qty_percent_params", "params_length"]  # -1 -> 0, log1p -> standard

VRBANCIC_PLAN = [
    # (tên nhóm,                 cột,                     biến đổi tĩnh,                imputer,        scaler)
    ("nhị phân",                 V_BINARY,                [],                           None,           None),
    ("nhị phân {-1,0}",          V_BINARY_NEG0,           [shift_up],                   None,           None),
    ("cờ params",                V_PARAMS_FLAG,           [neg1_to_zero],               None,           None),
    ("cờ tra cứu",               V_LOOKUP_FLAG,           [neg1_to_nan],                "most_frequent", None),
    ("qty_redirects",            ["qty_redirects"],       [neg1_to_nan, log1p],         "median",       "robust"),
    ("qty_ip_resolved",          ["qty_ip_resolved"],     [neg1_to_nan, log1p],         "median",       "standard"),
    ("qty_dot_domain",           ["qty_dot_domain"],      [log1p],                      None,           "robust"),
    ("dot/slash directory",      ["qty_dot_directory", "qty_slash_directory"], [neg1_to_zero, log1p], None, "robust"),
    ("nameservers, mx_servers",  ["qty_nameservers", "qty_mx_servers"], [log1p],        None,           "robust"),
    ("rời rạc _url",             V_URL_DISC,              [log1p],                      None,           "standard"),
    ("rời rạc _domain",          V_DOMAIN_DISC,           [log1p],                      None,           "standard"),
    ("rời rạc _directory",       V_DIR_DISC,              [neg1_to_zero, log1p],        None,           "standard"),
    ("rời rạc _file",            V_FILE_DISC,             [neg1_to_zero, log1p],        None,           "standard"),
    ("rời rạc _params",          V_PARAMS_DISC,           [neg1_to_zero, log1p],        None,           "standard"),
    ("time_domain_activation",   ["time_domain_activation"], [neg1_to_nan, clip_upper(13000)], "median", "standard"),   # không log1p
    ("time_domain_expiration",   ["time_domain_expiration"], [neg1_to_nan, clip_upper(3720), log1p], "median", "robust"),
    ("time_response, ttl",       ["time_response", "ttl_hostname"], [neg1_to_nan, log1p], "median",     "robust"),
    ("liên tục _url (robust)",   V_URL_CONT_ROBUST,       [log1p],                      None,           "robust"),
    ("liên tục _url (standard)", V_URL_CONT_STD,          [log1p],                      None,           "standard"),
    ("độ dài directory/file",    V_STRUCT_LEN,            [neg1_to_zero, log1p],        None,           "robust"),
    ("liên tục directory/file/params", V_STRUCT_CONT,     [neg1_to_zero, log1p],        None,           "standard"),
]


def prepare_vrbancic(df, spec):
    # L1: bỏ 1.240 dòng trùng toàn bộ (giữ lần xuất hiện đầu)
    df = df.drop_duplicates().reset_index(drop=True)
    y, label_map = encode_label(df[spec["target_col"]], spec)
    X_df = df.drop(columns=[spec["target_col"]])

    # L1: sau bước trên, mọi dòng còn trùng đặc trưng đều MÂU THUẪN NHÃN (13 dòng / 6 nhóm) -> bỏ cả nhóm (keep=False).
    # Lưu ý: bước này tra cứu quan hệ đặc trưng-nhãn để loại dòng nhập nhằng theo đúng EDA 02, không học tham số nào.
    keep = ~X_df.duplicated(keep=False).to_numpy()
    X_df, y = X_df[keep].reset_index(drop=True), y[keep]

    # L10: asn_ip là mã định danh hệ thống tự trị (ASN) lưu dạng số -> thứ tự/độ lớn vô nghĩa -> bỏ cột
    X_df = X_df.drop(columns=["asn_ip"])

    # L2: bỏ 13 cột hằng số (toàn bộ thuộc nhóm _domain)
    X_df, _ = drop_constant_columns(X_df)

    # L3, L5, L8, L9, L11: xử lý sentinel -1, log1p, clip + khai báo impute/scale từng cột theo VRBANCIC_PLAN.
    # Không loại cột dư thừa/tương quan (L12, L13, L18): để các thuật toán Feature Selection tự sàng lọc.
    X_df, imputers, scalers = apply_plan(X_df, VRBANCIC_PLAN, "vrbancic")
    return {"X_df": X_df, "y": y, "label_map": label_map, "imputers": imputers, "scalers": scalers}


# Đăng ký: tên dataset -> hàm tiền xử lý riêng
PREPROCESSORS = {
    "hannousse": prepare_hannousse,
    "vrbancic": prepare_vrbancic,
}
