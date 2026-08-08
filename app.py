# -*- coding: utf-8 -*-
"""
MOTORBIKE ML – Hệ thống Dự đoán giá xe máy & Phát hiện bất thường
Đồ án tốt nghiệp DL07-K314
Giao diện Streamlit nâng cấp: sidebar navigation + hero + residual anomaly + batch
"""

import io
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    import joblib
except ImportError:
    joblib = None

# ============================================================
# ĐƯỜNG DẪN – Tự động nhận diện (Local Windows / Streamlit Cloud)
# ============================================================
_here = Path(__file__).resolve().parent
_cwd = Path.cwd()
_win = Path(r"D:\HOC_CHUNG\DATA_SIENCE\DL07\motorbike_ml_v3_app")

# Ưu tiên thư mục chứa app.py (hoạt động tốt trên Cloud)
APP_DIR = _here

for candidate in [_here, _cwd, _win, _here.parent]:
    if (candidate / "best_price_model_bundle.joblib").exists() or \
       (candidate / "xgb_model.json").exists() or \
       (candidate / "best_price_model.joblib").exists() or \
       (candidate / "signal45_artifacts.joblib").exists():
        APP_DIR = candidate
        break

DATA_FILE = APP_DIR / "data_motobikes.xlsx"
CLEAN_CSV = APP_DIR / "df_model_clean.csv"
BUNDLE_FILE = APP_DIR / "best_price_model_bundle.joblib"
MODEL_FILE = APP_DIR / "best_price_model.joblib"
FEAT_JSON = APP_DIR / "feature_names.json"
XGB_JSON = APP_DIR / "xgb_model.json"
HERO_IMG = APP_DIR / "hero_banner.png"
BANNER_PRED = APP_DIR / "banner_prediction.png"
BANNER_EVAL = APP_DIR / "banner_evaluation.png"

CURRENT_YEAR = datetime.now().year
PLACEHOLDER = "-- Chọn --"
OTHER_OPTION = "Khác"
UNKNOWN_OPTION = "Không biết"

# ============================================================
# CẤU HÌNH TRANG
# ============================================================
st.set_page_config(
    page_title="MOTORBIKE ML | Dự đoán giá & Phát hiện bất thường",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS – Giao diện chuyên nghiệp (gần screenshot)
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

    :root {
        --primary: #1E40AF;
        --primary-light: #3B82F6;
        --teal: #0F766E;
        --teal-light: #14B8A6;
        --dark: #0F172A;
        --muted: #64748B;
        --border: #E2E8F0;
        --bg: #F8FAFC;
        --radius: 14px;
    }

    html, body, [class*="css"] {
        font-family: 'Be Vietnam Pro', 'Segoe UI', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #F1F5F9 0%, #F8FAFC 40%, #FFFFFF 100%);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        border-right: none;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        font-weight: 600 !important;
        font-size: 14px !important;
        padding: 6px 0;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #94A3B8 !important;
    }

    .sidebar-logo {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px 0 16px;
        border-bottom: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 16px;
    }
    .sidebar-logo span {
        font-size: 20px;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: white !important;
    }

    .sidebar-stat {
        background: rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 10px 12px;
        margin: 6px 0;
        font-size: 13px;
    }
    .sidebar-stat b {
        color: #38BDF8 !important;
        font-size: 15px;
    }

    /* Hero banner */
    .hero {
        position: relative;
        overflow: hidden;
        padding: 28px 32px;
        margin-bottom: 22px;
        border-radius: 20px;
        color: white;
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 50%, #0F766E 100%);
        box-shadow: 0 16px 40px rgba(15, 23, 42, 0.18);
    }
    .hero::before {
        content: "";
        position: absolute;
        right: -30px; top: -40px;
        width: 160px; height: 160px;
        border-radius: 50%;
        background: rgba(255,255,255,0.07);
    }
    .hero-badge {
        display: inline-block;
        padding: 3px 12px;
        margin-bottom: 8px;
        border-radius: 999px;
        background: rgba(255,255,255,0.15);
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.4px;
        text-transform: uppercase;
    }
    .hero-title {
        margin: 0;
        font-size: 26px;
        font-weight: 800;
        letter-spacing: -0.5px;
        line-height: 1.25;
    }
    .hero-sub {
        margin: 8px 0 0;
        max-width: 520px;
        color: rgba(255,255,255,0.85);
        font-size: 14px;
        line-height: 1.55;
    }

    /* Cards */
    .metric-card {
        background: white;
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 18px 16px;
        text-align: center;
        box-shadow: 0 4px 14px rgba(15,23,42,0.04);
    }
    .metric-card .label {
        font-size: 12px;
        color: var(--muted);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.3px;
    }
    .metric-card .value {
        font-size: 22px;
        font-weight: 800;
        color: var(--dark);
        margin-top: 4px;
    }

    .prediction-card {
        padding: 26px 22px;
        margin-top: 18px;
        border: 1px solid #BFDBFE;
        border-radius: 18px;
        background: linear-gradient(145deg, #FFFFFF 0%, #EFF6FF 55%, #ECFDF5 100%);
        box-shadow: 0 12px 32px rgba(37, 99, 235, 0.10);
        text-align: center;
    }
    .prediction-label {
        color: #64748B;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
    }
    .prediction-price {
        margin: 6px 0 2px;
        color: #1D4ED8;
        font-size: 36px;
        font-weight: 900;
        letter-spacing: -1px;
    }
    .prediction-note {
        color: #94A3B8;
        font-size: 12px;
    }
    .compare-row {
        display: flex;
        justify-content: center;
        gap: 18px;
        margin-top: 16px;
        flex-wrap: wrap;
    }
    .compare-item {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 18px;
        min-width: 120px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(15,23,42,0.04);
    }
    .compare-label {
        font-size: 11px;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.4px;
    }
    .compare-value {
        font-size: 16px;
        font-weight: 800;
        color: #0F172A;
        margin-top: 4px;
    }
    .compare-value.min { color: #059669; }
    .compare-value.max { color: #DC2626; }
    .compare-value.med { color: #2563EB; }


    .anomaly-ok {
        padding: 14px 16px;
        margin-top: 14px;
        border: 1px solid #A7F3D0;
        border-radius: 12px;
        background: #ECFDF5;
        color: #065F46;
        font-weight: 700;
        text-align: center;
        font-size: 14px;
    }
    .anomaly-warning {
        padding: 14px 16px;
        margin-top: 14px;
        border: 1px solid #FECDD3;
        border-radius: 12px;
        background: #FFF1F2;
        color: #9F1239;
        font-weight: 700;
        text-align: center;
        font-size: 14px;
    }
    .anomaly-info {
        padding: 14px 16px;
        margin-top: 14px;
        border: 1px solid #FDE68A;
        border-radius: 12px;
        background: #FFFBEB;
        color: #92400E;
        font-weight: 700;
        text-align: center;
        font-size: 14px;
    }

    .section-title {
        font-size: 18px;
        font-weight: 800;
        color: var(--dark);
        margin: 4px 0 2px;
    }
    .section-cap {
        color: var(--muted);
        font-size: 13.5px;
        margin-bottom: 14px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 4px 12px rgba(15,23,42,0.03);
    }

    div[data-testid="stFormSubmitButton"] button,
    .stButton > button {
        min-height: 46px;
        border: 0 !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 14.5px !important;
        transition: all 0.18s ease;
    }
    div[data-testid="stFormSubmitButton"] button {
        color: white !important;
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 60%, #0F766E 100%) !important;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.22) !important;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 24px rgba(37, 99, 235, 0.30) !important;
    }

    label, .stSelectbox label, .stNumberInput label {
        color: #334155 !important;
        font-weight: 650 !important;
        font-size: 13px !important;
    }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# TIỆN ÍCH LÀM SẠCH
# ============================================================
def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    value = re.sub(r"\s+", " ", str(value).strip())
    if value.lower() in {"", "nan", "none", "null"}:
        return ""
    return value


def extract_district(address) -> str:
    address = clean_text(address)
    if not address:
        return UNKNOWN_OPTION
    patterns = [
        r"(Thành phố\s+Thủ Đức)",
        r"(TP\.?\s*Thủ Đức)",
        r"(Quận\s+[0-9]+)",
        r"(Quận\s+[^,()]+)",
        r"(Huyện\s+[^,()]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, address, flags=re.IGNORECASE)
        if match:
            district = re.sub(r"\s+", " ", match.group(1).strip())
            district = re.sub(r"^TP\.?\s*Thủ Đức$", "Thành phố Thủ Đức", district, flags=re.IGNORECASE)
            district = re.sub(r"^quận", "Quận", district, flags=re.IGNORECASE)
            district = re.sub(r"^huyện", "Huyện", district, flags=re.IGNORECASE)
            return district
    return UNKNOWN_OPTION


def clean_engine_capacity(value) -> str:
    value = clean_text(value)
    if not value:
        return UNKNOWN_OPTION
    if re.search(r"\bcc\b", value, flags=re.IGNORECASE):
        return value
    return UNKNOWN_OPTION


def clean_origin(value) -> str:
    value = clean_text(value)
    valid = {
        "Việt Nam", "Nhật Bản", "Thái Lan", "Trung Quốc", "Đài Loan",
        "Hàn Quốc", "Mỹ", "Đức", "Ý", "Ấn Độ", "Indonesia", "Nước khác",
    }
    return value if value in valid else UNKNOWN_OPTION


def clean_category(value) -> str:
    value = clean_text(value)
    return value if value else UNKNOWN_OPTION


def sorted_options(series: pd.Series) -> list:
    values = {clean_text(v) for v in series.dropna().tolist() if clean_text(v)}
    values.discard(PLACEHOLDER)
    known = sorted((v for v in values if v != UNKNOWN_OPTION), key=str.casefold)
    if UNKNOWN_OPTION in values:
        known.append(UNKNOWN_OPTION)
    return [PLACEHOLDER] + known


def top_frequency_options(series: pd.Series, top_n: int = 12, include_other: bool = True) -> list:
    cleaned = series.apply(clean_category)
    counts = cleaned[~cleaned.isin([UNKNOWN_OPTION, PLACEHOLDER, ""])].value_counts()
    options = counts.head(top_n).index.tolist()
    if include_other:
        options.append(OTHER_OPTION)
    return [PLACEHOLDER] + options


# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data(show_spinner="Đang tải dữ liệu...")
def load_raw_data(file_path: str) -> pd.DataFrame:
    df = pd.read_excel(file_path)
    prepared = df.copy()
    prepared["district_clean"] = prepared["Địa chỉ"].apply(extract_district)
    prepared["brand_clean"] = prepared["Thương hiệu"].apply(clean_category)
    prepared["model_clean"] = prepared["Dòng xe"].apply(clean_category)
    prepared["engine_clean"] = prepared["Dung tích xe"].apply(clean_engine_capacity)
    prepared["origin_clean"] = prepared["Xuất xứ"].apply(clean_origin)
    return prepared


@st.cache_data(show_spinner=False)
def load_clean_stats(csv_path: str):
    if not Path(csv_path).exists():
        return None
    df = pd.read_csv(csv_path)
    return df


# ============================================================
# MODEL
# ============================================================
def format_vnd(value: float) -> str:
    return f"{float(value):,.0f}".replace(",", ".") + " ₫"


def map_engine_group(engine_group: str) -> str:
    eg = clean_text(engine_group).lower()
    if not eg or eg in {"không biết", "unknown", ""}:
        return "Unknown"
    if "dưới 50" in eg or re.search(r"\b0\s*-\s*50\b|\b<\s*50\b", eg):
        return "Dưới 50 cc"
    if "50" in eg and "100" in eg:
        return "50 - 100 cc"
    if "100" in eg and "175" in eg:
        return "100 - 175 cc"
    if "trên 175" in eg or re.search(r">\s*175|175\+", eg):
        return "Trên 175 cc"
    nums = re.findall(r"\d+", eg)
    if nums:
        cc = int(nums[-1])
        if cc < 50:
            return "Dưới 50 cc"
        if cc <= 100:
            return "50 - 100 cc"
        if cc <= 175:
            return "100 - 175 cc"
        return "Trên 175 cc"
    return "Unknown"


def extract_text_flags(title: str, description: str) -> dict:
    text = f"{title} {description}".lower()
    return {
        "is_chinh_chu": int(bool(re.search(r"chính chủ|chinh chu|chủ đứng tên", text))),
        "is_zin": int(bool(re.search(r"\bzin\b|nguyên zin|máy zin", text))),
        "is_luot": int(bool(re.search(r"siêu lướt|lướt|ít đi|mới keng|như mới", text))),
        "is_abs": int(bool(re.search(r"\babs\b", text))),
        "is_smartkey": int(bool(re.search(r"smartkey|smart key|chìa khóa thông minh", text))),
        "is_can_ban_gap": int(bool(re.search(r"cần bán gấp|bán gấp|gấp", text))),
    }


@st.cache_resource
def load_model_and_features():
    """Ưu tiên best_price_model.joblib, sau đó JSON / bundle."""
    # 1. best_price_model.joblib (ưu tiên)
    if joblib and MODEL_FILE.exists():
        try:
            model = joblib.load(MODEL_FILE)
            feats = None
            if FEAT_JSON.exists():
                with open(FEAT_JSON, "r", encoding="utf-8") as f:
                    feats = json.load(f)
            return model, feats, "XGBoost (best_price_model.joblib)"
        except Exception:
            pass

    # 2. Native XGBoost JSON
    if XGB_JSON.exists() and FEAT_JSON.exists():
        try:
            from xgboost import XGBRegressor
            m = XGBRegressor()
            m.load_model(str(XGB_JSON))
            with open(FEAT_JSON, "r", encoding="utf-8") as f:
                feats = json.load(f)
            return m, feats, "XGBoost (native)"
        except Exception:
            pass

    # 3. Bundle joblib (fallback)
    if joblib and BUNDLE_FILE.exists():
        try:
            bundle = joblib.load(BUNDLE_FILE)
            if isinstance(bundle, dict) and "model" in bundle:
                return bundle["model"], bundle.get("feature_names"), "XGBoost (bundle)"
            return bundle, None, "XGBoost (joblib)"
        except Exception:
            pass

    return None, None, "Demo"


def build_feature_row(row: dict, feature_names: list) -> pd.DataFrame:
    data = {f: 0.0 for f in feature_names}
    for k in ["age", "km", "desc_len",
              "is_chinh_chu", "is_zin", "is_luot", "is_abs", "is_smartkey", "is_can_ban_gap"]:
        if k in data:
            data[k] = float(row.get(k, 0) or 0)

    for col in ["brand", "model", "loai_xe", "dung_tich", "xuat_xu", "district"]:
        val = str(row.get(col, "Khác")).strip()
        key = f"{col}_{val}"
        if key in data:
            data[key] = 1.0
        else:
            for fb in [f"{col}_Khác", f"{col}_Other", f"{col}_Dòng khác",
                       f"{col}_Hãng khác", f"{col}_Unknown"]:
                if fb in data:
                    data[fb] = 1.0
                    break
    return pd.DataFrame([data])[feature_names]


def demo_predict_price(data: pd.DataFrame) -> float:
    row = data.iloc[0]
    base = {
        "Honda": 28_000_000, "Yamaha": 26_000_000, "Suzuki": 23_000_000,
        "SYM": 18_000_000, "Piaggio": 42_000_000, "Vespa": 55_000_000,
        "Kymco": 21_000_000, "Kawasaki": 95_000_000, "Ducati": 220_000_000,
    }
    price = base.get(row.get("brand", ""), 20_000_000)
    age = max(CURRENT_YEAR - int(row.get("registration_year", CURRENT_YEAR)), 0)
    price *= max(0.28, 1 - age * 0.075)
    mileage = float(row.get("mileage", 0))
    price *= max(0.50, 1 - mileage / 300_000)
    vt = {"Tay ga": 1.10, "Tay côn/Moto": 1.35, "Xe số": 0.85}
    price *= vt.get(row.get("vehicle_type", ""), 1.0)
    return max(price, 3_000_000)


def predict_single(data: pd.DataFrame) -> tuple[float, str]:
    model, feature_names, source = load_model_and_features()
    if model is None:
        return demo_predict_price(data), "Chế độ minh họa"

    row = data.iloc[0].to_dict()
    reg_year = int(row.get("registration_year", CURRENT_YEAR))
    age = max(CURRENT_YEAR - reg_year, 0)
    engine_mapped = map_engine_group(str(row.get("engine_group", "")))
    flags = extract_text_flags(str(row.get("title", "")), str(row.get("description", "")))

    feature_dict = {
        "age": age,
        "km": float(row.get("mileage", 0) or 0),
        "desc_len": len(str(row.get("description", ""))),
        "brand": str(row.get("brand", "Khác")),
        "model": str(row.get("model", "Khác")),
        "loai_xe": str(row.get("vehicle_type", "Tay ga")),
        "dung_tich": engine_mapped,
        "xuat_xu": str(row.get("origin", "Việt Nam")),
        "district": str(row.get("district", "Khác")),
        **flags,
    }

    try:
        if feature_names is not None:
            X = build_feature_row(feature_dict, feature_names)
        else:
            X = pd.DataFrame([feature_dict])
        log_pred = model.predict(X)[0]
        price = float(np.clip(np.expm1(log_pred), 500_000, 500_000_000))
        return price, source
    except Exception as exc:
        st.warning(f"Model lỗi → minh họa. Chi tiết: {exc}")
        return demo_predict_price(data), "Chế độ minh họa"


def detect_anomaly(asking_price: float, predicted_price: float):
    """Residual-based anomaly với ngưỡng thực tế từ pipeline."""
    if predicted_price <= 0:
        return False, "Không xác định", 0.0, predicted_price * 0.7, predicted_price * 1.3

    resid_pct = (asking_price - predicted_price) / predicted_price * 100
    lower = predicted_price * 0.70
    upper = predicted_price * 1.30

    if resid_pct <= -35:
        label = "QUÁ RẺ ⚠️"
        is_anom = True
    elif resid_pct <= -20:
        label = "Hơi rẻ"
        is_anom = True
    elif resid_pct >= 50:
        label = "QUÁ ĐẮT ⚠️"
        is_anom = True
    elif resid_pct >= 25:
        label = "Hơi đắt"
        is_anom = True
    else:
        label = "Bình thường ✅"
        is_anom = False

    return is_anom, label, resid_pct, lower, upper


# ============================================================
# TÍN HIỆU 1–5 + COMPOSITE SCORE (thuật toán thật)
# Isolation Forest + LOF + One-Class SVM + segment stats
# ============================================================
SIGNAL45_FILE = APP_DIR / "signal45_artifacts.joblib"
if not SIGNAL45_FILE.exists():
    SIGNAL45_FILE = Path(__file__).resolve().parent / "signal45_artifacts.joblib"


@st.cache_resource
def load_signal45_artifacts():
    """Load IF/LOF/OCSVM + segment stats (đã fit sẵn)."""
    if joblib is None:
        return None
    for path in [SIGNAL45_FILE, APP_DIR / "signal45_artifacts.joblib",
                 Path("/home/workdir/artifacts/price_prediction/signal45_artifacts.joblib"),
                 Path("/home/workdir/artifacts/motorbike_ml_app/signal45_artifacts.joblib")]:
        if path.exists():
            try:
                return joblib.load(path)
            except Exception:
                continue
    return None


def _year_bin(year: int) -> str:
    try:
        y = int(year)
    except Exception:
        return "unknown"
    if y >= 2022:
        return "2022+"
    if y >= 2018:
        return "2018-2021"
    if y >= 2014:
        return "2014-2017"
    if y >= 2010:
        return "2010-2013"
    return "truoc_2010"


def compute_advanced_signals(
    asking_price: float,
    predicted_price: float,
    resid_pct: float,
    *,
    brand: str = "Khác",
    model: str = "Khác",
    vehicle_type: str = "Tay ga",
    engine_group: str = "100 - 175 cc",
    registration_year: int = 2020,
    mileage: float = 15000,
    title: str = "",
    description: str = "",
):
    """
    Tính 4 tín hiệu + Composite Score bằng thuật toán thật
    (Residual-z segment, P1/P99, P10/P90, IF+LOF+OCSVM).
    Fallback mô phỏng nếu chưa có artifacts.
    """
    art = load_signal45_artifacts()
    resid = float(asking_price) - float(predicted_price)
    abs_resid = abs(resid_pct)
    age = max(CURRENT_YEAR - int(registration_year), 0)
    yb = _year_bin(registration_year)
    flags = extract_text_flags(title, description)
    engine_mapped = map_engine_group(str(engine_group))

    # ---------- Fallback (mô phỏng) nếu chưa có artifacts ----------
    if art is None:
        z_approx = resid_pct / 12.0
        s1 = min(abs(z_approx) / 6.0, 1.0)
        s1_flag = abs(z_approx) >= 3.0
        s1_value = round(z_approx, 2)
        s2 = min(abs_resid / 50.0, 1.0)
        s2_flag = abs_resid >= 35
        s2_value = round(s2, 2)
        s3 = min(abs_resid / 40.0, 1.0)
        s3_flag = abs_resid >= 25
        s3_value = round(s3, 2)
        if abs_resid >= 50:
            vote, unsup_score = 3, 85 + min((abs_resid - 50) / 2, 15)
        elif abs_resid >= 35:
            vote, unsup_score = 2, 65 + (abs_resid - 35)
        elif abs_resid >= 20:
            vote, unsup_score = 1, 40 + (abs_resid - 20)
        else:
            vote, unsup_score = 0, max(10.0, abs_resid)
        s4 = min(unsup_score / 100.0, 1.0)
        s4_flag = vote >= 2
        s4_value = round(unsup_score, 1)
        w = (0.35, 0.20, 0.20, 0.25)
        composite = round(100.0 * (w[0] * s1 + w[1] * s2 + w[2] * s3 + w[3] * s4), 1)
        thr = 54.4
        is_top5 = composite >= thr
        if resid_pct < -20 and is_top5:
            final_label = "QUÁ RẺ"
        elif resid_pct > 20 and is_top5:
            final_label = "QUÁ ĐẮT"
        elif is_top5:
            final_label = "BẤT THƯỜNG"
        else:
            final_label = "Bình thường"
        return {
            "s1": s1, "s1_value": s1_value, "s1_flag": s1_flag,
            "s2": s2, "s2_value": s2_value, "s2_flag": s2_flag,
            "s3": s3, "s3_value": s3_value, "s3_flag": s3_flag,
            "s4": s4, "s4_value": s4_value, "s4_flag": s4_flag, "s4_vote": vote,
            "composite": composite, "threshold": thr,
            "is_top5": is_top5, "final_label": final_label, "weights": w,
            "mode": "demo",
        }

    # ---------- Thuật toán thật ----------
    top_brands = set(art.get("top_brands", []))
    top_models = set(art.get("top_models", []))
    brand_c = brand if brand in top_brands else "Other"
    model_c = model if model in top_models else "Other"
    segment = f"{brand_c}|{model_c}|{yb}"
    segment_coarse = f"{brand_c}|{yb}"

    st_seg = (
        art["segment_stats"].get(segment)
        or art["coarse_stats"].get(segment_coarse)
        or art["global_stats"]
    )

    # s1: Residual-z
    z = (resid - st_seg["med"]) / (st_seg["scale"] + 1e-9)
    s1 = min(abs(z) / 6.0, 1.0)
    s1_flag = abs(z) >= 3.0
    s1_value = round(float(z), 2)

    # s2: P1/P99
    p1 = st_seg.get("p1", art["global_stats"]["p1"])
    p99 = st_seg.get("p99", art["global_stats"]["p99"])
    if asking_price < p1:
        mkt = (p1 - asking_price) / max(p1, 1)
        s2_flag = True
    elif asking_price > p99:
        mkt = (asking_price - p99) / max(p99, 1)
        s2_flag = True
    else:
        mkt = 0.0
        s2_flag = False
    s2 = min(mkt / 0.5, 1.0)
    s2_value = round(s2, 2)

    # s3: P10/P90
    p10 = st_seg.get("p10", art["global_stats"]["p10"])
    p90 = st_seg.get("p90", art["global_stats"]["p90"])
    if asking_price < p10:
        dist = (p10 - asking_price) / max(p10, 1)
        s3_flag = True
    elif asking_price > p90:
        dist = (asking_price - p90) / max(p90, 1)
        s3_flag = True
    else:
        dist = 0.0
        s3_flag = False
    s3 = min(dist / 0.4, 1.0)
    s3_value = round(s3, 2)

    # s4: Unsupervised (IF + LOF + OCSVM)
    row = {
        "age": age,
        "km": float(mileage),
        "desc_len": float(len(description or "")),
        "pred_price": float(predicted_price),
        "resid": float(resid),
        "resid_z": float(z),
        "resid_pct": float(resid_pct),
        "is_chinh_chu": flags["is_chinh_chu"],
        "is_zin": flags["is_zin"],
        "is_luot": flags["is_luot"],
        "is_abs": flags["is_abs"],
        "is_smartkey": flags["is_smartkey"],
        "is_can_ban_gap": flags["is_can_ban_gap"],
        "brand": brand_c,
        "loai_xe": vehicle_type if vehicle_type else "Tay ga",
        "dung_tich": engine_mapped,
        "year_bin": yb,
    }
    X_raw = pd.DataFrame([row])
    try:
        X = art["preprocessor"].transform(X_raw)
        iso_raw = float(-art["iso_model"].score_samples(X)[0])
        lof_raw = float(-art["lof_model"].decision_function(X)[0])
        ocsvm_raw = float(-art["ocsvm_model"].decision_function(X)[0])

        def _to100(val, key):
            r = art["score_ranges"][key]
            return 100.0 * (val - r["min"]) / (r["max"] - r["min"] + 1e-12)

        iso_100 = _to100(iso_raw, "iso")
        lof_100 = _to100(lof_raw, "lof")
        ocsvm_100 = _to100(ocsvm_raw, "ocsvm")

        iso_flag = int(art["iso_model"].predict(X)[0] == -1)
        lof_flag = int(art["lof_model"].predict(X)[0] == -1)
        ocsvm_flag = int(art["ocsvm_model"].predict(X)[0] == -1)
        vote = iso_flag + lof_flag + ocsvm_flag
        unsup_score = (iso_100 + lof_100 + ocsvm_100) / 3.0
    except Exception:
        # fallback nhẹ nếu transform lỗi
        vote = 2 if abs_resid >= 35 else (1 if abs_resid >= 20 else 0)
        unsup_score = min(max(abs_resid, 10), 95)

    s4 = min(unsup_score / 100.0, 1.0)
    s4_flag = vote >= 2
    s4_value = round(float(unsup_score), 1)

    # Composite
    w = tuple(art.get("weights", (0.35, 0.20, 0.20, 0.25)))
    thr = float(art.get("threshold", 54.4))
    composite = round(100.0 * (w[0] * s1 + w[1] * s2 + w[2] * s3 + w[3] * s4), 1)
    is_top5 = composite >= thr

    if resid_pct < -20 and is_top5:
        final_label = "QUÁ RẺ"
    elif resid_pct > 20 and is_top5:
        final_label = "QUÁ ĐẮT"
    elif is_top5:
        final_label = "BẤT THƯỜNG"
    else:
        final_label = "Bình thường"

    return {
        "s1": s1, "s1_value": s1_value, "s1_flag": s1_flag,
        "s2": s2, "s2_value": s2_value, "s2_flag": s2_flag,
        "s3": s3, "s3_value": s3_value, "s3_flag": s3_flag,
        "s4": s4, "s4_value": s4_value, "s4_flag": s4_flag, "s4_vote": vote,
        "composite": composite, "threshold": thr,
        "is_top5": is_top5, "final_label": final_label, "weights": w,
        "mode": "real",
    }


def render_signal_card(title: str, value_text: str, flag: bool, sub: str = ""):
    """Card nhỏ cho 1 tín hiệu."""
    if flag:
        bg, border, color = "#FFF1F2", "#FECDD3", "#9F1239"
        badge = "⚠️ Flag"
    else:
        bg, border, color = "#ECFDF5", "#A7F3D0", "#065F46"
        badge = "✅ OK"
    st.markdown(
        f"""
        <div style="background:{bg}; border:1px solid {border}; border-radius:12px;
                    padding:14px 12px; text-align:center; min-height:120px;">
            <div style="font-size:12px; font-weight:700; color:#64748B; text-transform:uppercase;">{title}</div>
            <div style="font-size:22px; font-weight:800; color:{color}; margin:6px 0;">{value_text}</div>
            <div style="font-size:13px; font-weight:700; color:{color};">{badge}</div>
            <div style="font-size:11px; color:#94A3B8; margin-top:4px;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_radar_chart(signals: dict):
    """Radar chart 4 tín hiệu bằng matplotlib."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        labels = ["Residual-z", "P1/P99", "P10/P90", "Unsupervised"]
        values = [signals["s1"], signals["s2"], signals["s3"], signals["s4"]]
        values += values[:1]  # đóng vòng

        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(4.2, 4.2), subplot_kw=dict(polar=True))
        ax.plot(angles, values, color="#0E7C86", linewidth=2)
        ax.fill(angles, values, color="#0E7C86", alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=9, color="#334155")
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7, color="#94A3B8")
        ax.spines["polar"].set_color("#E2E8F0")
        ax.grid(color="#E2E8F0", linewidth=0.8)
        ax.set_facecolor("#FAFAF7")
        fig.patch.set_facecolor("#FAFAF7")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as e:
        st.caption(f"Không vẽ được radar: {e}")


def render_multi_signal_section(asking: float, expected: float, resid_pct: float, **ctx):
    """Hiển thị block Phân tích 5 tín hiệu + Composite + Radar."""
    sig = compute_advanced_signals(asking, expected, resid_pct, **ctx)

    mode_note = "thuật toán thật (IF+LOF+OCSVM + segment)" if sig.get("mode") == "real" else "chế độ demo (mô phỏng residual)"
    st.markdown("---")
    st.markdown('<div class="section-title">Phân tích 5 tín hiệu (Bài toán 2)</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-cap">Tín hiệu 1–4 → Composite Score · {mode_note}. Radar: mức độ bất thường 0–1.</div>',
        unsafe_allow_html=True,
    )

    # 4 cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_signal_card("Tín hiệu 1 · Residual-z", f"z = {sig['s1_value']}", sig["s1_flag"], "segment brand|model|year")
    with c2:
        render_signal_card("Tín hiệu 2 · P1/P99", f"mkt = {sig['s2_value']}", sig["s2_flag"], "ngoài biên P1–P99")
    with c3:
        render_signal_card("Tín hiệu 3 · P10/P90", f"dist = {sig['s3_value']}", sig["s3_flag"], "ngoài biên P10–P90")
    with c4:
        render_signal_card(
            "Tín hiệu 4 · Unsupervised",
            f"{sig['s4_value']} · vote {sig['s4_vote']}/3",
            sig["s4_flag"],
            "IF + LOF + OCSVM",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Composite + Radar
    left, right = st.columns([1.1, 1])
    with left:
        comp = sig["composite"]
        thr = sig["threshold"]
        pct_bar = min(comp / 100.0, 1.0)
        if comp >= thr:
            bar_color = "#DC2626"
            box_bg = "#FFF1F2"
            box_border = "#FECDD3"
            title_color = "#9F1239"
        else:
            bar_color = "#0E7C86"
            box_bg = "#ECFDF5"
            box_border = "#A7F3D0"
            title_color = "#065F46"

        st.markdown(
            f"""
            <div style="background:{box_bg}; border:1px solid {box_border}; border-radius:16px;
                        padding:22px 20px; text-align:center;">
                <div style="font-size:12px; font-weight:700; color:#64748B; text-transform:uppercase;
                            letter-spacing:0.5px;">Composite Score (Tín hiệu 5)</div>
                <div style="font-size:42px; font-weight:900; color:{title_color}; margin:8px 0 4px;">
                    {comp}
                </div>
                <div style="font-size:13px; color:#64748B; margin-bottom:12px;">/ 100 &nbsp;·&nbsp; ngưỡng {thr}</div>
                <div style="background:#E2E8F0; border-radius:999px; height:12px; overflow:hidden; margin:0 10px 14px;">
                    <div style="background:{bar_color}; width:{pct_bar*100:.1f}%; height:12px; border-radius:999px;"></div>
                </div>
                <div style="font-size:16px; font-weight:800; color:{title_color};">
                    Kết luận: {sig['final_label']}
                    {" (top 5%)" if sig["is_top5"] else ""}
                </div>
                <div style="font-size:11px; color:#94A3B8; margin-top:8px;">
                    w = (0.35 · 0.20 · 0.20 · 0.25)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div style="font-size:12px; font-weight:700; color:#64748B; text-transform:uppercase;
                        letter-spacing:0.5px; text-align:center; margin-bottom:6px;">
                Radar 4 tín hiệu
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_radar_chart(sig)

    with st.expander("Chi tiết cách tính Composite Score"):
        st.markdown(
            f"""
**Công thức (Project 2):**

`score = 100 × (0.35·s₁ + 0.20·s₂ + 0.20·s₃ + 0.25·s₄)`

| Tín hiệu | Giá trị s | Flag |
|----------|-----------|------|
| s₁ Residual-z | {sig['s1']:.3f} | {"Có" if sig['s1_flag'] else "Không"} |
| s₂ P1/P99 | {sig['s2']:.3f} | {"Có" if sig['s2_flag'] else "Không"} |
| s₃ P10/P90 | {sig['s3']:.3f} | {"Có" if sig['s3_flag'] else "Không"} |
| s₄ Unsupervised | {sig['s4']:.3f} (vote {sig['s4_vote']}/3) | {"Có" if sig['s4_flag'] else "Không"} |

> **Chế độ:** {"Thuật toán thật (IF + LOF + OCSVM + segment stats)" if sig.get("mode") == "real" else "Demo – mô phỏng từ residual % (chưa load được signal45_artifacts.joblib)"}
            """
        )

    return sig


def validate_required(values: dict) -> list:
    return [
        f"Vui lòng chọn **{label}**."
        for label, value in values.items()
        if value == PLACEHOLDER or value is None or str(value).strip() == ""
    ]


def resolve_other_value(selected: str, custom: str) -> str:
    if selected == OTHER_OPTION:
        return clean_text(custom) or "Khác"
    return selected


def build_vehicle_input(
    *, district, brand, model, vehicle_type, engine_group, origin,
    registration_year, before_1980, mileage, title="", description="",
) -> pd.DataFrame:
    return pd.DataFrame([{
        "district": district,
        "brand": brand,
        "model": model,
        "vehicle_type": vehicle_type,
        "engine_group": engine_group,
        "registration_year": 1979 if before_1980 else int(registration_year),
        "before_1980": int(before_1980),
        "mileage": int(mileage),
        "title": title.strip() if title else "",
        "description": description.strip() if description else "",
    }])


# ============================================================
# LOAD DATA (safe)
# ============================================================
data = None
clean_df = None
data_error = None

if DATA_FILE.exists():
    try:
        data = load_raw_data(str(DATA_FILE))
    except Exception as e:
        data_error = str(e)
else:
    data_error = f"Không tìm thấy data_motobikes.xlsx tại {APP_DIR}"

if CLEAN_CSV.exists():
    try:
        clean_df = load_clean_stats(str(CLEAN_CSV))
    except Exception:
        clean_df = None

# Options từ data
if data is not None:
    district_options = sorted_options(data["district_clean"])
    brand_options = top_frequency_options(data["brand_clean"], top_n=12)
    engine_options = sorted_options(data["engine_clean"])
    origin_options = sorted_options(data["origin_clean"])
else:
    district_options = [PLACEHOLDER, "Quận 1", "Quận 12", "Thành phố Thủ Đức", "Khác"]
    brand_options = [PLACEHOLDER, "Honda", "Yamaha", "Piaggio", "Suzuki", "SYM", OTHER_OPTION]
    engine_options = [PLACEHOLDER, "100 - 175 cc", "50 - 100 cc", "Dưới 50 cc", "Trên 175 cc"]
    origin_options = [PLACEHOLDER, "Việt Nam", "Nhật Bản", "Thái Lan", "Khác"]

VEHICLE_TYPE_OPTIONS = [PLACEHOLDER, "Tay ga", "Tay côn/Moto", "Xe số"]


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-logo">
            <span>🏍️ MOTORBIKE ML</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Dự đoán giá & Phát hiện bất thường")

    page = st.radio(
        "Điều hướng",
        options=[
            "🏠 Thách thức doanh nghiệp",
            "📊 Đánh giá & Báo cáo",
            "🔮 Dự báo / Phân tích / Khuyến nghị",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**Tài nguyên**")
    n_raw = len(data) if data is not None else 7208
    n_clean = len(clean_df) if clean_df is not None else 7143
    st.markdown(
        f"""
        <div class="sidebar-stat">Dữ liệu: <b>data_motobikes.xlsx</b></div>
        <div class="sidebar-stat">Số tin đăng: <b>{n_raw:,}</b></div>
        <div class="sidebar-stat">Sau làm sạch: <b>{n_clean:,}</b></div>
        <div class="sidebar-stat">Số thuộc tính: <b>18</b></div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**Nhóm thực hiện**")
    st.markdown(
        """
        <div style="font-size:13px; line-height:1.6; color:#94A3B8;">
        <b style="color:#E2E8F0;">Hữu Lành</b><br>
        <a href="mailto:drlanhnguyenhuu@gmail.com" style="color:#38BDF8; text-decoration:none;">drlanhnguyenhuu@gmail.com</a><br><br>
        <b style="color:#E2E8F0;">Hoàng Anh</b><br>
        <a href="mailto:hoanganh100996@gmail.com" style="color:#38BDF8; text-decoration:none;">hoanganh100996@gmail.com</a><br><br>
        <b style="color:#E2E8F0;">Tấn Đạt</b><br>
        <a href="mailto:tandat180807@gmail.com" style="color:#38BDF8; text-decoration:none;">tandat180807@gmail.com</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("Đồ án tốt nghiệp Data Science")
    st.caption("Trung tâm CNTT · Trường Đại học Khoa học")


# ============================================================
# PAGE 1 – THÁCH THỨC DOANH NGHIỆP
# ============================================================
if page.startswith("🏠"):
    # Banner ảnh hero
    if HERO_IMG.exists():
        st.image(str(HERO_IMG), use_container_width=True)
    else:
        st.markdown(
            """
            <div class="hero">
                <div class="hero-badge">AI · XGBoost · DL07</div>
                <h1 class="hero-title">HỆ THỐNG DỰ ĐOÁN GIÁ XE MÁY<br>& PHÁT HIỆN BẤT THƯỜNG</h1>
                <p class="hero-sub">
                    Dự đoán chính xác – Phát hiện kịp thời – Quyết định thông minh.
                    Ứng dụng Machine Learning trên dữ liệu tin đăng Chợ Tốt TP.HCM.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">Tin đăng</div>
                <div class="value">{n_raw:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        med = clean_df["price"].median() if clean_df is not None else 16_500_000
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">Giá trung vị</div>
                <div class="value">{format_vnd(med).replace(' ₫','')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="label">Model tốt nhất</div>
                <div class="value">XGBoost</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="metric-card">
                <div class="label">MAE</div>
                <div class="value">~9.2 triệu</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Bối cảnh & Thách thức</div>', unsafe_allow_html=True)
    st.markdown(
        """
        Thị trường xe máy cũ tại TP.HCM trên Chợ Tốt có **hàng nghìn tin đăng mỗi ngày**.  
        Người mua/bán và doanh nghiệp môi giới gặp khó khăn vì:

        - Giá đăng **dao động lớn** theo đời xe, km, tình trạng, khu vực.
        - Nhiều tin **giá ảo / bất thường** (quá rẻ = rủi ro, quá đắt = khó bán).
        - Khó **định giá nhanh** khi không có kinh nghiệm sâu về từng dòng xe.

        **Giải pháp**: Hệ thống ML dự đoán giá thị trường + phát hiện tin bất thường theo residual,
        giúp ra quyết định mua bán nhanh và giảm rủi ro.
        """
    )

    st.markdown('<div class="section-title">4 chức năng chính</div>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    f1.info("📈 **Dự đoán giá**\n\nMô hình XGBoost ước lượng giá hợp lý dựa trên 105 đặc trưng.")
    f2.info("🚨 **Phát hiện bất thường**\n\nResidual % so với giá dự đoán → gắn nhãn quá rẻ / quá đắt.")
    f3.info("📁 **Kiểm tra hàng loạt**\n\nUpload CSV → validate + dự đoán + flag anomaly.")
    f4.info("💡 **Khuyến nghị**\n\nGợi ý khoảng giá hợp lý & so sánh thị trường.")

    if clean_df is not None:
        st.markdown('<div class="section-title">Phân bố dữ liệu (mẫu sạch)</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Top thương hiệu**")
            st.bar_chart(clean_df["brand"].value_counts().head(8))
        with col_b:
            st.write("**Loại xe**")
            st.bar_chart(clean_df["loai_xe"].value_counts())


# ============================================================
# PAGE 2 – ĐÁNH GIÁ & BÁO CÁO
# ============================================================
elif page.startswith("📊"):
    if BANNER_EVAL.exists():
        st.image(str(BANNER_EVAL), use_container_width=True)
    else:
        st.markdown(
            """
            <div class="hero">
                <div class="hero-badge">Model Evaluation</div>
                <h1 class="hero-title">Đánh giá mô hình & Báo cáo</h1>
                <p class="hero-sub">
                    Kết quả huấn luyện XGBoost trên ~7.143 mẫu sạch (log1p target, stratified split).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", "≈ 9,21 triệu ₫")
    m2.metric("RMSE", "≈ 25,4 triệu ₫")
    m3.metric("R² (log)", "0,75")
    m4.metric("R² (raw)", "0,58")

    st.markdown("---")
    st.markdown('<div class="section-title">Pipeline chính</div>', unsafe_allow_html=True)
    st.markdown(
        """
        1. **Làm sạch**: loại Href trùng, lọc giá 1–1.000 triệu, percentile 0.5–99.5%, rare category → "Khác".
        2. **Feature**: age, km, desc_len + 6 text flags (chính chủ, zin, lướt, ABS, smartkey, bán gấp) + one-hot brand/model/loại/dung tích/xuất xứ/quận.
        3. **Target**: `log1p(price)` → train → `expm1` khi predict.
        4. **Model so sánh**: Linear, Ridge, Huber, RF, HistGB, SVR, XGBoost, LGBM → **XGBoost tốt nhất**.
        5. **Anomaly**: residual % = (giá đăng − giá dự đoán) / giá dự đoán.
           - ≤ −35% → QUÁ RẺ | −35~−20% → Hơi rẻ | +25~+50% → Hơi đắt | ≥ +50% → QUÁ ĐẮT.
        """
    )

    st.markdown('<div class="section-title">Feature Importance (top)</div>', unsafe_allow_html=True)
    # Static top importance (từ model_meta)
    imp_data = pd.DataFrame({
        "Feature": ["age", "model_SH", "dung_tich_Trên 175 cc", "loai_xe_Xe số",
                    "km", "model_Vespa", "brand_Honda", "is_zin", "desc_len", "is_chinh_chu"],
        "Importance": [0.268, 0.267, 0.065, 0.043, 0.038, 0.031, 0.028, 0.022, 0.019, 0.015],
    })
    st.bar_chart(imp_data.set_index("Feature"))

    st.markdown('<div class="section-title">Thống kê anomaly (pipeline trước)</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    a1.metric("Residual-z |z|≥3", "~560 tin")
    a2.metric("P1/P99", "~350 tin")
    a3.metric("Agree ≥2 signals", "~520–585 tin")

    st.info(
        "Mô hình đã được đóng gói trong `best_price_model_bundle.joblib` / `xgb_model.json`. "
        "Khi deploy lên Streamlit Cloud chỉ cần push folder này + requirements.txt."
    )


# ============================================================
# PAGE 3 – DỰ BÁO / PHÂN TÍCH / KHUYẾN NGHỊ
# ============================================================
else:
    if BANNER_PRED.exists():
        st.image(str(BANNER_PRED), use_container_width=True)
    else:
        st.markdown(
            """
            <div class="hero">
                <div class="hero-badge">Prediction & Anomaly</div>
                <h1 class="hero-title">Dự đoán giá · Phát hiện bất thường · Batch</h1>
                <p class="hero-sub">
                    Nhập thông tin xe → nhận giá ước tính + kiểm tra khoảng hợp lý (±30% residual).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab_price, tab_anomaly, tab_batch = st.tabs([
        "📈 Dự đoán giá 1 xe",
        "🚨 Kiểm tra giá bất thường",
        "📁 Kiểm tra hàng loạt",
    ])

    # ---------- Brand / Model selector ----------
    def render_brand_model_selectors(prefix: str):
        col_brand, col_model = st.columns(2, gap="large")
        with col_brand:
            selected_brand = st.selectbox(
                "Thương hiệu xe *",
                options=brand_options,
                index=0,
                key=f"{prefix}_brand",
            )
            custom_brand = ""
            if selected_brand == OTHER_OPTION:
                custom_brand = st.text_input(
                    "Nhập thương hiệu khác *",
                    placeholder="Ví dụ: Benelli",
                    key=f"{prefix}_custom_brand",
                )

        if selected_brand == PLACEHOLDER:
            model_options = [PLACEHOLDER]
            disable_model = True
        elif selected_brand == OTHER_OPTION:
            model_options = top_frequency_options(
                data["model_clean"] if data is not None else pd.Series(["Vision", "SH", "Wave"]),
                top_n=12,
            )
            disable_model = False
        else:
            if data is not None:
                models_for_brand = data.loc[data["brand_clean"].eq(selected_brand), "model_clean"]
                model_options = top_frequency_options(models_for_brand, top_n=12)
            else:
                model_options = [PLACEHOLDER, "Vision", "SH", "Air Blade", "Wave", OTHER_OPTION]
            disable_model = False

        with col_model:
            selected_model = st.selectbox(
                "Dòng xe *",
                options=model_options,
                index=0,
                disabled=disable_model,
                key=f"{prefix}_model_{selected_brand}",
            )
            custom_model = ""
            if selected_model == OTHER_OPTION:
                custom_model = st.text_input(
                    "Nhập dòng xe khác *",
                    placeholder="Ví dụ: CB150R",
                    key=f"{prefix}_custom_model_{selected_brand}",
                )

        return (
            selected_brand,
            selected_model,
            resolve_other_value(selected_brand, custom_brand),
            resolve_other_value(selected_model, custom_model),
            custom_brand,
            custom_model,
        )

    # ========== TAB 1: DỰ ĐOÁN GIÁ ==========
    with tab_price:
        st.markdown('<div class="section-title">Thông tin xe cần định giá</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-cap">Thương hiệu & dòng xe hiển thị top theo tần suất trên Chợ Tốt.</div>',
            unsafe_allow_html=True,
        )

        (p_brand_c, p_model_c, p_brand, p_model, p_cbrand, p_cmodel) = render_brand_model_selectors("price")

        with st.form("price_form", clear_on_submit=False):
            c1, c2, c3 = st.columns(3, gap="large")
            with c1:
                p_vt = st.selectbox("Loại xe *", VEHICLE_TYPE_OPTIONS)
                p_dist = st.selectbox("Quận/Huyện *", district_options)
            with c2:
                p_eng = st.selectbox("Dung tích xe *", engine_options)
                p_ori = st.selectbox("Xuất xứ *", origin_options)
            with c3:
                p_km = st.number_input("Số km đã đi *", min_value=0, max_value=1_000_000, value=15000, step=500)
                p_before = st.checkbox("Xe đăng ký trước năm 1980")
                p_year = st.number_input(
                    "Năm đăng ký *",
                    min_value=1980, max_value=CURRENT_YEAR, value=2020, step=1,
                    disabled=p_before,
                )

            st.markdown("---")
            p_title = st.text_input("Tiêu đề tin đăng (tùy chọn)", max_chars=160, placeholder="VD: Vision chính chủ, máy êm...")
            p_desc = st.text_area("Mô tả chi tiết (tùy chọn)", height=100, max_chars=2000)

            submit_p = st.form_submit_button("💰 Dự đoán giá bán", use_container_width=True)

        if submit_p:
            required = {
                "thương hiệu xe": p_brand_c,
                "dòng xe": p_model_c,
                "quận/huyện": p_dist,
                "loại xe": p_vt,
                "dung tích xe": p_eng,
                "xuất xứ": p_ori,
            }
            errors = validate_required(required)
            if p_brand_c == OTHER_OPTION and not p_cbrand.strip():
                errors.append("Vui lòng nhập **thương hiệu khác**.")
            if p_model_c == OTHER_OPTION and not p_cmodel.strip():
                errors.append("Vui lòng nhập **dòng xe khác**.")

            if errors:
                st.error("Thông tin chưa đầy đủ.")
                for e in errors:
                    st.markdown(f"- {e}")
            else:
                input_data = build_vehicle_input(
                    district=p_dist, brand=p_brand, model=p_model,
                    vehicle_type=p_vt, engine_group=p_eng,
                    origin=p_ori, registration_year=int(p_year),
                    before_1980=p_before, mileage=int(p_km),
                    title=p_title, description=p_desc,
                )
                pred_price, source = predict_single(input_data)

                # So sánh thị trường: Q1 (25%) / Median / Q3 (75%)
                market_note = ""
                q1 = q2 = q3 = None
                n_same = 0
                if clean_df is not None:
                    mask = (clean_df["brand"] == p_brand) & (clean_df["model"] == p_model)
                    n_same = int(mask.sum())
                    if n_same >= 5:
                        prices = clean_df.loc[mask, "price"]
                        q1 = float(prices.quantile(0.25))
                        q2 = float(prices.median())
                        q3 = float(prices.quantile(0.75))
                        market_note = f" · {n_same} tin cùng dòng"

                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <div class="prediction-label">Giá bán ước tính</div>
                        <div class="prediction-price">{format_vnd(pred_price)}</div>
                        <div class="prediction-note">Nguồn: {source}{market_note} · Chỉ mang tính tham khảo</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Q1 / Median / Q3
                if q1 is not None:
                    st.markdown("##### So sánh giá thị trường (cùng dòng xe)")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Giá thấp phổ biến", format_vnd(q1), help="25% tin đăng cùng dòng có giá thấp hơn mức này")
                    c2.metric("Giá phổ biến nhất", format_vnd(q2), help="Mức giá trung vị – nhiều người bán quanh mức này")
                    c3.metric("Giá cao phổ biến", format_vnd(q3), help="75% tin đăng cùng dòng có giá thấp hơn mức này")

                    # ===== KHUYẾN NGHỊ =====
                    st.markdown("##### 💡 Khuyến nghị")
                    if pred_price < q1:
                        st.success(
                            f"**Giá AI thấp hơn mức phổ biến.**\n\n"
                            f"Ước tính ({format_vnd(pred_price)}) nằm dưới khoảng giá thấp phổ biến "
                            f"({format_vnd(q1)}). Nếu bạn **mua**: đây có thể là cơ hội tốt, "
                            f"nhưng nên kiểm tra kỹ tình trạng xe. Nếu bạn **bán**: giá này dễ thu hút "
                            f"người mua nhanh."
                        )
                    elif pred_price <= q2:
                        st.info(
                            f"**Giá AI ở mức hợp lý – hơi thấp.**\n\n"
                            f"Ước tính ({format_vnd(pred_price)}) nằm giữa giá thấp phổ biến "
                            f"({format_vnd(q1)}) và giá phổ biến nhất ({format_vnd(q2)}). "
                            f"Phù hợp để **mua** với giá tốt, hoặc **bán** nhanh nếu cần thanh khoản."
                        )
                    elif pred_price <= q3:
                        st.info(
                            f"**Giá AI ở mức hợp lý – hơi cao.**\n\n"
                            f"Ước tính ({format_vnd(pred_price)}) nằm giữa giá phổ biến nhất "
                            f"({format_vnd(q2)}) và giá cao phổ biến ({format_vnd(q3)}). "
                            f"Nếu **mua**: có thể thương lượng nhẹ. Nếu **bán**: giá chấp nhận được, "
                            f"có thể mất thêm thời gian để tìm khách."
                        )
                    else:
                        st.warning(
                            f"**Giá AI cao hơn mức phổ biến.**\n\n"
                            f"Ước tính ({format_vnd(pred_price)}) vượt giá cao phổ biến "
                            f"({format_vnd(q3)}). Nếu **mua**: nên thương lượng hoặc tìm xe khác. "
                            f"Nếu **bán**: giá này khó chốt nhanh, cân nhắc hạ xuống quanh "
                            f"{format_vnd(q2)} – {format_vnd(q3)}."
                        )

                    st.caption(
                        "Giá thấp phổ biến / phổ biến nhất / cao phổ biến lần lượt là mức 25%, 50%, 75% "
                        "của các tin cùng dòng trên thị trường. 50% tin đăng có giá nằm giữa hai mức thấp và cao."
                    )

                with st.expander("Xem dữ liệu đầu vào"):
                    st.dataframe(input_data, use_container_width=True, hide_index=True)

    # ========== TAB 2: BẤT THƯỜNG ==========
    with tab_anomaly:
        st.markdown('<div class="section-title">Kiểm tra giá đăng bán</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-cap">Residual % + 4 tín hiệu nâng cao (Residual-z, P1/P99, P10/P90, Unsupervised) → Composite Score.</div>',
            unsafe_allow_html=True,
        )

        (a_brand_c, a_model_c, a_brand, a_model, a_cbrand, a_cmodel) = render_brand_model_selectors("anomaly")

        with st.form("anomaly_form", clear_on_submit=False):
            c1, c2, c3 = st.columns(3, gap="large")
            with c1:
                a_vt = st.selectbox("Loại xe *", VEHICLE_TYPE_OPTIONS, key="a_vt")
                a_dist = st.selectbox("Quận/Huyện *", district_options, key="a_dist")
            with c2:
                a_eng = st.selectbox("Dung tích xe *", engine_options, key="a_eng")
                a_ori = st.selectbox("Xuất xứ *", origin_options, key="a_ori")
            with c3:
                a_km = st.number_input("Số km đã đi *", 0, 1_000_000, 15000, 500, key="a_km")
                a_before = st.checkbox("Xe đăng ký trước năm 1980", key="a_b1980")
                a_year = st.number_input(
                    "Năm đăng ký *", 1980, CURRENT_YEAR, 2020, 1,
                    disabled=a_before, key="a_year",
                )

            asking = st.number_input(
                "Giá muốn đăng bán (VNĐ) *",
                min_value=0, max_value=5_000_000_000, value=30_000_000, step=500_000,
            )

            st.markdown("---")
            a_title = st.text_input("Tiêu đề tin đăng", max_chars=160, key="a_title")
            a_desc = st.text_area("Mô tả chi tiết", height=90, max_chars=2000, key="a_desc")
            submit_a = st.form_submit_button("🚨 Kiểm tra giá bất thường", use_container_width=True)

        if submit_a:
            required = {
                "thương hiệu xe": a_brand_c,
                "dòng xe": a_model_c,
                "quận/huyện": a_dist,
                "loại xe": a_vt,
                "dung tích xe": a_eng,
                "xuất xứ": a_ori,
            }
            errors = validate_required(required)
            if a_brand_c == OTHER_OPTION and not a_cbrand.strip():
                errors.append("Vui lòng nhập **thương hiệu khác**.")
            if a_model_c == OTHER_OPTION and not a_cmodel.strip():
                errors.append("Vui lòng nhập **dòng xe khác**.")
            if asking <= 0:
                errors.append("Giá đăng bán phải > 0.")

            if errors:
                st.error("Thông tin chưa đầy đủ.")
                for e in errors:
                    st.markdown(f"- {e}")
            else:
                a_input = build_vehicle_input(
                    district=a_dist, brand=a_brand, model=a_model,
                    vehicle_type=a_vt, engine_group=a_eng,
                    origin=a_ori, registration_year=int(a_year),
                    before_1980=a_before, mileage=int(a_km),
                    title=a_title, description=a_desc,
                )
                expected, source = predict_single(a_input)
                is_anom, label, resid_pct, lower, upper = detect_anomaly(float(asking), expected)
                diff = float(asking) - expected

                m1, m2, m3 = st.columns(3)
                m1.metric("Giá mô hình", format_vnd(expected))
                m2.metric("Giá muốn đăng", format_vnd(asking))
                m3.metric("Chênh lệch", format_vnd(abs(diff)), delta=f"{resid_pct:+.1f}%")

                if "QUÁ" in label:
                    st.markdown(
                        f'<div class="anomaly-warning">🚨 {label}<br>'
                        f'Khoảng hợp lý tham khảo: {format_vnd(lower)} – {format_vnd(upper)}</div>',
                        unsafe_allow_html=True,
                    )
                elif "Hơi" in label:
                    st.markdown(
                        f'<div class="anomaly-info">⚡ {label}<br>'
                        f'Khoảng tham khảo: {format_vnd(lower)} – {format_vnd(upper)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="anomaly-ok">✅ {label}<br>'
                        f'Khoảng tham khảo: {format_vnd(lower)} – {format_vnd(upper)}</div>',
                        unsafe_allow_html=True,
                    )
                st.caption(f"Nguồn: {source} · Residual = (giá đăng − giá model) / giá model")

                # ===== TÍN HIỆU 1–5 + COMPOSITE + RADAR (thuật toán thật) =====
                try:
                    render_multi_signal_section(
                        float(asking), expected, resid_pct,
                        brand=a_brand,
                        model=a_model,
                        vehicle_type=a_vt,
                        engine_group=a_eng,
                        registration_year=int(a_year) if not a_before else 1979,
                        mileage=float(a_km),
                        title=a_title or "",
                        description=a_desc or "",
                    )
                except Exception as _sig_err:
                    st.error(f"Lỗi khi tính Tín hiệu 4–5: {_sig_err}")
                    st.info(
                        "Kiểm tra: file **signal45_artifacts.joblib** đã nằm cùng thư mục với app.py chưa? "
                        "Và đã cài matplotlib chưa (`pip install matplotlib`)?"
                    )
                    import traceback
                    st.code(traceback.format_exc())

    # ========== TAB 3: BATCH ==========
    with tab_batch:
        st.markdown('<div class="section-title">Kiểm tra dữ liệu hàng loạt</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-cap">Upload CSV → validate + dự đoán giá + gắn nhãn anomaly.</div>',
            unsafe_allow_html=True,
        )

        expected_columns = [
            "district", "brand", "model", "vehicle_type", "engine_group",
            "origin", "registration_year", "mileage",
        ]
        sample_df = pd.DataFrame([{
            "district": "Quận 1", "brand": "Honda", "model": "Vision",
            "vehicle_type": "Tay ga", "engine_group": "100 - 175 cc",
            "origin": "Việt Nam", "registration_year": 2022, "before_1980": 0,
            "mileage": 12000, "title": "Vision chính chủ",
            "description": "Xe đẹp, máy êm, giấy tờ đầy đủ",
            "asking_price": 28500000,
        }])

        st.download_button(
            "⬇️ Tải CSV mẫu",
            data=sample_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="mau_du_lieu_xe_may.csv",
            mime="text/csv",
        )

        batch_file = st.file_uploader("Tải tệp CSV cần kiểm tra", type=["csv"])

        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                missing = [c for c in expected_columns if c not in batch_df.columns]
                if missing:
                    st.error("Thiếu cột: " + ", ".join(missing))
                elif batch_df.empty:
                    st.warning("File không có dữ liệu.")
                else:
                    st.success(f"Đã đọc {len(batch_df)} dòng.")
                    st.dataframe(batch_df.head(10), use_container_width=True, hide_index=True)

                    if st.button("📁 Chạy kiểm tra hàng loạt", use_container_width=True):
                        result_df = batch_df.copy()
                        for col, default in {"before_1980": 0, "title": "", "description": "", "asking_price": np.nan}.items():
                            if col not in result_df.columns:
                                result_df[col] = default

                        validation_errors = []
                        for _, row in result_df.iterrows():
                            errs = []
                            for col in expected_columns:
                                val = row[col]
                                if pd.isna(val) or str(val).strip() in {"", PLACEHOLDER}:
                                    errs.append(f"Thiếu {col}")
                            try:
                                before = int(row["before_1980"])
                                year = int(row["registration_year"])
                                if before == 0 and (year < 1980 or year > CURRENT_YEAR):
                                    errs.append("Năm đăng ký không hợp lệ")
                            except Exception:
                                errs.append("Năm đăng ký không phải số")
                            try:
                                if float(row["mileage"]) < 0:
                                    errs.append("Số km âm")
                            except Exception:
                                errs.append("Số km không phải số")
                            validation_errors.append("; ".join(errs))

                        result_df["validation_error"] = validation_errors
                        result_df["is_valid"] = result_df["validation_error"].eq("")

                        preds, sources, labels, resids = [], [], [], []
                        s1_vals, s1_flags = [], []
                        s2_vals, s2_flags = [], []
                        s3_vals, s3_flags = [], []
                        s4_vals, s4_votes, s4_flags = [], [], []
                        composites, final_labels, modes = [], [], []

                        progress = st.progress(0, text="Đang dự đoán & tính 5 tín hiệu...")
                        n_rows = len(result_df)

                        for i, (_, row) in enumerate(result_df.iterrows()):
                            progress.progress((i + 1) / max(n_rows, 1), text=f"Xử lý dòng {i+1}/{n_rows}...")
                            if not row["is_valid"]:
                                preds.append(np.nan)
                                sources.append("Không dự đoán")
                                labels.append("")
                                resids.append(np.nan)
                                s1_vals.append(np.nan); s1_flags.append(False)
                                s2_vals.append(np.nan); s2_flags.append(False)
                                s3_vals.append(np.nan); s3_flags.append(False)
                                s4_vals.append(np.nan); s4_votes.append(0); s4_flags.append(False)
                                composites.append(np.nan); final_labels.append(""); modes.append("")
                                continue

                            input_row = row.drop(labels=["validation_error", "is_valid"], errors="ignore").to_frame().T
                            p, s = predict_single(input_row)
                            preds.append(p)
                            sources.append(s)

                            asking = row.get("asking_price")
                            has_asking = pd.notna(asking) and float(asking) > 0

                            if has_asking:
                                asking_f = float(asking)
                                _, lab, rp, _, _ = detect_anomaly(asking_f, p)
                                labels.append(lab)
                                resids.append(round(rp, 1))

                                # --- Tín hiệu 1–5 (Composite) ---
                                try:
                                    sig = compute_advanced_signals(
                                        asking_f, p, rp,
                                        brand=str(row.get("brand", "Khác") or "Khác"),
                                        model=str(row.get("model", "Khác") or "Khác"),
                                        vehicle_type=str(row.get("vehicle_type", "Tay ga") or "Tay ga"),
                                        engine_group=str(row.get("engine_group", "100 - 175 cc") or "100 - 175 cc"),
                                        registration_year=int(row.get("registration_year", 2020) or 2020),
                                        mileage=float(row.get("mileage", 15000) or 15000),
                                        title=str(row.get("title", "") or ""),
                                        description=str(row.get("description", "") or ""),
                                    )
                                    s1_vals.append(sig["s1_value"]); s1_flags.append(bool(sig["s1_flag"]))
                                    s2_vals.append(sig["s2_value"]); s2_flags.append(bool(sig["s2_flag"]))
                                    s3_vals.append(sig["s3_value"]); s3_flags.append(bool(sig["s3_flag"]))
                                    s4_vals.append(sig["s4_value"]); s4_votes.append(int(sig.get("s4_vote", 0)))
                                    s4_flags.append(bool(sig["s4_flag"]))
                                    composites.append(sig["composite"])
                                    final_labels.append(sig["final_label"])
                                    modes.append(sig.get("mode", "demo"))
                                except Exception:
                                    s1_vals.append(np.nan); s1_flags.append(False)
                                    s2_vals.append(np.nan); s2_flags.append(False)
                                    s3_vals.append(np.nan); s3_flags.append(False)
                                    s4_vals.append(np.nan); s4_votes.append(0); s4_flags.append(False)
                                    composites.append(np.nan); final_labels.append(""); modes.append("error")
                            else:
                                labels.append("")
                                resids.append(np.nan)
                                s1_vals.append(np.nan); s1_flags.append(False)
                                s2_vals.append(np.nan); s2_flags.append(False)
                                s3_vals.append(np.nan); s3_flags.append(False)
                                s4_vals.append(np.nan); s4_votes.append(0); s4_flags.append(False)
                                composites.append(np.nan); final_labels.append(""); modes.append("")

                        progress.empty()

                        result_df["predicted_price"] = preds
                        result_df["prediction_source"] = sources
                        result_df["anomaly_label"] = labels
                        result_df["residual_pct"] = resids

                        # Cột tín hiệu 1–5
                        result_df["s1_z"] = s1_vals
                        result_df["s1_flag"] = s1_flags
                        result_df["s2_mkt"] = s2_vals
                        result_df["s2_flag"] = s2_flags
                        result_df["s3_dist"] = s3_vals
                        result_df["s3_flag"] = s3_flags
                        result_df["s4_score"] = s4_vals
                        result_df["s4_vote"] = s4_votes
                        result_df["s4_flag"] = s4_flags
                        result_df["composite"] = composites
                        result_df["signal5_label"] = final_labels
                        result_df["signal_mode"] = modes

                        required_check_cols = [
                            "district", "brand", "model", "vehicle_type",
                            "engine_group", "origin", "registration_year", "mileage",
                        ]

                        def _is_missing(val):
                            if val is None:
                                return True
                            try:
                                if isinstance(val, float) and np.isnan(val):
                                    return True
                            except Exception:
                                pass
                            s = str(val).strip()
                            return s == "" or s.lower() in {"none", "nan", "null", "-- chọn --"}

                        def _is_anom(lab, composite=None, signal5=""):
                            # Residual label
                            if isinstance(lab, str) and lab and any(k in lab for k in ["QUÁ", "Hơi"]):
                                return True
                            # Composite Score (Tín hiệu 5) – ưu tiên
                            if isinstance(signal5, str) and signal5 in {"QUÁ RẺ", "QUÁ ĐẮT", "BẤT THƯỜNG"}:
                                return True
                            try:
                                if composite is not None and not (isinstance(composite, float) and np.isnan(composite)):
                                    if float(composite) >= 54.4:
                                        return True
                            except Exception:
                                pass
                            return False

                        # Dòng thiếu / lỗi
                        error_flags = []
                        for _, row in result_df.iterrows():
                            miss = False
                            for col in required_check_cols:
                                if col in result_df.columns and _is_missing(row.get(col)):
                                    miss = True
                                    break
                            try:
                                y = int(row.get("registration_year", 0))
                                if y < 1980 or y > CURRENT_YEAR:
                                    miss = True
                            except Exception:
                                miss = True
                            if not row.get("is_valid", True):
                                miss = True
                            error_flags.append(miss)

                        result_df["is_error_row"] = error_flags
                        result_df["có_lỗi"] = result_df["is_error_row"].map({True: "☑", False: ""})

                        result_df["is_anomaly"] = [
                            _is_anom(lab, comp, s5)
                            for lab, comp, s5 in zip(
                                result_df["anomaly_label"],
                                result_df["composite"],
                                result_df["signal5_label"],
                            )
                        ]
                        result_df["bất_thường"] = result_df["is_anomaly"].map({True: "☑", False: ""})

                        # Số tín hiệu flag (1–4)
                        result_df["n_signal_flags"] = (
                            result_df["s1_flag"].astype(int)
                            + result_df["s2_flag"].astype(int)
                            + result_df["s3_flag"].astype(int)
                            + result_df["s4_flag"].astype(int)
                        )

                        n_total = len(result_df)
                        n_error = int(result_df["is_error_row"].sum())
                        n_anom = int(result_df["is_anomaly"].sum())
                        n_valid = n_total - n_error
                        n_top5 = int((result_df["composite"] >= 54.4).fillna(False).sum()) if "composite" in result_df.columns else 0
                        n_agree2 = int((result_df["n_signal_flags"] >= 2).sum()) if "n_signal_flags" in result_df.columns else 0

                        # 1) Metrics
                        b1, b2, b3, b4, b5 = st.columns(5)
                        b1.metric("Tổng dòng", n_total)
                        b2.metric("Hợp lệ", n_valid)
                        b3.metric("Có lỗi", n_error)
                        b4.metric("Bất thường", n_anom)
                        b5.metric("Composite ≥54.4", n_top5)
                        st.caption(
                            f"Tín hiệu 1–5 · Agree ≥2 signals: **{n_agree2}** tin · "
                            f"Mode: {result_df['signal_mode'].mode().iloc[0] if len(result_df['signal_mode'].dropna()) else '—'}"
                        )

                        # 2) Bảng đầy đủ — lỗi = vàng, bất thường = đỏ (ưu tiên đỏ nếu vừa lỗi vừa bất thường)
                        st.markdown("##### Kết quả đầy đủ")
                        hide_cols = {
                            "is_error_row", "is_valid", "is_anomaly", "is_missing_row",
                            "s1_flag", "s2_flag", "s3_flag", "s4_flag", "signal_mode",
                        }
                        display_cols = [c for c in result_df.columns if c not in hide_cols]
                        view_df = result_df[display_cols].copy()

                        for col in required_check_cols:
                            if col in view_df.columns:
                                view_df[col] = view_df[col].apply(
                                    lambda v: "None" if _is_missing(v) else v
                                )

                        def highlight_rows(row):
                            is_err = str(row.get("có_lỗi", "")).strip() == "☑"
                            is_ano = str(row.get("bất_thường", "")).strip() == "☑"
                            if is_ano:
                                return ["background-color: #FECACA; color: #7F1D1D; font-weight: 600"] * len(row)
                            if is_err:
                                return ["background-color: #FEF08A; color: #713F12"] * len(row)
                            return [""] * len(row)

                        try:
                            styled = view_df.style.apply(highlight_rows, axis=1)
                            st.dataframe(styled, use_container_width=True, hide_index=True)
                        except Exception:
                            st.dataframe(view_df, use_container_width=True, hide_index=True)

                        # 3) Thông báo
                        st.warning(
                            f"**Có {n_error} tin đăng thiếu thông tin, có {n_anom} tin đăng bất thường "
                            f"(Composite ≥54.4: {n_top5}, Agree ≥2: {n_agree2}).**"
                        )

                        # 4) Bảng thiếu dữ liệu
                        if n_error > 0:
                            st.markdown(f"##### ⛔ Các mẫu thiếu dữ liệu ({n_error})")
                            err_df = result_df[result_df["is_error_row"]][display_cols].copy()
                            for col in required_check_cols:
                                if col in err_df.columns:
                                    err_df[col] = err_df[col].apply(
                                        lambda v: "None" if _is_missing(v) else v
                                    )
                            try:
                                err_styled = err_df.style.apply(
                                    lambda row: ["background-color: #FEF08A; color: #713F12"] * len(row),
                                    axis=1,
                                )
                                st.dataframe(err_styled, use_container_width=True, hide_index=True)
                            except Exception:
                                st.dataframe(err_df, use_container_width=True, hide_index=True)

                            err_out = io.BytesIO()
                            result_df[result_df["is_error_row"]].drop(
                                columns=["is_error_row", "is_anomaly"], errors="ignore"
                            ).to_csv(err_out, index=False, encoding="utf-8-sig")
                            st.download_button(
                                "⬇️ Tải các mẫu thiếu dữ liệu (CSV)",
                                data=err_out.getvalue(),
                                file_name="cac_mau_thieu_du_lieu.csv",
                                mime="text/csv",
                                use_container_width=True,
                            )

                        # 5) Bảng bất thường (residual + Composite / tín hiệu 1–5)
                        if n_anom > 0:
                            st.markdown(f"##### 🚨 Các mẫu bất thường về giá ({n_anom}) — Residual + Tín hiệu 1–5")
                            anom_df = result_df[result_df["is_anomaly"]][display_cols].copy()
                            try:
                                anom_styled = anom_df.style.apply(
                                    lambda row: ["background-color: #FECACA; color: #7F1D1D; font-weight: 600"] * len(row),
                                    axis=1,
                                )
                                st.dataframe(anom_styled, use_container_width=True, hide_index=True)
                            except Exception:
                                st.dataframe(anom_df, use_container_width=True, hide_index=True)

                            anom_out = io.BytesIO()
                            result_df[result_df["is_anomaly"]].drop(
                                columns=["is_error_row", "is_anomaly"], errors="ignore"
                            ).to_csv(anom_out, index=False, encoding="utf-8-sig")
                            st.download_button(
                                "⬇️ Tải các mẫu bất thường (CSV)",
                                data=anom_out.getvalue(),
                                file_name="cac_mau_bat_thuong.csv",
                                mime="text/csv",
                                use_container_width=True,
                            )

                        out = io.BytesIO()
                        result_df.drop(
                            columns=["is_error_row", "is_anomaly"], errors="ignore"
                        ).to_csv(out, index=False, encoding="utf-8-sig")
                        st.download_button(
                            "⬇️ Tải toàn bộ kết quả (CSV)",
                            data=out.getvalue(),
                            file_name="ket_qua_kiem_tra_hang_loat.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
            except Exception as exc:
                st.error(f"Lỗi xử lý CSV: {exc}")
        else:
            st.info(
                "Cột bắt buộc: **district, brand, model, vehicle_type, engine_group, "
                "origin, registration_year, mileage**. "
                "Tùy chọn: asking_price (để gắn nhãn anomaly), title, description."
            )


# Footer nhỏ
st.markdown("---")
st.caption("MOTORBIKE ML · DL07-K314 · Dữ liệu Chợ Tốt TP.HCM · XGBoost · Residual + 5 tín hiệu anomaly")

