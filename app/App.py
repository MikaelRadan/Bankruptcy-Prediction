import io
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path so joblib can resolve src.features.FinancialFeatureEngineer
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MODEL_PATH = BASE_DIR / "models" / "taiwan_bankruptcy_pipeline.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
DATA_PATH = BASE_DIR / "data" / "Taiwanese Bankruptcy.csv"
IMG_DIR = BASE_DIR / "images"

# Top 6 financial drivers verified by Permutation Importance (Cell 14)
KEY_COLS = [
    "Debt ratio %",
    "Interest-bearing debt interest rate",
    "Borrowing dependency",
    "ROA(C) before interest and depreciation before interest",
    "Quick Ratio",
    "Net Income to Total Assets",
]

# -------------------------------------------------------------------------
# 1. Page Configuration & Dark Command-Center Theme
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="Bankruptcy Risk Command Center",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Global Dark Obsidian Canvas */
    .stApp {
        background-color: #0B0F19;
        background-image:
            radial-gradient(circle at 12% 10%, rgba(59, 130, 246, 0.14) 0%, transparent 38%),
            radial-gradient(circle at 88% 85%, rgba(16, 185, 129, 0.10) 0%, transparent 40%);
        color: #E2E8F0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide default Streamlit chrome clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(11, 15, 25, 0.75);
        backdrop-filter: blur(10px);
    }

    /* Left Navigation Rail */
    section[data-testid="stSidebar"] {
        background-color: #0F1422 !important;
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }
    section[data-testid="stSidebar"] .stRadio > div {
        gap: 6px;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 10px 14px !important;
        transition: all 0.2s ease;
        color: #94A3B8 !important;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(59, 130, 246, 0.08);
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background: linear-gradient(90deg, rgba(59, 130, 246, 0.26) 0%, rgba(59, 130, 246, 0.06) 100%) !important;
        border: 1px solid rgba(96, 165, 250, 0.45) !important;
        border-left: 4px solid #3B82F6 !important;
        box-shadow: 0 0 18px rgba(59, 130, 246, 0.22);
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Top Command Center Header Bar */
    .cc-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 16px 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    }
    .cc-brand-title {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: 0.8px;
        color: #F8FAFC;
        margin: 0;
    }
    .cc-brand-sub {
        font-size: 0.84rem;
        color: #94A3B8;
        margin-top: 3px;
    }
    .cc-status-group {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
    }
    .cc-pill-live {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #34D399;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .cc-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 8px #10B981;
        display: inline-block;
    }
    .cc-pill-meta {
        background: rgba(59, 130, 246, 0.12);
        border: 1px solid rgba(96, 165, 250, 0.30);
        color: #93C5FD;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Native Bordered Containers Styled as Command-Center Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #141B2D !important;
        border: 1px solid rgba(148, 163, 184, 0.14) !important;
        border-radius: 14px !important;
        padding: 6px 10px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
    }

    /* Section Headings Inside Cards */
    .cc-section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .cc-caption {
        color: #94A3B8;
        font-size: 0.88rem;
        line-height: 1.55;
        margin-bottom: 12px;
    }

    /* KPI Stat Cards */
    .kpi-card {
        background: #141B2D;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #94A3B8;
        font-weight: 500;
        margin-bottom: 6px;
    }
    .kpi-value-row {
        display: flex;
        align-items: baseline;
        gap: 10px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
    }
    .kpi-delta-green {
        font-size: 0.78rem;
        font-weight: 600;
        color: #10B981;
    }
    .kpi-delta-amber {
        font-size: 0.78rem;
        font-weight: 600;
        color: #F59E0B;
    }
    .kpi-delta-red {
        font-size: 0.78rem;
        font-weight: 600;
        color: #F87171;
    }
    .kpi-delta-blue {
        font-size: 0.78rem;
        font-weight: 600;
        color: #60A5FA;
    }

    /* Portfolio Alert Bars & Verdict Banners */
    .verdict-safe {
        background: rgba(16, 185, 129, 0.13);
        border: 1px solid rgba(16, 185, 129, 0.40);
        border-left: 6px solid #10B981;
        border-radius: 12px;
        padding: 16px 20px;
        color: #D1FAE5;
        line-height: 1.6;
    }
    .verdict-danger {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.48);
        border-left: 6px solid #EF4444;
        border-radius: 12px;
        padding: 16px 20px;
        color: #FEE2E2;
        line-height: 1.6;
    }

    /* Guide Step Cards */
    .guide-step {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-top: 3px solid #3B82F6;
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
    }
    .guide-step-num {
        display: inline-block;
        background: rgba(59, 130, 246, 0.18);
        color: #60A5FA;
        border: 1px solid rgba(96, 165, 250, 0.35);
        border-radius: 8px;
        padding: 2px 10px;
        font-size: 0.76rem;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .guide-step-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 6px;
    }
    .guide-step-body {
        font-size: 0.88rem;
        color: #94A3B8;
        line-height: 1.55;
    }

    /* Primary CTA Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #3B82F6 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: 1px solid rgba(147, 197, 253, 0.45) !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.2rem !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 26px rgba(59, 130, 246, 0.50) !important;
        background: linear-gradient(135deg, #3B82F6 0%, #60A5FA 100%) !important;
    }

    /* Typography Polish */
    label, .stMarkdown p, .stMarkdown li {
        color: #CBD5E1;
    }
    h1, h2, h3, h4, h5 {
        color: #F8FAFC !important;
    }
    code {
        background: rgba(59, 130, 246, 0.14) !important;
        color: #93C5FD !important;
        border-radius: 5px;
        padding: 2px 6px;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------------------
# 2. Cached Loaders & Stress-Testing Engines
# -------------------------------------------------------------------------
@st.cache_data
def load_metadata():
    """Load deployment metadata (locked threshold & benchmark scores)."""
    defaults = {
        "model_name": "HistGradientBoostingClassifier",
        "chosen_threshold": 0.015,
        "cv_pr_auc": 0.5050,
        "cv_roc_auc": 0.9335,
        "test_roc_auc": 0.9616,
        "test_pr_auc": 0.5242,
    }
    if META_PATH.exists():
        try:
            loaded = json.loads(META_PATH.read_text(encoding="utf-8"))
            defaults.update(loaded)
        except Exception:
            pass
    return defaults


@st.cache_resource
def load_pipeline():
    """Load the serialized leakage-free Scikit-Learn pipeline."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reference_data():
    """Load and clean the reference dataset identically to the training notebook."""
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
    if constant_cols:
        df = df.drop(columns=constant_cols)
    X = df.drop(columns=["Bankrupt?"])
    y = df["Bankrupt?"]
    return X, y


@st.cache_data
def build_stress_test_assets(_pipeline, X_data: pd.DataFrame, y_data: pd.Series, default_thresh: float):
    """
    Build realistic base firm profiles (Healthy, Watchlist, Distressed) and a
    correlation map for single-factor conditional shock propagation.
    """
    healthy_profile = X_data[y_data == 0].median()
    distressed_profile = X_data[y_data == 1].median()

    # Find an authentic borderline/watchlist firm whose risk score sits near the threshold
    bankrupt_subset = X_data[y_data == 1]
    healthy_sample = X_data[y_data == 0].iloc[:250]
    probe_df = pd.concat([bankrupt_subset, healthy_sample], axis=0)
    probe_scores = _pipeline.predict_proba(probe_df)[:, 1]
    target_band = max(default_thresh * 1.5, 0.02)
    watchlist_pos = int(np.argmin(np.abs(probe_scores - target_band)))
    watchlist_profile = probe_df.iloc[watchlist_pos].copy()

    # Clean extreme 10^8+ scaling anomalies before calculating realistic correlations
    X_clean = X_data.copy()
    for col in X_clean.columns:
        s = X_clean[col]
        med = float(s.median())
        q99 = float(s.quantile(0.99))
        if abs(med) < 1.0 and q99 > 10.0:
            X_clean[col] = s.where(s.abs() <= 1.0, med)
        else:
            q01 = float(s.quantile(0.01))
            X_clean[col] = s.clip(q01, q99)

    corr_mat = X_clean.corr()
    stds = X_clean.std()

    # Map each non-key ratio to its single strongest correlated key driver (|r| >= 0.45)
    corr_links = {}
    valid_keys = [k for k in KEY_COLS if stds.get(k, 0.0) > 1e-9]
    for col in X_data.columns:
        if col in KEY_COLS:
            continue
        # Skip raw 10^8+ magnitude columns so linear propagation never explodes
        if float(X_data[col].abs().max()) > 10.0 or float(stds.get(col, 0.0)) <= 1e-9:
            continue
        best_k, best_r = None, 0.0
        for k in valid_keys:
            r = float(corr_mat.loc[col, k])
            if np.isfinite(r) and abs(r) > abs(best_r):
                best_k, best_r = k, r
        if best_k is not None and abs(best_r) >= 0.45:
            scale = float(stds[col] / stds[best_k])
            corr_links[col] = (
                best_k,
                best_r,
                scale,
                float(X_data[col].min()),
                float(X_data[col].max()),
            )

    profiles = {
        "healthy": healthy_profile,
        "watchlist": watchlist_profile,
        "distressed": distressed_profile,
    }
    return profiles, corr_links


meta = load_metadata()
DEFAULT_THRESHOLD = float(meta["chosen_threshold"])

try:
    pipeline = load_pipeline()
    X_ref, y_ref = load_reference_data()
except Exception as e:
    st.error(
        f"**Deployment Error:** Unable to load model or dataset files.\n\n"
        f"- Expected model: `{MODEL_PATH.relative_to(BASE_DIR)}`\n"
        f"- Expected data: `{DATA_PATH.relative_to(BASE_DIR)}`\n"
        f"- Details: `{e}`"
    )
    st.stop()

X_MEDIAN = X_ref.median()
BASE_PROFILES, CORR_LINKS = build_stress_test_assets(pipeline, X_ref, y_ref, DEFAULT_THRESHOLD)


def preprocess_uploaded_dataframe(raw_df: pd.DataFrame, reference_X: pd.DataFrame):
    """Align an uploaded CSV with the 94-feature training schema (with unique company IDs)."""
    clean_df = raw_df.copy()
    clean_df.columns = clean_df.columns.str.strip()

    raw_ids = None
    for candidate in ["Company", "Company Name", "Firm", "ID", "Name"]:
        if candidate in clean_df.columns:
            raw_ids = clean_df[candidate].astype(str).str.strip().tolist()
            break

    if raw_ids is None:
        unique_ids = [f"Company #{i + 1}" for i in range(len(clean_df))]
    else:
        seen = {}
        unique_ids = []
        for idx_i, raw_name in enumerate(raw_ids):
            base_name = raw_name if raw_name and raw_name.lower() != "nan" else f"Company #{idx_i + 1}"
            count = seen.get(base_name, 0) + 1
            seen[base_name] = count
            unique_ids.append(base_name if count == 1 else f"{base_name} (#{count})")

    missing_cols = []
    aligned_data = {}
    for col in reference_X.columns:
        if col in clean_df.columns:
            aligned_data[col] = pd.to_numeric(clean_df[col], errors="coerce").fillna(
                reference_X[col].median()
            ).values
        else:
            aligned_data[col] = np.full(len(clean_df), reference_X[col].median(), dtype=float)
            missing_cols.append(col)

    aligned_X = pd.DataFrame(aligned_data, index=unique_ids)
    aligned_X.index.name = "Company"
    return aligned_X, missing_cols


@st.cache_data
def generate_sample_csv():
    """Create a 3-company sample CSV (1 healthy + 2 bankrupt) with unique names."""
    healthy_idx = y_ref[y_ref == 0].index[0]
    bankrupt_idx = list(y_ref[y_ref == 1].index[:2])
    idx = [healthy_idx] + bankrupt_idx
    sample_df = X_ref.loc[idx].copy()
    labels = ["Firm Alpha", "Firm Beta", "Firm Gamma"]
    names = [
        f"{lbl} (Actual: {'Bankrupt' if y_ref.loc[i] == 1 else 'Healthy'})"
        for lbl, i in zip(labels, idx)
    ]
    sample_df.insert(0, "Company Name", names)
    return sample_df.to_csv(index=False).encode("utf-8")


@st.cache_data
def get_slider_bounds(col_name: str):
    """
    Return realistic (min, max, step, fmt) bounds that exclude 10^8+ scaling-trap
    anomalies while covering both healthy and distressed company ranges.
    """
    series = X_ref[col_name]
    bankrupt_series = X_ref.loc[y_ref == 1, col_name]
    med = float(series.median())
    q99_raw = float(series.quantile(0.99))

    # Filter out 10^8-10^9 unscaled anomalies in columns whose normal scale is [0, 1]
    if abs(med) < 1.0 and q99_raw > 10.0:
        clean_all = series[series.abs() <= 1.0]
        clean_bankrupt = bankrupt_series[bankrupt_series.abs() <= 1.0]
    else:
        clean_all = series
        clean_bankrupt = bankrupt_series

    low_v = min(float(clean_all.quantile(0.005)), float(clean_bankrupt.quantile(0.05)))
    high_v = max(float(clean_all.quantile(0.995)), float(clean_bankrupt.quantile(0.95)))
    span = high_v - low_v

    if span < 1e-4:
        min_v = max(0.0, round(med - 0.005, 5))
        max_v = round(med + 0.005, 5)
        step_v = 0.0001
        fmt = "%.5f"
    elif span <= 0.02:
        min_v = round(low_v, 5)
        max_v = round(high_v, 5)
        step_v = max(round(span / 200.0, 5), 0.00005)
        fmt = "%.5f"
    elif span <= 2.0:
        min_v = round(low_v, 4)
        max_v = round(high_v, 4)
        step_v = max(round(span / 200.0, 4), 0.0005)
        fmt = "%.4f"
    else:
        min_v = round(low_v, 2)
        max_v = round(high_v, 2)
        step_v = max(round(span / 200.0, 2), 0.01)
        fmt = "%.2f"

    return float(min_v), float(max_v), float(step_v), fmt


def apply_correlated_shocks(base_row: pd.Series, edited_values: dict, propagate: bool) -> pd.DataFrame:
    """Apply user slider changes and optionally propagate correlated accounting shocks."""
    sim_row = base_row.copy()
    for k, val in edited_values.items():
        sim_row[k] = val

    if propagate:
        for col, (driver_k, r, scale, c_min, c_max) in CORR_LINKS.items():
            if driver_k in edited_values:
                delta_k = edited_values[driver_k] - float(base_row[driver_k])
                if abs(delta_k) > 1e-12:
                    shifted = float(base_row[col]) + r * scale * delta_k
                    sim_row[col] = float(np.clip(shifted, c_min, c_max))

    return sim_row.to_frame().T[X_ref.columns]


def render_kpi_card(label: str, value: str, delta: str = "", tone: str = "blue"):
    """Render a sleek dark Command-Center KPI card."""
    delta_cls = {
        "green": "kpi-delta-green",
        "amber": "kpi-delta-amber",
        "red": "kpi-delta-red",
        "blue": "kpi-delta-blue",
    }.get(tone, "kpi-delta-blue")
    delta_html = f'<span class="{delta_cls}">{delta}</span>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value-row">
                <span class="kpi-value">{value}</span>
                {delta_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_donut_chart(healthy_cnt: int, high_risk_cnt: int):
    """Dark Command-Center donut chart."""
    fig, ax = plt.subplots(figsize=(4.4, 3.2), facecolor="#141B2D")
    ax.set_facecolor("#141B2D")

    values = [healthy_cnt, high_risk_cnt]
    colors = ["#10B981", "#EF4444"]
    labels = ["Healthy (Class 0)", "High-Risk (Class 1)"]

    if sum(values) == 0:
        values = [1]
        colors = ["#334155"]
        labels = ["No Data"]

    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=120,
        wedgeprops={"width": 0.34, "edgecolor": "#141B2D", "linewidth": 2.5},
    )
    total = healthy_cnt + high_risk_cnt
    ax.text(0, 0.08, f"{total:,}", ha="center", va="center",
            fontsize=18, fontweight="bold", color="#F8FAFC")
    ax.text(0, -0.18, "Firms Audited", ha="center", va="center",
            fontsize=8.5, color="#94A3B8")

    ax.legend(
        wedges,
        [f"{lbl}: {val:,}" for lbl, val in zip(labels, values)],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        labelcolor="#CBD5E1",
    )
    plt.tight_layout()
    return fig


def render_risk_scatter(df_plot: pd.DataFrame, thresh: float):
    """Dark Command-Center scatter plot: Debt Ratio % vs Risk Score."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0), facecolor="#141B2D")
    ax.set_facecolor("#141B2D")

    safe_df = df_plot[df_plot["Risk Score"] < thresh]
    risk_df = df_plot[df_plot["Risk Score"] >= thresh]

    dense = len(df_plot) > 200
    s_safe = 14 if dense else 58
    s_risk = 24 if dense else 68
    a_safe = 0.40 if dense else 0.90
    a_risk = 0.85 if dense else 0.95

    if not safe_df.empty:
        ax.scatter(
            safe_df["Debt ratio %"],
            safe_df["Risk Score"],
            color="#10B981",
            s=s_safe,
            alpha=a_safe,
            edgecolors="none" if dense else "#064E3B",
            linewidth=0.7,
            label=f"Healthy ({len(safe_df):,})",
        )
    if not risk_df.empty:
        ax.scatter(
            risk_df["Debt ratio %"],
            risk_df["Risk Score"],
            color="#EF4444",
            s=s_risk,
            alpha=a_risk,
            edgecolors="none" if dense else "#7F1D1D",
            linewidth=0.7,
            label=f"High-Risk ({len(risk_df):,})",
        )

    ax.axhline(
        thresh,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.3,
        label=f"Threshold ({thresh:.3f})",
    )
    ax.set_xlabel("Debt Ratio %", color="#94A3B8", fontsize=8.5)
    ax.set_ylabel("Bankruptcy Risk Score", color="#94A3B8", fontsize=8.5)
    ax.set_ylim(-0.04, 1.05)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(True, linestyle="--", alpha=0.16, color="#94A3B8")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#334155")

    ax.legend(frameon=False, fontsize=7.6, labelcolor="#CBD5E1", loc="best")
    plt.tight_layout()
    return fig


def render_single_gauge_chart(score: float, thresh: float):
    """Visual gauge ring for a single company's risk score."""
    fig, ax = plt.subplots(figsize=(4.2, 3.0), facecolor="#141B2D")
    ax.set_facecolor("#141B2D")

    is_risk = score >= thresh
    # Keep a small visible arc when flagged high-risk near low thresholds (e.g., 2.5%)
    visual_fill = min(max(score, 0.05 if is_risk else 0.0), 1.0)
    fill_color = "#EF4444" if is_risk else "#10B981"

    ax.pie(
        [visual_fill, 1.0 - visual_fill],
        colors=[fill_color, "#1E293B"],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.30, "edgecolor": "#141B2D", "linewidth": 2},
    )
    ax.text(0, 0.12, f"{score:.2%}", ha="center", va="center",
            fontsize=18, fontweight="bold", color="#F8FAFC")
    status_lbl = "🚨 HIGH RISK" if is_risk else "✅ HEALTHY"
    ax.text(0, -0.18, status_lbl, ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=fill_color)
    ax.set_title(
        f"Score vs. Threshold ({thresh:.3f} / {thresh:.1%})",
        color="#94A3B8",
        fontsize=8.8,
        pad=4,
    )
    plt.tight_layout()
    return fig


# -------------------------------------------------------------------------
# 3. Left Navigation Sidebar
# -------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="font-size:1.05rem; font-weight:800; color:#F8FAFC; '
        'letter-spacing:0.6px; padding:4px 4px 10px 4px;">🏛️ RISK COMMAND</div>',
        unsafe_allow_html=True,
    )

    nav_section = st.radio(
        "Navigation",
        [
            "📥 Batch CSV Audit",
            "🎛️ Stress Testing",
            "🏢 Historical Audit",
            "📘 User Guide (Start Here)",
            "⚙️ Model Specs",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("##### 🎯 Policy Calibration")
    threshold = st.slider(
        "Decision Threshold",
        min_value=0.005,
        max_value=0.600,
        value=DEFAULT_THRESHOLD,
        step=0.005,
        format="%.3f",
        help=(
            "Companies with a predicted risk score >= threshold are flagged as "
            "High-Risk (Class 1). Default 0.015 was locked via out-of-fold CV."
        ),
    )
    st.caption(
        f"Locked CV Default: **`{DEFAULT_THRESHOLD:.3f}`** (`{DEFAULT_THRESHOLD:.1%}`). "
        "Lower = catch more bankruptcies (higher Recall); Higher = fewer false alarms."
    )

    st.markdown("---")
    st.caption(
        f"**Active Engine:** `{meta['model_name']}`\n\n"
        f"**Test PR-AUC:** `{meta['test_pr_auc']:.4f}` • "
        f"**ROC-AUC:** `{meta['test_roc_auc']:.4f}`"
    )


# -------------------------------------------------------------------------
# 4. Top Command-Center Header Bar
# -------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="cc-topbar">
        <div>
            <div class="cc-brand-title">CORPORATE BANKRUPTCY INTELLIGENCE</div>
            <div class="cc-brand-sub">
                Leakage-Free Financial Risk Pipeline • FinancialFeatureEngineer + HistGradientBoosting
            </div>
        </div>
        <div class="cc-status-group">
            <span class="cc-pill-live"><span class="cc-dot"></span> Command Center</span>
            <span class="cc-pill-meta">Threshold: {threshold:.3f} ({threshold:.1%})</span>
            <span class="cc-pill-meta">Test PR-AUC: {meta['test_pr_auc']:.4f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================================
# SECTION 1: BATCH CSV AUDIT (Command-Center Portfolio View)
# =========================================================================
if nav_section == "📥 Batch CSV Audit":
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Active Features", f"{X_ref.shape[1]}", "+6 Engineered", "blue")
    with s2:
        render_kpi_card("Test PR-AUC", f"{meta['test_pr_auc']:.4f}", "vs 0.0323 Naive", "green")
    with s3:
        render_kpi_card("Test ROC-AUC", f"{meta['test_roc_auc']:.4f}", "Held-Out 20%", "green")
    with s4:
        render_kpi_card("Active Threshold", f"{threshold:.3f}", f"{threshold:.1%} Cutoff", "amber")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            '<div class="cc-section-title">📥 Multi-Company CSV Upload & Editable Queue</div>'
            '<div class="cc-caption">Upload corporate financial ratios in CSV format (or test '
            'immediately with our built-in 3-firm sample). The pipeline automatically strips '
            'column whitespace, engineers 6 domain ratios, applies signed <code>log1p</code> '
            '& <code>StandardScaler</code>, and flags distressed firms.</div>',
            unsafe_allow_html=True,
        )

        up_col1, up_col2 = st.columns([2.2, 1])
        with up_col1:
            uploaded_file = st.file_uploader(
                "Upload Company Financial Statements (CSV)", type=["csv"]
            )
        with up_col2:
            st.markdown("##### 🧪 Quick Test Template")
            st.download_button(
                label="⬇️ Download 3-Firm Sample CSV",
                data=generate_sample_csv(),
                file_name="sample_3_companies_taiwan_format.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.caption(
                "Sample rows come from the original dataset (1 Healthy + 2 Bankrupt) for "
                "schema testing."
            )

        if uploaded_file is not None:
            source_sig = f"upload::{uploaded_file.name}::{uploaded_file.size}"
            try:
                raw_user_df = pd.read_csv(uploaded_file)
            except Exception as e:
                st.error(f"Could not read CSV file: `{e}`")
                st.stop()
            aligned_batch_X, missing_cols = preprocess_uploaded_dataframe(raw_user_df, X_ref)
            st.success(
                f"✅ Loaded **{len(aligned_batch_X):,} companies** aligned to all "
                f"{X_ref.shape[1]} pipeline features."
            )
            if missing_cols:
                st.warning(
                    f"⚠️ **{len(missing_cols)} of {X_ref.shape[1]} features were missing** "
                    f"and filled with reference medians. Predictions may be less reliable."
                )
                with st.expander("Inspect missing columns"):
                    st.write(missing_cols)
        else:
            source_sig = "sample::3firms"
            st.info(
                "💡 **Preview Mode:** Showing 3 sample firms. Double-click any cell below "
                "to simulate changes, or upload your own CSV above."
            )
            raw_default_df = pd.read_csv(io.BytesIO(generate_sample_csv()))
            aligned_batch_X, _ = preprocess_uploaded_dataframe(raw_default_df, X_ref)

        st.markdown("##### ✏️ Interactive Key-Driver Table (Editable)")
        editor_df = aligned_batch_X[KEY_COLS].reset_index()
        edited_df = st.data_editor(
            editor_df,
            use_container_width=True,
            num_rows="dynamic",
            key=f"editor_{source_sig}",
        )

        run_batch = st.button(
            "🚀 Run Risk Intelligence Pipeline on All Firms",
            type="primary",
            use_container_width=True,
        )

    # Fast vectorized scoring & persistence in session_state
    if run_batch:
        edited_clean = edited_df.dropna(subset=KEY_COLS).reset_index(drop=True)
        dropped = len(edited_df) - len(edited_clean)
        if dropped > 0:
            st.caption(f"ℹ️ {dropped} incomplete row(s) skipped.")

        if edited_clean.empty:
            st.error("No valid rows available to score. Please fill in all key ratios.")
        else:
            names = []
            for i, val in enumerate(edited_clean["Company"].tolist()):
                clean_name = str(val).strip() if pd.notna(val) else ""
                names.append(clean_name if clean_name and clean_name.lower() != "nan" else f"Company #{i + 1}")

            # Vectorized reconstruction of the full 94-feature matrix (instant even for 6,819+ rows)
            final_batch_X = aligned_batch_X.reindex(names).copy()
            final_batch_X = final_batch_X.fillna(X_MEDIAN)
            final_batch_X.index = range(len(names))
            for col in KEY_COLS:
                final_batch_X[col] = pd.to_numeric(edited_clean[col], errors="coerce").fillna(X_MEDIAN[col]).values

            scores = pipeline.predict_proba(final_batch_X[X_ref.columns])[:, 1]
            st.session_state["batch_audit_data"] = {
                "source_sig": source_sig,
                "names": names,
                "scores": scores,
                "key_df": edited_clean[KEY_COLS].reset_index(drop=True),
            }

    # Render Audit Results whenever available for the current file (live-updates with threshold & filter)
    cached_batch = st.session_state.get("batch_audit_data")
    if cached_batch is not None and cached_batch["source_sig"] == source_sig:
        names = cached_batch["names"]
        scores = cached_batch["scores"]
        key_df = cached_batch["key_df"]
        preds = (scores >= threshold).astype(int)

        total_firms = len(scores)
        high_risk_count = int(preds.sum())
        healthy_count = total_firms - high_risk_count
        risk_rate = high_risk_count / total_firms if total_firms else 0.0

        # Prominent Red/Green Portfolio Alert Banner
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        if high_risk_count > 0:
            st.markdown(
                f"""
                <div class="verdict-danger">
                    🚨 <b>BANKRUPTCY RISK ALERT — {high_risk_count:,} OF {total_firms:,} COMPANIES FLAGGED HIGH-RISK ({risk_rate:.1%})</b><br>
                    Companies scoring ≥ <b>{threshold:.3f} ({threshold:.1%})</b> are sorted at the top of the ledger below for immediate credit-audit review.
                    The remaining <b>{healthy_count:,}</b> companies are classified as ✅ <b>Healthy</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="verdict-safe">
                    ✅ <b>PORTFOLIO CLEAR — ALL {total_firms:,} COMPANIES CLASSIFIED AS HEALTHY</b><br>
                    No firm met or exceeded the active audit cutoff of <b>{threshold:.3f} ({threshold:.1%})</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        results_table = pd.DataFrame({
            "Company": names,
            "Status": ["🚨 HIGH RISK" if p == 1 else "✅ HEALTHY" for p in preds],
            "Risk Score": scores,
            "Audit Recommendation": [
                "🚨 HIGH RISK: Escalate for Credit Audit" if p == 1
                else "✅ HEALTHY: Standard Monitoring"
                for p in preds
            ],
        })
        results_table = pd.concat([results_table, key_df], axis=1)
        results_table = results_table.sort_values("Risk Score", ascending=False).reset_index(drop=True)

        left_main, right_charts = st.columns([1.85, 1.0], gap="medium")

        with left_main:
            r1, r2, r3 = st.columns(3)
            with r1:
                render_kpi_card("Firms Audited", f"{total_firms:,}", "Sorted by Risk", "blue")
            with r2:
                render_kpi_card(
                    "🚨 High-Risk (Class 1)",
                    f"{high_risk_count:,}",
                    f"{risk_rate:.1%} Flagged",
                    "red" if high_risk_count > 0 else "green",
                )
            with r3:
                render_kpi_card("✅ Healthy (Class 0)", f"{healthy_count:,}", "Standard Monitor", "green")

            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                head_l, head_r = st.columns([1.2, 1.5])
                with head_l:
                    st.markdown(
                        '<div class="cc-section-title">📋 Portfolio Audit Ledger</div>',
                        unsafe_allow_html=True,
                    )
                with head_r:
                    status_filter = st.radio(
                        "Filter Ledger",
                        ["All Firms", "🚨 High-Risk Only", "✅ Healthy Only"],
                        horizontal=True,
                        label_visibility="collapsed",
                    )

                if status_filter == "🚨 High-Risk Only":
                    display_df = results_table[results_table["Status"] == "🚨 HIGH RISK"]
                elif status_filter == "✅ Healthy Only":
                    display_df = results_table[results_table["Status"] == "✅ HEALTHY"]
                else:
                    display_df = results_table

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Risk Score": st.column_config.ProgressColumn(
                            "Risk Score",
                            help="Model bankruptcy risk score between 0.000 and 1.000.",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.4f",
                        )
                    },
                )
                st.download_button(
                    label=f"📥 Export Audit Report CSV ({len(display_df):,} rows)",
                    data=display_df.to_csv(index=False).encode("utf-8"),
                    file_name="bankruptcy_audit_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with right_charts:
            with st.container(border=True):
                st.markdown(
                    '<div class="cc-section-title">🍩 Portfolio Risk Distribution</div>',
                    unsafe_allow_html=True,
                )
                fig_donut = render_donut_chart(healthy_count, high_risk_count)
                st.pyplot(fig_donut, use_container_width=True)
                plt.close(fig_donut)

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(
                    '<div class="cc-section-title">📈 Leverage vs. Risk Score</div>',
                    unsafe_allow_html=True,
                )
                fig_scatter = render_risk_scatter(results_table, threshold)
                st.pyplot(fig_scatter, use_container_width=True)
                plt.close(fig_scatter)


# =========================================================================
# SECTION 2: SCENARIO STRESS TESTING (Interactive Sliders)
# =========================================================================
elif nav_section == "🎛️ Stress Testing":
    with st.container(border=True):
        st.markdown(
            '<div class="cc-section-title">🎛️ Financial Ratio Stress-Testing Simulator</div>'
            '<div class="cc-caption">Select a starting firm profile and adjust the top 6 drivers '
            'identified by <b>Permutation Importance</b>. Enable <b>Realistic Correlated Mode</b> '
            'so linked accounting ratios (e.g., <code>Net worth/Assets</code>, <code>ROA(A/B)</code>) '
            'move consistently with your stress scenario instead of remaining frozen.</div>',
            unsafe_allow_html=True,
        )

        ctrl_l, ctrl_r = st.columns([1.8, 1.2])
        with ctrl_l:
            profile_choice = st.radio(
                "Starting Base Firm Profile:",
                [
                    "🟢 Healthy Firm (Class 0 Median)",
                    "🟡 Watchlist Firm (Borderline)",
                    "🔴 Distressed Firm (Class 1 Median)",
                ],
                horizontal=True,
            )
        with ctrl_r:
            propagate_shocks = st.toggle(
                "Realistic Mode: Sync Correlated Ratios",
                value=True,
                help=(
                    "When ON, shifting a primary driver also shifts tightly correlated ratios "
                    "(|r| >= 0.45) proportionally. Turn OFF to isolate only the 6 sliders."
                ),
            )

    profile_map = {
        "🟢 Healthy Firm (Class 0 Median)": "healthy",
        "🟡 Watchlist Firm (Borderline)": "watchlist",
        "🔴 Distressed Firm (Class 1 Median)": "distressed",
    }
    profile_key = profile_map[profile_choice]
    base_row = BASE_PROFILES[profile_key].copy()
    base_score = float(pipeline.predict_proba(base_row.to_frame().T[X_ref.columns])[0, 1])

    edited_values = {}
    left_panel, right_panel = st.columns([1.65, 1.0], gap="medium")

    with left_panel:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            with st.container(border=True):
                st.markdown(
                    '<div class="cc-section-title">⚠️ Leverage & Debt Burden</div>',
                    unsafe_allow_html=True,
                )
                for feat, label in [
                    ("Debt ratio %", "Debt Ratio % (Liabilities / Assets)"),
                    ("Interest-bearing debt interest rate", "Interest-Bearing Debt Rate"),
                    ("Borrowing dependency", "Borrowing Dependency"),
                ]:
                    mn, mx, stp, fmt = get_slider_bounds(feat)
                    default_v = min(max(float(base_row[feat]), mn), mx)
                    edited_values[feat] = st.slider(
                        label,
                        min_value=mn,
                        max_value=mx,
                        value=default_v,
                        step=stp,
                        format=fmt,
                        key=f"stress_{profile_key}_{feat}",
                    )

        with col_b:
            with st.container(border=True):
                st.markdown(
                    '<div class="cc-section-title">💹 Profitability & Liquidity</div>',
                    unsafe_allow_html=True,
                )
                for feat, label in [
                    (
                        "ROA(C) before interest and depreciation before interest",
                        "ROA(C) Operating Return",
                    ),
                    ("Quick Ratio", "Quick Ratio (Short-Term Liquidity)"),
                    ("Net Income to Total Assets", "Net Income to Total Assets"),
                ]:
                    mn, mx, stp, fmt = get_slider_bounds(feat)
                    default_v = min(max(float(base_row[feat]), mn), mx)
                    edited_values[feat] = st.slider(
                        label,
                        min_value=mn,
                        max_value=mx,
                        value=default_v,
                        step=stp,
                        format=fmt,
                        key=f"stress_{profile_key}_{feat}",
                    )

        st.caption(
            "⚡ **Live Evaluation Active:** Drag any slider above to update the gauge immediately. "
            f"Mode: **{'Realistic Correlated Shocks (' + str(len(CORR_LINKS)) + ' linked ratios)' if propagate_shocks else 'Isolated 6-Feature Ceteris Paribus'}**."
        )

    sim_df = apply_correlated_shocks(base_row, edited_values, propagate=propagate_shocks)
    score = float(pipeline.predict_proba(sim_df)[0, 1])
    score_delta = score - base_score
    is_bankrupt = score >= threshold

    with right_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">📊 Live Stress-Test Verdict</div>',
                unsafe_allow_html=True,
            )
            fig_gauge = render_single_gauge_chart(score, threshold)
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close(fig_gauge)

            m1, m2 = st.columns(2)
            with m1:
                render_kpi_card("Base Profile Score", f"{base_score:.2%}", "Before Stress", "blue")
            with m2:
                delta_tone = "red" if score_delta > 0.001 else ("green" if score_delta < -0.001 else "blue")
                render_kpi_card("Simulated Change", f"{score_delta:+.2%}", "Live Impact", delta_tone)

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            if is_bankrupt:
                st.markdown(
                    f"""
                    <div class="verdict-danger">
                        <b>🚨 HIGH DISTRESS RISK — CLASS 1</b><br>
                        Risk Score <b>{score:.4f}</b> ({score:.2%}) ≥ Threshold
                        <b>{threshold:.3f}</b>.<br>
                        <b>Action:</b> Escalate firm to Credit Risk Committee.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-safe">
                        <b>✅ LOW DISTRESS RISK — CLASS 0</b><br>
                        Risk Score <b>{score:.4f}</b> ({score:.2%}) &lt; Threshold
                        <b>{threshold:.3f}</b>.<br>
                        <b>Action:</b> Standard periodic monitoring.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# =========================================================================
# SECTION 3: HISTORICAL COMPANY INSPECTOR
# =========================================================================
elif nav_section == "🏢 Historical Audit":
    left_hist, right_hist = st.columns([1.65, 1.0], gap="medium")

    with left_hist:
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">🏢 Historical Company Record Inspector</div>'
                '<div class="cc-caption">Inspect any of the 6,819 historical firms from the '
                'Taiwan Stock Exchange dataset (1999–2009) and compare the pipeline prediction '
                'against its real historical outcome.</div>',
                unsafe_allow_html=True,
            )

            pick_col1, pick_col2 = st.columns([2, 1])
            with pick_col1:
                idx = st.number_input(
                    f"Company Row Index (0 to {len(X_ref) - 1})",
                    min_value=0,
                    max_value=len(X_ref) - 1,
                    value=min(1212, len(X_ref) - 1),
                    step=1,
                )
            with pick_col2:
                st.caption("Quick examples to try:\n- `1212` (Bankrupt)\n- `0` (Bankrupt)\n- `10` (Healthy)")

            input_data = X_ref.iloc[[idx]].copy()
            ground_truth = int(y_ref.iloc[idx])

            truth_badge = (
                "🔴 Class 1 — Confirmed Historical Bankruptcy"
                if ground_truth == 1
                else "🟢 Class 0 — Historically Healthy / Active"
            )
            st.info(f"**Historical Ground Truth (Company #{idx}):** {truth_badge}")
            st.caption(
                "⚠️ Note: This row may belong to the 80% training split, so an accurate match "
                "here is an inspection check rather than out-of-sample proof."
            )

            st.markdown("##### Key Financial Snapshot")
            snap_df = pd.DataFrame({
                "Financial Ratio": KEY_COLS,
                "Company Value": [float(input_data[c].iloc[0]) for c in KEY_COLS],
                "Dataset Median": [float(X_MEDIAN[c]) for c in KEY_COLS],
            })
            st.dataframe(snap_df, use_container_width=True, hide_index=True)

            with st.expander(f"📄 View all {X_ref.shape[1]} raw financial ratios"):
                st.dataframe(input_data, use_container_width=True)

    with right_hist:
        score = float(pipeline.predict_proba(input_data)[0, 1])
        is_bankrupt = score >= threshold
        matched = int(is_bankrupt) == ground_truth

        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">🎯 Prediction vs. Ground Truth</div>',
                unsafe_allow_html=True,
            )
            fig_gauge = render_single_gauge_chart(score, threshold)
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close(fig_gauge)

            if is_bankrupt:
                st.markdown(
                    f"""
                    <div class="verdict-danger">
                        <b>🚨 Predicted: Class 1 (Bankrupt)</b><br>
                        Score: <b>{score:.4f}</b> ({score:.2%}) vs. Threshold <b>{threshold:.3f}</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-safe">
                        <b>✅ Predicted: Class 0 (Healthy)</b><br>
                        Score: <b>{score:.4f}</b> ({score:.2%}) vs. Threshold <b>{threshold:.3f}</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            if matched:
                st.success("✔️ Prediction matches the historical ground truth.")
            else:
                st.warning("✖️ Prediction differs from the historical ground truth.")


# =========================================================================
# SECTION 4: USER GUIDE (Beginner-Friendly Handbook)
# =========================================================================
elif nav_section == "📘 User Guide (Start Here)":
    with st.container(border=True):
        st.markdown(
            '<div class="cc-section-title">📘 Quick-Start User Handbook</div>'
            '<div class="cc-caption">New to this platform? Follow these four simple steps to '
            'audit companies, run realistic stress tests, and interpret bankruptcy risk scores '
            'with confidence — no machine learning background required.</div>',
            unsafe_allow_html=True,
        )

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.markdown(
                """
                <div class="guide-step">
                    <div class="guide-step-num">STEP 1</div>
                    <div class="guide-step-title">Choose a Mode</div>
                    <div class="guide-step-body">
                        Use the left sidebar to switch between <b>Batch CSV Audit</b>
                        (multiple firms), <b>Stress Testing</b> (live what-if simulator),
                        and <b>Historical Audit</b> (real Taiwanese firms).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                """
                <div class="guide-step">
                    <div class="guide-step-num">STEP 2</div>
                    <div class="guide-step-title">Upload or Simulate</div>
                    <div class="guide-step-body">
                        In Batch Audit, download the <b>3-Firm Sample CSV</b> or upload your own
                        file. In Stress Testing, pick a <b>Base Firm Profile</b> (Healthy,
                        Watchlist, or Distressed) and move any slider.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                """
                <div class="guide-step">
                    <div class="guide-step-num">STEP 3</div>
                    <div class="guide-step-title">Calibrate Sensitivity</div>
                    <div class="guide-step-body">
                        Keep the sidebar <b>Decision Threshold</b> at <code>0.015</code> for our
                        validated trade-off. Lowering it catches more distressed firms; raising it
                        reduces false alarms.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g4:
            st.markdown(
                """
                <div class="guide-step">
                    <div class="guide-step-num">STEP 4</div>
                    <div class="guide-step-title">Filter & Export</div>
                    <div class="guide-step-body">
                        High-risk companies automatically appear at the top of the ledger with 🚨
                        alerts. Filter by <b>High-Risk Only</b>, inspect the charts, and export the
                        audit report as a CSV file.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    col_guide_l, col_guide_r = st.columns([1.25, 1.0], gap="medium")

    with col_guide_l:
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">📚 Glossary of the 6 Key Financial Drivers</div>'
                '<div class="cc-caption">These 6 ratios have the strongest impact on model '
                'predictions (ranked by Permutation Importance on PR-AUC):</div>',
                unsafe_allow_html=True,
            )
            glossary_df = pd.DataFrame([
                {
                    "Financial Ratio": "Debt ratio %",
                    "What It Measures": "Share of total assets financed by debt (Total Liabilities / Total Assets).",
                    "Risk Signal": "Higher = Riskier",
                },
                {
                    "Financial Ratio": "Interest-bearing debt interest rate",
                    "What It Measures": "Effective borrowing cost paid on interest-bearing debt.",
                    "Risk Signal": "Higher = Riskier",
                },
                {
                    "Financial Ratio": "Borrowing dependency",
                    "What It Measures": "Reliance on external borrowing relative to shareholders' equity.",
                    "Risk Signal": "Higher = Riskier",
                },
                {
                    "Financial Ratio": "ROA(C) before interest & depreciation",
                    "What It Measures": "Core operating return generated from company assets.",
                    "Risk Signal": "Lower = Riskier",
                },
                {
                    "Financial Ratio": "Quick Ratio",
                    "What It Measures": "Ability to pay immediate short-term obligations using liquid assets.",
                    "Risk Signal": "Lower = Riskier",
                },
                {
                    "Financial Ratio": "Net Income to Total Assets",
                    "What It Measures": "Bottom-line profitability relative to total company size.",
                    "Risk Signal": "Lower = Riskier",
                },
            ])
            st.dataframe(glossary_df, use_container_width=True, hide_index=True)

    with col_guide_r:
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">❓ Why Is the Default Threshold 0.015 (Not 0.50)?</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
- **Severe Class Imbalance:** Only **3.23%** of companies in the dataset went bankrupt.
- **Sharp Tree Probabilities:** Our tuned `HistGradientBoostingClassifier` assigns
  very low scores to healthy firms and concentrates risk signals in the lower-to-mid range.
- **Cost of Missing a Bankruptcy:** Missing a failing company (False Negative) is
  far costlier for lenders and auditors than reviewing a false alarm (False Positive).
- **Validated Trade-Off:** Out-of-fold calibration locked **`0.015`**, catching
  **68.2% (`30/44`)** of unseen bankruptcies while flagging only **2.8% (`37/1,320`)**
  of healthy firms.
                """
            )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">🚦 How to Read the Audit Verdict</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
- ✅ **Healthy (Class 0):** Risk score is below your threshold. Keep under standard
  periodic financial monitoring.
- 🚨 **High-Risk (Class 1):** Risk score meets or exceeds your threshold. Treat as
  an **early-warning flag** and escalate for human credit-committee review.
- 🎛️ **Realistic Mode (Stress Testing):** In real balance sheets, debt and profitability
  ratios move together. Keeping **Sync Correlated Ratios** ON reflects realistic financial
  shocks across linked metrics; turning it OFF tests isolated single-ratio sensitivity.
                """
            )


# =========================================================================
# SECTION 5: MODEL SPECIFICATIONS & HONEST DISCLAIMER
# =========================================================================
else:
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("5-Fold CV PR-AUC", f"{meta['cv_pr_auc']:.4f}", "GridSearchCV", "blue")
    with s2:
        render_kpi_card("Test PR-AUC", f"{meta['test_pr_auc']:.4f}", "Primary Metric", "green")
    with s3:
        render_kpi_card("Test ROC-AUC", f"{meta['test_roc_auc']:.4f}", "Ranking Power", "green")
    with s4:
        render_kpi_card("Test Recall @0.015", "68.2%", "30 / 44 Caught", "amber")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    spec_l, spec_r = st.columns(2, gap="medium")
    with spec_l:
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">🔬 Production Pipeline Architecture</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
- **End-to-End Pipeline:** `FinancialFeatureEngineer` (6 domain ratios + signed `log1p`, `drop_high_corr=False`) → `StandardScaler` → `HistGradientBoostingClassifier`
- **Leakage Prevention:** All scaling, log-transform column selection, feature engineering, model tuning, and threshold calibration were performed strictly on the 80% training split (`X_train`).
- **Tuned Hyperparameters:** `learning_rate=0.1`, `max_iter=200`, `max_depth=7`, `min_samples_leaf=15`, `l2_regularization=0.0`, `class_weight='balanced'`
- **Locked Decision Threshold:** `{DEFAULT_THRESHOLD:.3f}` (selected via 5-fold out-of-fold CV on `X_train`)
- **Held-Out Test Confusion Matrix:** `TN = 1,283` | `FP = 37` | `FN = 14` | `TP = 30` (`Precision = 44.8%`, `Recall = 68.2%`, `F1 = 0.5405`)
                """
            )

    with spec_r:
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">⚠️ Honest Limitations & Disclaimer</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
- **Risk Score vs. Calibrated Probability:** Because `class_weight='balanced'` is
  enabled to counter the 3.23% bankruptcy base rate, model outputs should be treated
  as relative distress scores rather than raw actuarial probabilities.
- **Static Accounting Blind Spots:** False-negative error analysis shows that firms
  with modest historical leverage can still fail due to fraud, liquidity freezes,
  macroeconomic shocks, or off-balance-sheet liabilities.
- **Geographic & Temporal Scope:** Trained on Taiwan Stock Exchange filings
  (1999–2009). Deploying to other markets or modern economic cycles requires
  retraining and threshold recalibration.
- **Decision-Support Only:** This application is an early-warning screening aid and
  must never replace professional credit underwriting or financial auditing.
                """
            )

    # Display saved notebook visual artifacts if present in /images
    chart_files = [
        ("model_comparison_cv.png", "5-Fold CV Multi-Model Benchmark"),
        ("threshold_calibration.png", "Out-of-Fold Decision Threshold Calibration"),
        ("feature_importances.png", "Top 10 Financial Drivers (Permutation Importance)"),
    ]
    existing_charts = [(IMG_DIR / f, title) for f, title in chart_files if (IMG_DIR / f).exists()]
    if existing_charts:
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<div class="cc-section-title">📊 Verified Evaluation Artifacts (from Notebook)</div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(len(existing_charts))
            for col, (path, title) in zip(cols, existing_charts):
                with col:
                    st.image(str(path), caption=title, use_container_width=True)