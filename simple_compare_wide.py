# simple_compare_wide.py
# Streamlit app (wide Excel layout) with:
# - Year filters
# - Baseline + comparison selection
# - Per-series transforms (raw / YoY / diff / zscore)
# - Lag
# - Results metrics with hover tooltips
# - Charts: regular line chart + dual-axis Plotly chart + scatter + regression summary

import io
import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.api as sm
from scipy.stats import zscore
import plotly.graph_objects as go  # <-- dual-axis chart

st.set_page_config(page_title="Simple Baseline vs Comparison (Wide Excel)", layout="wide")
st.title("Simple Baseline vs Comparison (Wide Excel)")
st.caption(
    "Pick years → pick baseline + comparison → choose transforms (raw vs YoY etc.) → "
    "correlation + regression + charts. (Wide Excel: years across columns, variables down rows.)"
)

# -----------------------------
# Helpers
# -----------------------------
def parse_wide_sheet_to_timeseries(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Wide layout:
    Row 0: Year row (e.g., 'Year', 1978, 1979, ...)
    Col 0: Variable names (e.g., 'Real Disposable...', 'Consumer Sentiment', ...)
    """
    raw = raw.dropna(how="all").dropna(axis=1, how="all")

    if raw.shape[0] < 2 or raw.shape[1] < 3:
        raise ValueError("Sheet is too small. Need a Year row + at least one variable row.")

    years = raw.iloc[0, 1:].values
    variables = raw.iloc[1:, 0].astype(str).values
    values = raw.iloc[1:, 1:].values

    df = pd.DataFrame(values.T, columns=variables)

    years_num = pd.to_numeric(pd.Series(years), errors="coerce")
    if years_num.isna().any():
        raise ValueError("Year headers must be numbers like 1978, 1979, ...")

    dates = pd.to_datetime(years_num.astype(int).astype(str), format="%Y")
    df.insert(0, "Date", dates.values)
    df = df.set_index("Date").sort_index()

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df

def apply_transform(s: pd.Series, transform: str, periods: int) -> pd.Series:
    """
    Transform a series:
    - Raw (level)
    - YoY % (pct change over 'periods')
    - YoY log (log diff over 'periods' *100)  [requires positive values]
    - Diff (change)
    - Z-score (standardize)
    """
    x = pd.to_numeric(s, errors="coerce")

    if transform == "Raw (level)":
        return x

    if transform == "YoY % growth":
        return x.pct_change(periods) * 100.0

    if transform == "YoY log growth":
        x_pos = x.where(x > 0)  # avoid log(<=0)
        return (np.log(x_pos) - np.log(x_pos.shift(periods))) * 100.0

    if transform == "Diff (change)":
        return x.diff(1)

    if transform == "Z-score":
        return pd.Series(zscore(x, nan_policy="omit"), index=x.index)

    raise ValueError("Unknown transform")

def corr_and_regress(y: pd.Series, x: pd.Series):
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    n = len(df)
    if n < 3:
        return None, None, n, "Not enough data points after filtering/transforms/lag."

    r = float(df["y"].corr(df["x"]))

    X = sm.add_constant(df["x"])
    model = sm.OLS(df["y"], X).fit()

    stats = {
        "n": int(model.nobs),
        "corr_r": r,
        "beta": float(model.params["x"]),
        "alpha": float(model.params["const"]),
        "r2": float(model.rsquared),
        "p_beta": float(model.pvalues["x"]),
    }
    return df, model, n, stats

# -----------------------------
# Upload
# -----------------------------
uploaded = st.file_uploader("Upload your Excel file (.xlsx)", type=["xlsx"])
if uploaded is None:
    st.stop()

file_bytes = uploaded.getvalue()
xls = pd.ExcelFile(io.BytesIO(file_bytes))
sheet = st.selectbox("Select sheet", xls.sheet_names)

raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet, header=None)
st.subheader("Raw preview")
st.dataframe(raw.head(8), use_container_width=True)

try:
    df = parse_wide_sheet_to_timeseries(raw)
except Exception as e:
    st.error(f"Could not parse the sheet in wide format. Error: {e}")
    st.stop()

st.subheader("Parsed preview (years down, variables across)")
st.dataframe(df.head(10), use_container_width=True)

# -----------------------------
# UI: Year filter + baseline + comparison + transforms + lag
# -----------------------------
st.markdown("---")
st.subheader("Pick years + baseline + comparison + transforms")

years_list = df.index.year.to_list()
min_year, max_year = int(min(years_list)), int(max(years_list))

cA, cB, cC = st.columns([1.2, 1, 1])

with cA:
    mode = st.radio("Year selection mode", ["All years", "Range", "Pick specific years"], horizontal=True)

with cB:
    baseline_col = st.selectbox("Baseline", df.columns)

with cC:
    comparison_col = st.selectbox("Comparison", [c for c in df.columns if c != baseline_col])

# Apply year filtering
df_filt = df.copy()

if mode == "Range":
    yr_low, yr_high = st.slider("Year range", min_year, max_year, (min_year, max_year), step=1)
    df_filt = df_filt[(df_filt.index.year >= yr_low) & (df_filt.index.year <= yr_high)]

elif mode == "Pick specific years":
    picked = st.multiselect(
        "Select years",
        list(range(min_year, max_year + 1)),
        default=list(range(min_year, max_year + 1)),
    )
    df_filt = df_filt[df_filt.index.year.isin(picked)]

st.markdown("---")
freq = st.selectbox("Data frequency (used for YoY)", ["Annual", "Quarterly", "Monthly"], index=0)
periods = {"Annual": 1, "Quarterly": 4, "Monthly": 12}[freq]

t1, t2, t3 = st.columns([1, 1, 1])

with t1:
    baseline_transform = st.selectbox(
        "Baseline transform",
        ["Raw (level)", "YoY % growth", "YoY log growth", "Diff (change)", "Z-score"],
        index=0,
    )
with t2:
    comparison_transform = st.selectbox(
        "Comparison transform",
        ["Raw (level)", "YoY % growth", "YoY log growth", "Diff (change)", "Z-score"],
        index=0,
    )
with t3:
    lag = st.selectbox(
        "Lag (shift comparison by k periods): comparison(t-k) vs baseline(t)",
        [-3, -2, -1, 0, 1, 2, 3],
        index=3,
    )

# Transform series (independently), then apply lag to comparison
y_raw = df_filt[baseline_col]
x_raw = df_filt[comparison_col]

y = apply_transform(y_raw, baseline_transform, periods)
x = apply_transform(x_raw, comparison_transform, periods).shift(lag)

# -----------------------------
# Results
# -----------------------------
st.markdown("---")
st.subheader("Results")

aligned_df, model, n, stats_or_msg = corr_and_regress(y, x)
if aligned_df is None:
    st.warning(stats_or_msg)
    st.write("Tip: YoY transforms drop the first YoY period(s). Select more years or use Raw/Diff.")
    st.stop()

stats = stats_or_msg

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric(
    "N (points)",
    stats["n"],
    help=(
        "Number of observations used AFTER filtering years, applying transforms, shifting for lag, "
        "and dropping missing values. Low N reduces statistical power."
    ),
)

m2.metric(
    "Correlation (r)",
    f"{stats['corr_r']:.3f}",
    help=(
        "Measures strength and direction of linear co-movement between baseline and comparison.\n\n"
        "• +1 = move perfectly together\n"
        "• -1 = move perfectly opposite\n"
        "• 0 = no linear relationship"
    ),
)

m3.metric(
    "Beta (slope)",
    f"{stats['beta']:.4f}",
    help=(
        "Regression slope: expected change in BASELINE for a 1-unit increase in the comparison.\n\n"
        "Example: beta = -2.5 means +1 unit in comparison is associated with -2.5 units in baseline.\n\n"
        "Note: Units depend on your transforms (raw, YoY %, diff, z-score)."
    ),
)

m4.metric(
    "R²",
    f"{stats['r2']:.3f}",
    help=(
        "Share of baseline variation explained by the comparison in a simple linear model.\n\n"
        "Example: R² = 0.10 means ~10% is explained. Low R² is common in macro time series."
    ),
)

m5.metric(
    "p-value (beta)",
    f"{stats['p_beta']:.4f}",
    help=(
        "Statistical test of whether beta is different from zero.\n\n"
        "• p < 0.05 → statistically significant\n"
        "• p < 0.10 → marginally significant\n"
        "• p ≥ 0.10 → not statistically significant"
    ),
)

# -----------------------------
# Charts
# -----------------------------
st.write("### Chart (after year filter + transforms + lag)")
chart_df = pd.DataFrame(
    {
        f"Baseline: {baseline_col} [{baseline_transform}]": aligned_df["y"],
        f"Comparison: {comparison_col} [{comparison_transform}] (lag={lag})": aligned_df["x"],
    },
    index=aligned_df.index,
)
st.line_chart(chart_df)

st.write("### Dual-axis chart (left = baseline, right = comparison)")
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=aligned_df.index,
        y=aligned_df["y"],
        name=f"Baseline: {baseline_col} [{baseline_transform}]",
        yaxis="y1",
        mode="lines",
    )
)

fig.add_trace(
    go.Scatter(
        x=aligned_df.index,
        y=aligned_df["x"],
        name=f"Comparison: {comparison_col} [{comparison_transform}] (lag={lag})",
        yaxis="y2",
        mode="lines",
    )
)

fig.update_layout(
    xaxis=dict(title="Year"),
    yaxis=dict(title=f"{baseline_col} ({baseline_transform})"),
    yaxis2=dict(
        title=f"{comparison_col} ({comparison_transform})",
        overlaying="y",
        side="right",
        showgrid=False,
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    margin=dict(l=40, r=40, t=40, b=40),
)

st.plotly_chart(fig, use_container_width=True)

st.write("### Scatter (baseline vs comparison)")
st.scatter_chart(aligned_df.rename(columns={"y": "baseline", "x": "comparison"}))

with st.expander("Regression summary"):
    st.text(model.summary().as_text())

st.write("### Data used (after filters/transforms/lag and dropping NaNs)")
st.dataframe(aligned_df, use_container_width=True)
