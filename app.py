\
from __future__ import annotations

import io
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Forecast Verification Dashboard", layout="wide")

DATA_PATH = Path("verification_history.csv")


REQUIRED_COLUMNS = {
    "valid_date",
    "model",
    "metric",
    "value",
    "lead_hours",
    "variable",
    "domain",
}


@st.cache_data(show_spinner=False)
def load_history(uploaded_file: bytes | None = None) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(io.BytesIO(uploaded_file), parse_dates=["valid_date"])
    elif DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, parse_dates=["valid_date"])
    else:
        df = demo_history()

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(sorted(missing))
        )

    df["valid_date"] = pd.to_datetime(df["valid_date"]).dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["lead_hours"] = pd.to_numeric(df["lead_hours"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["valid_date", "model", "metric", "value", "lead_hours", "variable", "domain"])
    return df.sort_values("valid_date")


def demo_history() -> pd.DataFrame:
    rng = pd.date_range("2026-01-01", periods=90, freq="D")
    rows: list[dict] = []
    for i, day in enumerate(rng):
        base_ecmwf = 0.945 + 0.01 * ((i % 15) / 15.0 - 0.3)
        base_gfs = 0.925 + 0.012 * ((i % 17) / 17.0 - 0.4)
        rows.extend(
            [
                {
                    "valid_date": day,
                    "model": "ECMWF",
                    "metric": "anomaly_correlation",
                    "value": max(0.84, min(0.985, base_ecmwf)),
                    "lead_hours": 120,
                    "variable": "z500",
                    "domain": "NH20-80N",
                },
                {
                    "valid_date": day,
                    "model": "GFS",
                    "metric": "anomaly_correlation",
                    "value": max(0.80, min(0.975, base_gfs)),
                    "lead_hours": 120,
                    "variable": "z500",
                    "domain": "NH20-80N",
                },
            ]
        )
    return pd.DataFrame(rows)


def rolling_stats(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    out = []
    for model, g in df.groupby("model", sort=True):
        g = g.sort_values("valid_date").copy()
        for window in windows:
            g[f"roll_{window}"] = g["value"].rolling(window=window, min_periods=1).mean()
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else df.copy()


def score_card(df: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby("model", sort=True):
        row = {
            "Model": model,
            "Mean": g["value"].mean(),
            "Latest": g.sort_values("valid_date")["value"].iloc[-1],
            "Best": g["value"].max(),
            "Worst": g["value"].min(),
            "N": len(g),
        }
        for threshold in thresholds:
            row[f"Pct ≥ {threshold:.2f}"] = (g["value"] >= threshold).mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        numeric_cols = [c for c in table.columns if c != "Model" and c != "N"]
        table[numeric_cols] = table[numeric_cols].round(3)
    return table


def make_timeseries_chart(
    df: pd.DataFrame, threshold: float, rolling_window: int | None
) -> alt.Chart:
    base = alt.Chart(df).encode(
        x=alt.X("valid_date:T", title="Verification date"),
        y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0.68, 1.0])),
        color=alt.Color("model:N", title="Model"),
        tooltip=[
            alt.Tooltip("valid_date:T", title="Date"),
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("value:Q", title="Score", format=".3f"),
        ],
    )

    points = base.mark_line(point=True)

    layers = [points]

    threshold_df = pd.DataFrame({"threshold": [threshold]})
    layers.append(
        alt.Chart(threshold_df).mark_rule(strokeDash=[8, 4]).encode(y="threshold:Q")
    )

    if rolling_window:
        roll_col = f"roll_{rolling_window}"
        layers.append(
            alt.Chart(df)
            .mark_line(strokeWidth=3)
            .encode(
                x="valid_date:T",
                y=alt.Y(f"{roll_col}:Q", title="Score"),
                color="model:N",
                detail="model:N",
                tooltip=[
                    alt.Tooltip("valid_date:T", title="Date"),
                    alt.Tooltip("model:N", title="Model"),
                    alt.Tooltip(f"{roll_col}:Q", title=f"{rolling_window}-day mean", format=".3f"),
                ],
            )
        )

    return alt.layer(*layers).properties(height=430)


def make_daily_spread_chart(df: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("valid_date:T", title="Verification date"),
            y=alt.Y("value:Q", title="Score"),
            color=alt.Color("model:N", title="Model"),
            xOffset="model:N",
            tooltip=[
                alt.Tooltip("valid_date:T", title="Date"),
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("value:Q", title="Score", format=".3f"),
            ],
        )
        .properties(height=280)
    )


def make_recent_table(df: pd.DataFrame) -> pd.DataFrame:
    recent = (
        df.sort_values(["valid_date", "model"], ascending=[False, True])
        .head(20)
        .copy()
    )
    recent["valid_date"] = recent["valid_date"].dt.strftime("%Y-%m-%d")
    recent["value"] = recent["value"].round(3)
    return recent[
        ["valid_date", "model", "metric", "value", "lead_hours", "variable", "domain"]
    ]


st.title("Daily Forecast Verification Dashboard")
st.caption(
    "Use this with a CSV produced by compute_verification.py, or upload your own history file."
)

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload verification_history.csv", type=["csv"])
    df = load_history(uploaded.getvalue() if uploaded else None)

    models = sorted(df["model"].dropna().unique().tolist())
    selected_models = st.multiselect("Models", models, default=models)

    metrics = sorted(df["metric"].dropna().unique().tolist())
    metric = st.selectbox("Metric", metrics, index=metrics.index("anomaly_correlation") if "anomaly_correlation" in metrics else 0)

    variables = sorted(df["variable"].dropna().unique().tolist())
    variable = st.selectbox("Variable", variables, index=variables.index("z500") if "z500" in variables else 0)

    domains = sorted(df["domain"].dropna().unique().tolist())
    domain = st.selectbox("Domain", domains, index=domains.index("NH20-80N") if "NH20-80N" in domains else 0)

    leads = sorted(df["lead_hours"].dropna().astype(int).unique().tolist())
    lead = st.selectbox("Lead hour", leads, index=leads.index(120) if 120 in leads else 0)

    min_day = df["valid_date"].min().date()
    max_day = df["valid_date"].max().date()
    date_range = st.date_input("Date range", value=(min_day, max_day), min_value=min_day, max_value=max_day)

    threshold = st.slider("Threshold line", min_value=0.70, max_value=0.99, value=0.90, step=0.01)
    rolling_window = st.selectbox("Rolling mean", [None, 7, 30, 60], format_func=lambda x: "Off" if x is None else f"{x} days")

filtered = df[
    (df["model"].isin(selected_models))
    & (df["metric"] == metric)
    & (df["variable"] == variable)
    & (df["domain"] == domain)
    & (df["lead_hours"] == lead)
].copy()

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered = filtered[
        (filtered["valid_date"] >= pd.Timestamp(start_date))
        & (filtered["valid_date"] <= pd.Timestamp(end_date))
    ]

if filtered.empty:
    st.warning("No rows match the current filters.")
    st.stop()

filtered = rolling_stats(filtered, windows=[7, 30, 60])

latest_date = filtered["valid_date"].max().strftime("%Y-%m-%d")
left, mid, right, far = st.columns(4)
left.metric("Latest verification date", latest_date)
mid.metric("Rows in filter", f"{len(filtered):,}")
right.metric("Models shown", str(filtered['model'].nunique()))
far.metric("Mean score", f"{filtered['value'].mean():.3f}")

st.subheader("Time series")
st.altair_chart(
    make_timeseries_chart(filtered, threshold=threshold, rolling_window=rolling_window),
    use_container_width=True,
)

col1, col2 = st.columns([1.3, 1.0])

with col1:
    st.subheader("Daily values")
    st.altair_chart(make_daily_spread_chart(filtered), use_container_width=True)

with col2:
    st.subheader("Model summary")
    summary = score_card(filtered, thresholds=[threshold, 0.95])
    st.dataframe(summary, use_container_width=True, hide_index=True)

st.subheader("Recent rows")
st.dataframe(make_recent_table(filtered), use_container_width=True, hide_index=True)

st.subheader("Expected CSV schema")
st.code(
    "valid_date,model,metric,value,lead_hours,variable,domain\n"
    "2026-03-28,ECMWF,anomaly_correlation,0.932,120,z500,NH20-80N",
    language="text",
)
