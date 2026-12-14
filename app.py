"""
Intelligent Log Anomaly Detector — Streamlit Dashboard
Real-time anomaly detection and visualization for server logs.

Features:
- Upload CSV logs or use demo data
- Anomaly timeline with severity coloring
- Score distribution histogram
- Flagged entries table with severity levels
- Summary statistics and key metrics
- Feature importance visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from log_generator import generate_dataset
from feature_engineering import extract_window_features, get_feature_matrix, FEATURE_COLUMNS
from train_model import train_model, predict_anomalies, save_model, load_model, classify_severity


# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Log Anomaly Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom Styling ──────────────────────────────────────────────────────────

st.markdown("""
<style>
    .stMetric > div {
        background-color: #f0f2f6;
        padding: 12px;
        border-radius: 8px;
    }
    .severity-high { color: #ff4444; font-weight: bold; }
    .severity-medium { color: #ffaa00; font-weight: bold; }
    .severity-low { color: #44aaff; font-weight: bold; }
    div[data-testid="stSidebar"] { background-color: #f8f9fb; }
</style>
""", unsafe_allow_html=True)

SEVERITY_COLORS = {
    "HIGH": "#ff4444",
    "MEDIUM": "#ffaa00",
    "LOW": "#44aaff",
    "NORMAL": "#44cc88",
}


# ─── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.title("🔍 Log Anomaly Detector")
st.sidebar.markdown("---")

data_source = st.sidebar.radio(
    "📂 Data Source",
    ["Generate Demo Data", "Upload CSV"],
    help="Use demo data to explore, or upload your own server logs"
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Model Settings")

contamination = st.sidebar.slider(
    "Contamination (expected anomaly %)",
    min_value=0.01, max_value=0.20, value=0.05, step=0.01,
    help="Expected proportion of anomalies in the data"
)

window_minutes = st.sidebar.slider(
    "Analysis Window (minutes)",
    min_value=1, max_value=15, value=5, step=1,
    help="Size of the sliding window for feature extraction"
)

n_estimators = st.sidebar.slider(
    "Number of Trees",
    min_value=50, max_value=500, value=200, step=50,
    help="More trees = more stable results, but slower training"
)


# ─── Data Loading ─────────────────────────────────────────────────────────────

@st.cache_data
def load_demo_data(hours, rate, seed):
    return generate_dataset(duration_hours=hours, base_rate=rate, seed=seed)


@st.cache_data
def run_training(_df, contam, window, n_est):
    """Train model (underscore prefix tells Streamlit not to hash df)."""
    config = {
        "n_estimators": n_est,
        "contamination": contam,
        "max_samples": "auto",
        "max_features": 1.0,
        "random_state": 42,
        "window_minutes": window,
        "slide_minutes": 1,
    }
    model, scaler, features_df, config = train_model(_df, config)
    return model, scaler, features_df, config


# ─── Main Content ─────────────────────────────────────────────────────────────

st.title("🔍 Intelligent Log Anomaly Detector")
st.markdown(
    "**Unsupervised ML-powered anomaly detection for server logs** — "
    "Feed in system logs → model learns what *normal* looks like → flags anomalous entries in real-time."
)

# Load data
logs_df = None

if data_source == "Generate Demo Data":
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Demo Data Settings")
    demo_hours = st.sidebar.slider("Log Duration (hours)", 24, 168, 72, 24)
    demo_rate = st.sidebar.slider("Logs/minute (base rate)", 10, 100, 50, 10)

    with st.spinner("Generating synthetic server logs..."):
        logs_df = load_demo_data(demo_hours, demo_rate, seed=42)

else:
    uploaded_file = st.file_uploader(
        "Upload a CSV log file",
        type=["csv"],
        help="Expected columns: timestamp, log_level, service, source_ip, message"
    )
    if uploaded_file is not None:
        logs_df = pd.read_csv(uploaded_file)
        required_cols = {"timestamp", "log_level", "service", "source_ip", "message"}
        if not required_cols.issubset(set(logs_df.columns)):
            st.error(f"❌ CSV must contain columns: {required_cols}")
            logs_df = None

if logs_df is None:
    st.info("👆 Select a data source from the sidebar to get started.")
    st.stop()


# ─── Train & Predict ─────────────────────────────────────────────────────────

with st.spinner("🌲 Training Isolation Forest model..."):
    model, scaler, features_df, config = run_training(
        logs_df, contamination, window_minutes, n_estimators
    )

# ─── Summary Metrics ──────────────────────────────────────────────────────────

st.markdown("---")
st.subheader("📊 Detection Summary")

total_windows = len(features_df)
anomaly_windows = features_df["is_predicted_anomaly"].sum()
anomaly_pct = (anomaly_windows / total_windows * 100) if total_windows > 0 else 0
high_sev = (features_df["severity"] == "HIGH").sum()
med_sev = (features_df["severity"] == "MEDIUM").sum()
low_sev = (features_df["severity"] == "LOW").sum()

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Total Log Entries", f"{len(logs_df):,}")
col2.metric("Analysis Windows", f"{total_windows:,}")
col3.metric("Anomalies Detected", f"{anomaly_windows}", delta=f"{anomaly_pct:.1f}%", delta_color="inverse")
col4.metric("🔴 High Severity", high_sev)
col5.metric("🟡 Medium Severity", med_sev)
col6.metric("🔵 Low Severity", low_sev)


# ─── Anomaly Timeline ────────────────────────────────────────────────────────

st.markdown("---")
st.subheader("📈 Anomaly Timeline")

fig_timeline = go.Figure()

# Normal points
normal_mask = features_df["severity"] == "NORMAL"
fig_timeline.add_trace(go.Scatter(
    x=features_df.loc[normal_mask, "window_start"],
    y=features_df.loc[normal_mask, "anomaly_score"],
    mode="markers",
    marker=dict(size=4, color=SEVERITY_COLORS["NORMAL"], opacity=0.4),
    name="Normal",
    hovertemplate="<b>Normal</b><br>Time: %{x}<br>Score: %{y:.4f}<extra></extra>"
))

# Anomalous points by severity
for sev in ["LOW", "MEDIUM", "HIGH"]:
    mask = features_df["severity"] == sev
    if mask.sum() > 0:
        fig_timeline.add_trace(go.Scatter(
            x=features_df.loc[mask, "window_start"],
            y=features_df.loc[mask, "anomaly_score"],
            mode="markers",
            marker=dict(
                size=8 if sev == "LOW" else 10 if sev == "MEDIUM" else 14,
                color=SEVERITY_COLORS[sev],
                symbol="diamond" if sev == "HIGH" else "circle",
                line=dict(width=1, color="white") if sev == "HIGH" else None,
            ),
            name=f"{sev} Severity",
            hovertemplate=f"<b>{sev} Severity</b><br>Time: %{{x}}<br>Score: %{{y:.4f}}<extra></extra>"
        ))

# Threshold line
fig_timeline.add_hline(y=0, line_dash="dash", line_color="gray",
                        annotation_text="Anomaly Threshold")

fig_timeline.update_layout(
    height=400,
    xaxis_title="Time",
    yaxis_title="Anomaly Score (lower = more anomalous)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=50, r=20, t=30, b=50),
    plot_bgcolor="white",
)
fig_timeline.update_xaxes(gridcolor="#eee")
fig_timeline.update_yaxes(gridcolor="#eee")

st.plotly_chart(fig_timeline, use_container_width=True)


# ─── Score Distribution & Error Rate ─────────────────────────────────────────

st.subheader("📉 Analysis Details")
tab1, tab2, tab3 = st.tabs(["Score Distribution", "Error Rate Over Time", "Feature Importance"])

with tab1:
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=features_df["anomaly_score"],
        nbinsx=50,
        marker_color=features_df["anomaly_score"].apply(
            lambda s: SEVERITY_COLORS.get(classify_severity(s), "#44cc88")
        ).tolist(),
        name="Score Distribution"
    ))
    fig_dist.add_vline(x=0, line_dash="dash", line_color="red",
                        annotation_text="Anomaly Threshold")
    fig_dist.update_layout(
        height=350,
        xaxis_title="Anomaly Score",
        yaxis_title="Window Count",
        margin=dict(l=50, r=20, t=20, b=50),
        plot_bgcolor="white",
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with tab2:
    fig_error = go.Figure()
    fig_error.add_trace(go.Scatter(
        x=features_df["window_start"],
        y=features_df["error_rate"],
        mode="lines",
        line=dict(color="#ff6666", width=1.5),
        name="Error Rate",
        fill="tozeroy",
        fillcolor="rgba(255, 102, 102, 0.1)",
    ))
    fig_error.update_layout(
        height=350,
        xaxis_title="Time",
        yaxis_title="Error Rate (per window)",
        margin=dict(l=50, r=20, t=20, b=50),
        plot_bgcolor="white",
    )
    fig_error.update_xaxes(gridcolor="#eee")
    fig_error.update_yaxes(gridcolor="#eee")
    st.plotly_chart(fig_error, use_container_width=True)

with tab3:
    # Feature importance via correlation with anomaly score
    feature_importance = features_df[FEATURE_COLUMNS + ["anomaly_score"]].corr()["anomaly_score"].drop("anomaly_score")
    feature_importance = feature_importance.abs().sort_values(ascending=True)

    fig_importance = go.Figure(go.Bar(
        x=feature_importance.values,
        y=feature_importance.index,
        orientation="h",
        marker_color="#667eea",
    ))
    fig_importance.update_layout(
        height=450,
        xaxis_title="Absolute Correlation with Anomaly Score",
        yaxis_title="Feature",
        margin=dict(l=180, r=20, t=20, b=50),
        plot_bgcolor="white",
    )
    st.plotly_chart(fig_importance, use_container_width=True)


# ─── Flagged Entries Table ────────────────────────────────────────────────────

st.markdown("---")
st.subheader("🚨 Flagged Anomalous Windows")

anomaly_df = features_df[features_df["is_predicted_anomaly"] == 1].copy()
anomaly_df = anomaly_df.sort_values("anomaly_score", ascending=True)

if len(anomaly_df) > 0:
    # Severity filter
    sev_filter = st.multiselect(
        "Filter by Severity",
        ["HIGH", "MEDIUM", "LOW"],
        default=["HIGH", "MEDIUM", "LOW"]
    )
    filtered_df = anomaly_df[anomaly_df["severity"].isin(sev_filter)]

    display_cols = [
        "window_start", "window_end", "severity", "anomaly_score",
        "log_count", "error_rate", "critical_count", "unique_ips",
        "unique_services", "message_repetition_rate"
    ]

    st.dataframe(
        filtered_df[display_cols].style.apply(
            lambda row: [
                f"background-color: {SEVERITY_COLORS.get(row['severity'], '#fff')}22"
            ] * len(row),
            axis=1
        ),
        use_container_width=True,
        height=400,
    )

    # Download flagged entries
    csv = filtered_df[display_cols].to_csv(index=False)
    st.download_button(
        "📥 Download Flagged Entries (CSV)",
        csv,
        "anomaly_report.csv",
        "text/csv",
    )
else:
    st.success("✅ No anomalies detected in the current dataset!")


# ─── Raw Log Explorer ────────────────────────────────────────────────────────

st.markdown("---")
with st.expander("🔎 Explore Raw Logs"):
    col1, col2 = st.columns(2)
    with col1:
        level_filter = st.multiselect(
            "Filter by Log Level",
            logs_df["log_level"].unique().tolist(),
            default=logs_df["log_level"].unique().tolist()
        )
    with col2:
        service_filter = st.multiselect(
            "Filter by Service",
            sorted(logs_df["service"].unique().tolist()),
            default=sorted(logs_df["service"].unique().tolist())
        )

    filtered_logs = logs_df[
        (logs_df["log_level"].isin(level_filter)) &
        (logs_df["service"].isin(service_filter))
    ]
    st.dataframe(filtered_logs.head(500), use_container_width=True, height=300)
    st.caption(f"Showing first 500 of {len(filtered_logs):,} filtered entries")


# ─── Model Info ───────────────────────────────────────────────────────────────

st.markdown("---")
with st.expander("ℹ️ About This Model"):
    st.markdown("""
    **Algorithm**: Isolation Forest (scikit-learn)

    **How it works**: Isolation Forest isolates anomalies by randomly selecting features
    and split values. Anomalies are *easier to isolate* — they require fewer splits to
    separate from the rest of the data. The model assigns a score from -1 (most anomalous)
    to +1 (most normal).

    **Features used**: The model extracts 16 features from sliding time windows over the
    raw log data, capturing temporal patterns, volume metrics, severity distributions,
    diversity indicators, and trend signals.

    **Severity classification**:
    - 🔴 **HIGH**: Anomaly score < -0.15 (strong deviation from normal)
    - 🟡 **MEDIUM**: Anomaly score between -0.15 and -0.05
    - 🔵 **LOW**: Anomaly score between -0.05 and 0 (mild deviation)
    - 🟢 **NORMAL**: Anomaly score ≥ 0

    **No labeled data needed**: This is unsupervised learning — the model learns what
    "normal" looks like purely from the data patterns, making it applicable to new
    environments without manual labeling.
    """)


# ─── Footer ──────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "Built by [Nikhil Chezian](https://github.com/NChezian) · "
    "Powered by scikit-learn Isolation Forest · "
    "Part of the AIOps Portfolio (Pair with: "
    "[AI Incident Classifier](https://github.com/NChezian/AI-Incident-Classifier))"
)
