"""
📊 Experiment Results — CloudRAG-Adapt Dashboard
Interactive comparison of quality metrics and resource consumption across all experiments.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Data import
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loader import load_experiment_results, load_experiment_summary

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Experiment Results — CloudRAG-Adapt",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EXPERIMENT_ORDER = [
    "B1-Fixed-Heavy",
    "B2-Fixed-Medium",
    "B3-Fixed-Light",
    "B4-Direct",
    "P1-Adaptive",
    "P2-Oracle",
    "A1-Random",
]

COLOR_MAP = {
    "B1-Fixed-Heavy": "#E53935",   # red
    "B2-Fixed-Medium": "#FB8C00",  # orange
    "B3-Fixed-Light": "#1E88E5",   # blue
    "B4-Direct": "#43A047",        # green
    "P1-Adaptive": "#8E24AA",      # purple (highlight)
    "P2-Oracle": "#FFD600",        # gold
    "A1-Random": "#9E9E9E",        # gray
}

QUALITY_METRICS = [
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "faithfulness",
]

RESOURCE_METRICS = {
    "wall_time_seconds": "Wall Time (s)",
    "cpu_time_seconds": "CPU Time (s)",
    "memory_peak_mb": "Peak Memory (MB)",
}

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
st.title("📊 Experiment Results")
st.markdown(
    "Compare quality and resource metrics across all **7 experimental configurations** "
    "in the CloudRAG-Adapt evaluation suite."
)

experiments = load_experiment_results()
summary_df = load_experiment_summary()

if not experiments:
    st.error("No experiment data found. Please ensure the results_final_500/ directory exists.")
    st.stop()

# Build ordered list of available experiments
available = [e for e in EXPERIMENT_ORDER if e in experiments]

# ---------------------------------------------------------------------------
# Helper: compute mean/std for a list of metrics across experiments
# ---------------------------------------------------------------------------

def _compute_stats(metrics: list[str]) -> pd.DataFrame:
    """Return a DataFrame with experiment, metric, mean, std columns."""
    rows: list[dict] = []
    for name in available:
        df = experiments[name]
        for m in metrics:
            if m in df.columns:
                rows.append(
                    {
                        "experiment": name,
                        "metric": m,
                        "mean": df[m].mean(),
                        "std": df[m].std(),
                    }
                )
    return pd.DataFrame(rows)


# ===================================================================
# Section 1: Quality Metrics Comparison
# ===================================================================
st.markdown("---")
st.header("🏆 Quality Metrics Comparison")
st.markdown(
    "Grouped bar chart showing the **mean ± std** of each quality metric for every experiment."
)

quality_stats = _compute_stats(QUALITY_METRICS)

fig_quality = go.Figure()

for metric in QUALITY_METRICS:
    subset = quality_stats[quality_stats["metric"] == metric]
    # Ensure experiment ordering
    subset = subset.set_index("experiment").reindex(available).reset_index()
    fig_quality.add_trace(
        go.Bar(
            name=metric.replace("_", " ").title(),
            x=subset["experiment"],
            y=subset["mean"],
            error_y=dict(type="data", array=subset["std"], visible=True),
            marker_color=[COLOR_MAP.get(e, "#888") for e in subset["experiment"]],
            opacity=0.9,
            hovertemplate=(
                "<b>%{x}</b><br>"
                + metric.replace("_", " ").title()
                + ": %{y:.4f} ± %{error_y.array:.4f}<extra></extra>"
            ),
        )
    )

fig_quality.update_layout(
    barmode="group",
    xaxis_title="Experiment",
    yaxis_title="Score",
    legend_title="Metric",
    height=520,
    template="plotly_dark",
    margin=dict(t=40, b=60),
    font=dict(size=13),
)

st.plotly_chart(fig_quality, use_container_width=True)

# ===================================================================
# Section 2: Resource Consumption
# ===================================================================
st.markdown("---")
st.header("⚡ Resource Consumption")
st.markdown(
    "Per-experiment **mean ± std** of wall time, CPU time, and peak memory."
)

resource_stats = _compute_stats(list(RESOURCE_METRICS.keys()))

tab_wall, tab_cpu, tab_mem = st.tabs(
    ["🕐 Wall Time", "🖥️ CPU Time", "💾 Peak Memory"]
)

for tab, (metric_key, metric_label) in zip(
    [tab_wall, tab_cpu, tab_mem], RESOURCE_METRICS.items()
):
    with tab:
        subset = resource_stats[resource_stats["metric"] == metric_key]
        subset = subset.set_index("experiment").reindex(available).reset_index()

        fig_res = go.Figure()
        fig_res.add_trace(
            go.Bar(
                x=subset["experiment"],
                y=subset["mean"],
                error_y=dict(type="data", array=subset["std"], visible=True),
                marker_color=[COLOR_MAP.get(e, "#888") for e in subset["experiment"]],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{metric_label}: "
                    "%{y:.4f} ± %{error_y.array:.4f}<extra></extra>"
                ),
            )
        )
        fig_res.update_layout(
            xaxis_title="Experiment",
            yaxis_title=metric_label,
            height=440,
            template="plotly_dark",
            margin=dict(t=30, b=60),
            showlegend=False,
            font=dict(size=13),
        )
        st.plotly_chart(fig_res, use_container_width=True)

# ===================================================================
# Section 3: Detailed Data Table (experiment_summary.csv)
# ===================================================================
st.markdown("---")
st.header("📋 Detailed Summary Table")
st.markdown("Full experiment summary from `experiment_summary.csv`.")

if not summary_df.empty:
    # Format numeric columns for readability
    display_df = summary_df.copy()
    numeric_cols = display_df.select_dtypes(include="number").columns.tolist()
    col_config = {}
    for col in numeric_cols:
        if "mean" in col or "std" in col:
            col_config[col] = st.column_config.NumberColumn(
                col.replace("_", " ").title(),
                format="%.4f",
            )

    st.dataframe(
        display_df,
        column_config=col_config,
        use_container_width=True,
        hide_index=True,
        height=340,
    )

    # Download button for summary
    csv_summary = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Summary CSV",
        data=csv_summary,
        file_name="experiment_summary.csv",
        mime="text/csv",
    )
else:
    st.warning("experiment_summary.csv could not be loaded.")

# ===================================================================
# Section 4: Per-Query Explorer
# ===================================================================
st.markdown("---")
st.header("🔍 Per-Query Explorer")

selected_experiment = st.selectbox(
    "Select an experiment to explore",
    options=available,
    index=available.index("P1-Adaptive") if "P1-Adaptive" in available else 0,
)

if selected_experiment:
    exp_df = experiments[selected_experiment].copy()
    st.markdown(f"**{selected_experiment}** — {len(exp_df)} queries")

    # Search / filter
    col_search, col_complexity = st.columns([2, 1])
    with col_search:
        search_term = st.text_input(
            "🔎 Search queries",
            placeholder="Type to filter by query text…",
            key="query_search",
        )
    with col_complexity:
        complexities = sorted(exp_df["complexity"].dropna().unique().tolist())
        selected_complexity = st.multiselect(
            "Filter by complexity",
            options=complexities,
            default=complexities,
            key="complexity_filter",
        )

    filtered_df = exp_df.copy()
    if search_term:
        mask = filtered_df["query"].str.contains(search_term, case=False, na=False)
        filtered_df = filtered_df[mask]
    if selected_complexity:
        filtered_df = filtered_df[filtered_df["complexity"].isin(selected_complexity)]

    st.markdown(f"Showing **{len(filtered_df)}** of {len(exp_df)} queries")
    st.dataframe(filtered_df, use_container_width=True, hide_index=True, height=450)

    # Download button for per-experiment data
    csv_exp = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇️ Download {selected_experiment} CSV",
        data=csv_exp,
        file_name=f"{selected_experiment}.csv",
        mime="text/csv",
        key="download_experiment",
    )
