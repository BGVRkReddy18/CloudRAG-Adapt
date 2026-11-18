"""
🎯 Quality vs. Resource Trade-off — CloudRAG-Adapt Dashboard
Pareto-optimal analysis of quality metrics against resource consumption.
"""

import sys
from pathlib import Path

import numpy as np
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
    page_title="Pareto Analysis — CloudRAG-Adapt",
    page_icon="🎯",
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
    "B1-Fixed-Heavy": "#E53935",
    "B2-Fixed-Medium": "#FB8C00",
    "B3-Fixed-Light": "#1E88E5",
    "B4-Direct": "#43A047",
    "P1-Adaptive": "#8E24AA",
    "P2-Oracle": "#FFD600",
    "A1-Random": "#9E9E9E",
}

QUALITY_OPTIONS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
}

RESOURCE_OPTIONS = {
    "wall_time_seconds": "Wall Time (s)",
    "cpu_time_seconds": "CPU Time (s)",
    "memory_peak_mb": "Peak Memory (MB)",
}

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
st.title("🎯 Quality vs. Resource Trade-off")
st.markdown(
    "Explore the **Pareto frontier** to identify experiment configurations that "
    "offer the best trade-off between quality and resource consumption."
)

experiments = load_experiment_results()

if not experiments:
    st.error("No experiment data found.")
    st.stop()

available = [e for e in EXPERIMENT_ORDER if e in experiments]

# ---------------------------------------------------------------------------
# Metric selectors
# ---------------------------------------------------------------------------
st.markdown("---")
col_y, col_x = st.columns(2)

with col_y:
    y_metric = st.selectbox(
        "📈 Quality metric (Y-axis)",
        options=list(QUALITY_OPTIONS.keys()),
        format_func=lambda k: QUALITY_OPTIONS[k],
        index=list(QUALITY_OPTIONS.keys()).index("faithfulness"),
    )

with col_x:
    x_metric = st.selectbox(
        "⏱️ Resource metric (X-axis)",
        options=list(RESOURCE_OPTIONS.keys()),
        format_func=lambda k: RESOURCE_OPTIONS[k],
        index=0,
    )

y_label = QUALITY_OPTIONS[y_metric]
x_label = RESOURCE_OPTIONS[x_metric]

# ---------------------------------------------------------------------------
# Compute per-experiment means
# ---------------------------------------------------------------------------
records: list[dict] = []
for name in available:
    df = experiments[name]
    records.append(
        {
            "experiment": name,
            "x_mean": df[x_metric].mean(),
            "y_mean": df[y_metric].mean(),
            "x_std": df[x_metric].std(),
            "y_std": df[y_metric].std(),
        }
    )

plot_df = pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Identify Pareto-optimal points
# A point is Pareto-optimal if no other point has BOTH:
#   - strictly lower resource usage (x)   AND
#   - strictly higher quality score (y)
# ---------------------------------------------------------------------------

def compute_pareto_mask(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Return boolean mask of Pareto-optimal points (minimize x, maximize y)."""
    n = len(xs)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j has lower-or-equal x AND higher-or-equal y,
            # with at least one strict inequality
            if xs[j] <= xs[i] and ys[j] >= ys[i]:
                if xs[j] < xs[i] or ys[j] > ys[i]:
                    is_pareto[i] = False
                    break
    return is_pareto


pareto_mask = compute_pareto_mask(
    plot_df["x_mean"].values, plot_df["y_mean"].values
)
plot_df["pareto"] = pareto_mask

# ---------------------------------------------------------------------------
# Build Plotly figure
# ---------------------------------------------------------------------------
fig = go.Figure()

# Non-Pareto points (circles)
non_pareto = plot_df[~plot_df["pareto"]]
if not non_pareto.empty:
    fig.add_trace(
        go.Scatter(
            x=non_pareto["x_mean"],
            y=non_pareto["y_mean"],
            error_x=dict(type="data", array=non_pareto["x_std"], visible=True),
            error_y=dict(type="data", array=non_pareto["y_std"], visible=True),
            mode="markers+text",
            marker=dict(
                size=14,
                color=[COLOR_MAP.get(e, "#888") for e in non_pareto["experiment"]],
                line=dict(width=1.5, color="white"),
            ),
            text=non_pareto["experiment"],
            textposition="top center",
            textfont=dict(size=12),
            name="Dominated",
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{x_label}: "
                "%{x:.4f}<br>"
                f"{y_label}: "
                "%{y:.4f}<extra></extra>"
            ),
        )
    )

# Pareto-optimal points (stars, larger)
pareto_pts = plot_df[plot_df["pareto"]]
if not pareto_pts.empty:
    fig.add_trace(
        go.Scatter(
            x=pareto_pts["x_mean"],
            y=pareto_pts["y_mean"],
            error_x=dict(type="data", array=pareto_pts["x_std"], visible=True),
            error_y=dict(type="data", array=pareto_pts["y_std"], visible=True),
            mode="markers+text",
            marker=dict(
                size=22,
                symbol="star",
                color=[COLOR_MAP.get(e, "#888") for e in pareto_pts["experiment"]],
                line=dict(width=2, color="white"),
            ),
            text=pareto_pts["experiment"],
            textposition="top center",
            textfont=dict(size=13, color="white"),
            name="⭐ Pareto-Optimal",
            hovertemplate=(
                "<b>%{text}</b> ⭐ Pareto-Optimal<br>"
                f"{x_label}: "
                "%{x:.4f}<br>"
                f"{y_label}: "
                "%{y:.4f}<extra></extra>"
            ),
        )
    )

# "Ideal direction" annotation arrow — point toward low-x, high-y corner
x_range = plot_df["x_mean"].max() - plot_df["x_mean"].min()
y_range = plot_df["y_mean"].max() - plot_df["y_mean"].min()

arrow_x = plot_df["x_mean"].min() - x_range * 0.08
arrow_y = plot_df["y_mean"].max() + y_range * 0.08
arrow_ax = plot_df["x_mean"].min() + x_range * 0.18
arrow_ay = plot_df["y_mean"].max() - y_range * 0.18

fig.add_annotation(
    x=arrow_x,
    y=arrow_y,
    ax=arrow_ax,
    ay=arrow_ay,
    xref="x",
    yref="y",
    axref="x",
    ayref="y",
    showarrow=True,
    arrowhead=3,
    arrowsize=1.8,
    arrowwidth=2.5,
    arrowcolor="#4FC3F7",
    text="<b>Ideal<br>Direction</b>",
    font=dict(size=13, color="#4FC3F7"),
    align="center",
)

fig.update_layout(
    xaxis_title=x_label,
    yaxis_title=y_label,
    height=600,
    template="plotly_dark",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        font=dict(size=13),
    ),
    margin=dict(t=60, b=60, l=60, r=40),
    font=dict(size=13),
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Pareto-optimal summary table
# ---------------------------------------------------------------------------
st.markdown("### ⭐ Pareto-Optimal Configurations")

pareto_names = plot_df[plot_df["pareto"]]["experiment"].tolist()

if pareto_names:
    pareto_table = plot_df[plot_df["pareto"]][
        ["experiment", "x_mean", "y_mean"]
    ].rename(
        columns={
            "experiment": "Experiment",
            "x_mean": f"{x_label} (mean)",
            "y_mean": f"{y_label} (mean)",
        }
    )
    st.dataframe(pareto_table, use_container_width=True, hide_index=True)
else:
    st.info("All points are dominated — this is unusual. Check the data.")

# ---------------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------------
st.markdown("---")
st.header("📖 Understanding Pareto Optimality")

st.markdown(
    """
A configuration is **Pareto-optimal** (shown as ⭐ stars) if no other configuration
achieves **both** better quality **and** lower resource consumption simultaneously.

**How to read the chart:**

| Direction | Meaning |
|-----------|---------|
| ← Left | Lower resource usage (better efficiency) |
| ↑ Up | Higher quality score (better effectiveness) |
| ↗ Upper-left | **Ideal** — high quality at low cost |
| ↙ Lower-right | Worst trade-off — low quality at high cost |

**Key Insights from CloudRAG-Adapt:**

- **P1-Adaptive** (the proposed system) dynamically routes queries to the most
  appropriate retrieval bundle based on predicted complexity.  It aims to sit on or
  near the Pareto frontier by avoiding unnecessarily heavy retrieval for simple
  queries while still using full retrieval for complex ones.

- **Fixed-bundle baselines** (B1–B4) each commit to a single retrieval depth
  regardless of query complexity — B1 always uses the heaviest pipeline, B4 never
  retrieves at all.

- **P2-Oracle** uses ground-truth complexity labels (unavailable in practice) to
  route queries and represents an upper bound on adaptive routing performance.

- **A1-Random** randomly assigns bundles and serves as a lower bound.

Pareto-optimal points represent the **efficient frontier**: choosing between them
requires an explicit preference about how much quality is worth how much resource
cost.  Points that are *not* on the frontier are **dominated** — there exists at
least one other configuration that is strictly better in one dimension without
being worse in the other.
"""
)
