"""
Page 4 – Statistical Analysis
Presents parsed results from the paired t-test statistical report,
effect-size visualisations, significance heatmaps, and methodology notes.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loader import load_experiment_results, load_statistical_report

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Statistical Analysis", page_icon="📈", layout="wide")
st.title("📈 Statistical Analysis")
st.markdown(
    "Detailed statistical comparison of **P1-Adaptive** vs **B1-Fixed-Heavy** "
    "across quality and efficiency metrics."
)

report_text = load_statistical_report()
data = load_experiment_results()

if not report_text:
    st.error(
        "Statistical report not found. Please ensure "
        "`results_final_500/statistical_report.txt` exists."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Parse the statistical report
# ---------------------------------------------------------------------------

METRIC_DISPLAY = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "wall_time_seconds": "Wall Time (s)",
    "cpu_time_seconds": "CPU Time (s)",
    "memory_peak_mb": "Memory Peak (MB)",
}

QUALITY_METRICS = {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}


def parse_report(text: str) -> pd.DataFrame:
    """Parse the statistical_report.txt into a tidy DataFrame."""
    blocks = re.split(r"---\s+(\S+)\s+---", text)
    rows = []

    for i in range(1, len(blocks), 2):
        metric = blocks[i].strip()
        body = blocks[i + 1]

        def _extract(pattern, default=""):
            m = re.search(pattern, body)
            return m.group(1).strip() if m else default

        adaptive_mean = _extract(r"Adaptive mean:\s+([\d.]+)")
        heavy_mean = _extract(r"Fixed-Heavy mean:\s+([\d.]+)")
        change = _extract(r"Change:\s+([^\n]+)")
        p_raw = _extract(r"Paired t-test:.*?p=([^\n,]+)")
        holm_p = _extract(r"Holm-adjusted p:\s+([^\n]+)")
        cohens_d = _extract(r"Cohen's d:\s+([^\n]+)")
        ci = _extract(r"95% CI \(diff\):\s+(\[.*?\])")
        sig = _extract(r"Significant.*?:\s+(YES|NO)")

        rows.append({
            "Metric": METRIC_DISPLAY.get(metric, metric),
            "metric_key": metric,
            "Adaptive Mean": float(adaptive_mean) if adaptive_mean else np.nan,
            "Heavy Mean": float(heavy_mean) if heavy_mean else np.nan,
            "% Change": change,
            "p-value": p_raw,
            "Holm-adjusted p": holm_p,
            "Cohen's d": float(cohens_d) if cohens_d else np.nan,
            "95% CI": ci,
            "Significant": sig,
        })

    return pd.DataFrame(rows)


stats_df = parse_report(report_text)

if stats_df.empty:
    st.warning("Could not parse any metrics from the statistical report.")
    st.stop()

# ---------------------------------------------------------------------------
# Section 1 – Summary Table
# ---------------------------------------------------------------------------
st.header("1️⃣ Summary Table")

display_df = stats_df.drop(columns=["metric_key"]).copy()


def _sig_badge(val: str) -> str:
    if val == "YES":
        return "background-color: #c8e6c9; color: #2e7d32; font-weight: bold"
    elif val == "NO":
        return "background-color: #ffcdd2; color: #c62828; font-weight: bold"
    return ""


styled = (
    display_df.style
    .applymap(_sig_badge, subset=["Significant"])
    .format({
        "Adaptive Mean": "{:.4f}",
        "Heavy Mean": "{:.4f}",
        "Cohen's d": "{:.4f}",
    })
)
st.dataframe(styled, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Section 2 – Effect Size Visualisation
# ---------------------------------------------------------------------------
st.header("2️⃣ Effect Size Visualization")
st.markdown(
    "Cohen's *d* for each metric. Green bars indicate improvement for the "
    "Adaptive strategy; red bars indicate degradation."
)

effect_df = stats_df[["Metric", "Cohen's d", "metric_key"]].dropna(subset=["Cohen's d"]).copy()

# Determine direction: for quality metrics, positive d = improvement;
# for resource metrics, negative d = improvement (less is better).
def _direction_color(row):
    if row["metric_key"] in QUALITY_METRICS:
        return "#4CAF50" if row["Cohen's d"] >= 0 else "#F44336"
    else:
        return "#4CAF50" if row["Cohen's d"] <= 0 else "#F44336"


effect_df["Color"] = effect_df.apply(_direction_color, axis=1)

fig_effect = go.Figure(
    go.Bar(
        y=effect_df["Metric"],
        x=effect_df["Cohen's d"],
        orientation="h",
        marker_color=effect_df["Color"],
        text=effect_df["Cohen's d"].apply(lambda v: f"{v:.4f}"),
        textposition="outside",
    )
)
fig_effect.update_layout(
    xaxis_title="Cohen's d",
    yaxis_title="",
    height=400,
    margin=dict(t=30, b=30, l=10, r=40),
    yaxis=dict(autorange="reversed"),
)
# Add a vertical reference line at 0
fig_effect.add_vline(x=0, line_dash="dash", line_color="gray")
st.plotly_chart(fig_effect, use_container_width=True)

# ---------------------------------------------------------------------------
# Section 3 – Significance Heatmap
# ---------------------------------------------------------------------------
st.header("3️⃣ Significance Heatmap")
st.markdown(
    "Holm-adjusted p-values across metrics. "
    "**Green** = statistically significant (p < 0.05); "
    "**Red** = not significant."
)

heatmap_df = stats_df[["Metric", "Holm-adjusted p"]].copy()
heatmap_df["p_num"] = pd.to_numeric(heatmap_df["Holm-adjusted p"], errors="coerce")

# Create a significance indicator: 1 = significant (green), 0 = not (red)
heatmap_df["sig_flag"] = (heatmap_df["p_num"] < 0.05).astype(int)

fig_hm = go.Figure(
    go.Heatmap(
        z=[heatmap_df["sig_flag"].values],
        x=heatmap_df["Metric"].values,
        y=["Holm-adjusted p < 0.05"],
        colorscale=[[0, "#F44336"], [1, "#4CAF50"]],
        showscale=False,
        text=[[f"p={v:.2e}" for v in heatmap_df["p_num"]]],
        texttemplate="%{text}",
        hovertemplate="Metric: %{x}<br>%{text}<extra></extra>",
    )
)
fig_hm.update_layout(
    height=180,
    margin=dict(t=20, b=30, l=10, r=10),
    xaxis=dict(tickangle=-30),
)
st.plotly_chart(fig_hm, use_container_width=True)

# ---------------------------------------------------------------------------
# Section 4 – Raw Report
# ---------------------------------------------------------------------------
st.header("4️⃣ Raw Statistical Report")
st.markdown("Full contents of `statistical_report.txt`:")
st.code(report_text, language="text")

# ---------------------------------------------------------------------------
# Section 5 – Methodology
# ---------------------------------------------------------------------------
st.header("5️⃣ Methodology")
st.markdown(
    """
**Paired t-tests** compare each metric between the Adaptive (P1) and
Fixed-Heavy (B1) strategies on a per-query basis, accounting for the matched
structure of the experimental design.

**Holm-Bonferroni correction** is applied to control the family-wise error
rate when testing multiple metrics simultaneously. It is a step-down procedure
that is uniformly more powerful than the classical Bonferroni correction while
still maintaining strong control of the Type I error rate.

**Bootstrap confidence intervals** (95%) are computed by resampling the paired
differences 10,000 times and reporting the 2.5th and 97.5th percentiles,
providing a non-parametric estimate of the range within which the true mean
difference is likely to fall.

**Cohen's *d*** (paired) quantifies the effect size as the mean paired
difference divided by the standard deviation of those differences. Conventional
thresholds: |*d*| < 0.2 = negligible, 0.2–0.5 = small, 0.5–0.8 = medium,
> 0.8 = large.

| Threshold | Interpretation |
|-----------|----------------|
| |*d*| < 0.2 | Negligible |
| 0.2 ≤ |*d*| < 0.5 | Small |
| 0.5 ≤ |*d*| < 0.8 | Medium |
| |*d*| ≥ 0.8 | **Large** |
"""
)
