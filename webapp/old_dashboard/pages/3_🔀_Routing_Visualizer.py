"""
Page 3 – Routing & Latency Analysis
Visualises adaptive routing decisions, latency breakdowns,
per-complexity quality, and routing agreement with the oracle.
"""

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
st.set_page_config(page_title="Routing & Latency Analysis", page_icon="🔀", layout="wide")
st.title("🔀 Routing & Latency Analysis")
st.markdown(
    "Explore how the **Adaptive (P1)** and **Oracle (P2)** strategies route "
    "queries across processing bundles, and compare latency profiles across "
    "all experiments."
)

data = load_experiment_results()
if not data:
    st.error("No experiment data loaded. Please ensure results_final_500/ contains the CSV files.")
    st.stop()

# ---------------------------------------------------------------------------
# Section 1 – Bundle Distribution
# ---------------------------------------------------------------------------
st.header("1️⃣ Bundle Distribution")
st.markdown(
    "How **P1-Adaptive** and **P2-Oracle** distribute queries across the "
    "four processing bundles."
)

BUNDLE_COLORS = {
    "direct": "#4CAF50",
    "light": "#2196F3",
    "medium": "#FF9800",
    "heavy": "#F44336",
}
BUNDLE_ORDER = ["direct", "light", "medium", "heavy"]

col1, col2 = st.columns(2)

for col, exp_name in zip([col1, col2], ["P1-Adaptive", "P2-Oracle"]):
    with col:
        if exp_name not in data:
            st.warning(f"{exp_name} data not available.")
            continue
        df = data[exp_name]
        if "bundle" not in df.columns:
            st.warning(f"'bundle' column missing in {exp_name}.")
            continue
        counts = df["bundle"].value_counts().reindex(BUNDLE_ORDER, fill_value=0)
        fig = go.Figure(
            go.Pie(
                labels=counts.index,
                values=counts.values,
                hole=0.45,
                marker=dict(colors=[BUNDLE_COLORS.get(b, "#999") for b in counts.index]),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value} queries (%{percent})<extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(text=f"{exp_name}", x=0.5),
            showlegend=True,
            margin=dict(t=50, b=20, l=20, r=20),
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Section 2 – Latency Breakdown
# ---------------------------------------------------------------------------
st.header("2️⃣ Latency Breakdown")
st.markdown(
    "Mean time (seconds) spent in each pipeline stage per experiment, "
    "stacked to show total latency."
)

STAGE_COLS = {
    "Classifier": "classifier_time",
    "Retrieval": "retrieval_time",
    "Reranking": "rerank_time",
    "Decomposition": "decompose_time",
    "Generation": "generation_time",
}
STAGE_COLORS = {
    "Classifier": "#8BC34A",
    "Retrieval": "#03A9F4",
    "Reranking": "#FF9800",
    "Decomposition": "#9C27B0",
    "Generation": "#F44336",
}

exp_order = [
    "B1-Fixed-Heavy", "B2-Fixed-Medium", "B3-Fixed-Light",
    "B4-Direct", "P1-Adaptive", "P2-Oracle", "A1-Random",
]

latency_rows = []
for exp in exp_order:
    if exp not in data:
        continue
    df = data[exp]
    for stage_label, col_name in STAGE_COLS.items():
        if col_name in df.columns:
            latency_rows.append(
                {"Experiment": exp, "Stage": stage_label, "Mean Time (s)": df[col_name].mean()}
            )

if latency_rows:
    lat_df = pd.DataFrame(latency_rows)
    fig_lat = px.bar(
        lat_df,
        x="Experiment",
        y="Mean Time (s)",
        color="Stage",
        barmode="stack",
        color_discrete_map=STAGE_COLORS,
        category_orders={"Stage": list(STAGE_COLS.keys()), "Experiment": exp_order},
    )
    fig_lat.update_layout(
        height=480,
        yaxis_title="Mean Time (seconds)",
        xaxis_title="",
        legend_title="Pipeline Stage",
        margin=dict(t=30, b=30),
    )
    st.plotly_chart(fig_lat, use_container_width=True)
else:
    st.info("Latency stage columns not found in the data.")

# ---------------------------------------------------------------------------
# Section 3 – Per-Complexity Analysis (P1-Adaptive)
# ---------------------------------------------------------------------------
st.header("3️⃣ Per-Complexity Analysis (P1-Adaptive)")
st.markdown(
    "Mean quality and resource metrics for **P1-Adaptive** grouped by the "
    "query complexity class assigned by the classifier."
)

if "P1-Adaptive" in data:
    p1 = data["P1-Adaptive"]
    if "complexity" in p1.columns:
        quality_metrics = [
            "faithfulness", "answer_relevancy", "context_precision", "context_recall",
        ]
        resource_metrics = [
            "wall_time_seconds", "cpu_time_seconds", "memory_peak_mb",
        ]
        all_metrics = quality_metrics + resource_metrics

        available_metrics = [m for m in all_metrics if m in p1.columns]
        if available_metrics:
            grouped = p1.groupby("complexity")[available_metrics].mean()
            counts = p1.groupby("complexity").size().rename("n_queries")
            summary = pd.concat([counts, grouped], axis=1).sort_values("n_queries", ascending=False)

            # Format nicely
            fmt = {m: "{:.4f}" for m in quality_metrics if m in summary.columns}
            fmt.update({m: "{:.3f}" for m in resource_metrics if m in summary.columns})

            st.dataframe(
                summary.style.format(fmt).background_gradient(
                    subset=[c for c in quality_metrics if c in summary.columns],
                    cmap="RdYlGn",
                ).background_gradient(
                    subset=[c for c in resource_metrics if c in summary.columns],
                    cmap="RdYlGn_r",
                ),
                use_container_width=True,
            )
        else:
            st.info("Quality / resource metric columns not found in P1-Adaptive.")
    else:
        st.warning("'complexity' column not found in P1-Adaptive data.")
else:
    st.warning("P1-Adaptive experiment not available.")

# ---------------------------------------------------------------------------
# Section 4 – Routing Efficiency (Adaptive vs Oracle)
# ---------------------------------------------------------------------------
st.header("4️⃣ Routing Efficiency — Adaptive vs Oracle")
st.markdown(
    "How well does the **Adaptive** classifier match the **Oracle**'s "
    "optimal routing decisions?"
)

if "P1-Adaptive" in data and "P2-Oracle" in data:
    p1 = data["P1-Adaptive"].copy()
    p2 = data["P2-Oracle"].copy()

    if "bundle" in p1.columns and "bundle" in p2.columns:
        # Align on query_id
        if "query_id" in p1.columns and "query_id" in p2.columns:
            merged = p1[["query_id", "bundle"]].merge(
                p2[["query_id", "bundle"]],
                on="query_id",
                suffixes=("_adaptive", "_oracle"),
            )
        else:
            # Fallback: align by row index
            min_len = min(len(p1), len(p2))
            merged = pd.DataFrame({
                "bundle_adaptive": p1["bundle"].values[:min_len],
                "bundle_oracle": p2["bundle"].values[:min_len],
            })

        if not merged.empty:
            # Agreement rate
            agreement = (merged["bundle_adaptive"] == merged["bundle_oracle"]).mean()

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Queries Compared", f"{len(merged):,}")
            m2.metric("Agreement Rate", f"{agreement:.1%}")
            m3.metric("Disagreements", f"{(merged['bundle_adaptive'] != merged['bundle_oracle']).sum():,}")

            # Confusion-style comparison table
            st.subheader("Routing Confusion Matrix")
            st.markdown(
                "Rows = Adaptive routing decision, Columns = Oracle routing decision. "
                "Diagonal entries indicate agreement."
            )
            confusion = pd.crosstab(
                merged["bundle_adaptive"],
                merged["bundle_oracle"],
                rownames=["Adaptive"],
                colnames=["Oracle"],
            )
            # Reindex to canonical order
            confusion = confusion.reindex(index=BUNDLE_ORDER, columns=BUNDLE_ORDER, fill_value=0)

            fig_conf = go.Figure(
                go.Heatmap(
                    z=confusion.values,
                    x=confusion.columns.tolist(),
                    y=confusion.index.tolist(),
                    colorscale="Blues",
                    text=confusion.values,
                    texttemplate="%{text}",
                    hovertemplate="Adaptive=%{y}, Oracle=%{x}: %{z} queries<extra></extra>",
                )
            )
            fig_conf.update_layout(
                xaxis_title="Oracle Bundle",
                yaxis_title="Adaptive Bundle",
                height=400,
                margin=dict(t=30, b=30),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_conf, use_container_width=True)

            # Per-bundle agreement
            st.subheader("Per-Bundle Agreement")
            per_bundle = []
            for b in BUNDLE_ORDER:
                oracle_b = merged[merged["bundle_oracle"] == b]
                if len(oracle_b) > 0:
                    match_rate = (oracle_b["bundle_adaptive"] == b).mean()
                    per_bundle.append({
                        "Bundle": b,
                        "Oracle Count": len(oracle_b),
                        "Adaptive Matches": int((oracle_b["bundle_adaptive"] == b).sum()),
                        "Match Rate": f"{match_rate:.1%}",
                    })
            if per_bundle:
                st.dataframe(pd.DataFrame(per_bundle), use_container_width=True, hide_index=True)
        else:
            st.warning("Could not align Adaptive and Oracle data for comparison.")
    else:
        st.warning("'bundle' column missing in one or both experiments.")
else:
    st.warning("Both P1-Adaptive and P2-Oracle are required for routing comparison.")
