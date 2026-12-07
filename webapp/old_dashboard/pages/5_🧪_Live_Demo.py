"""
🧪 Live Query Complexity Demo
Classify queries in real-time using the trained CloudRAG-Adapt complexity classifier.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
import numpy as np
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.data_loader import get_project_root

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Live Demo | CloudRAG-Adapt", page_icon="🧪", layout="wide")

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
.demo-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #1E88E5, #7C4DFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.demo-subtitle {
    color: #90A4AE;
    font-size: 1.05rem;
    margin-bottom: 1.5rem;
}
.complexity-badge {
    display: inline-block;
    padding: 0.6rem 1.8rem;
    border-radius: 12px;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-align: center;
}
.badge-SIMPLE { background: linear-gradient(135deg, #1B5E20, #388E3C); color: #C8E6C9; }
.badge-MODERATE { background: linear-gradient(135deg, #E65100, #FB8C00); color: #FFF3E0; }
.badge-COMPLEX { background: linear-gradient(135deg, #B71C1C, #E53935); color: #FFCDD2; }
.badge-MULTI_HOP { background: linear-gradient(135deg, #4A148C, #7B1FA2); color: #E1BEE7; }
.bundle-card {
    background: linear-gradient(135deg, #1A1C23, #252830);
    border: 1px solid #333;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-top: 0.8rem;
}
.bundle-card h4 { margin: 0 0 0.6rem 0; color: #1E88E5; }
.bundle-config { color: #B0BEC5; font-size: 0.95rem; }
.feature-table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.5rem 0;
}
.feature-table th {
    background: #1A1C23;
    color: #90CAF9;
    padding: 0.5rem 0.8rem;
    text-align: left;
    border-bottom: 2px solid #1E88E5;
}
.feature-table td {
    padding: 0.45rem 0.8rem;
    border-bottom: 1px solid #2A2D35;
    color: #CFD8DC;
}
.savings-card {
    background: linear-gradient(135deg, #0D47A1, #1565C0);
    border-radius: 12px;
    padding: 1.3rem;
    text-align: center;
    color: white;
}
.savings-value { font-size: 2rem; font-weight: 800; }
.savings-label { font-size: 0.85rem; opacity: 0.85; margin-top: 0.2rem; }
.example-btn {
    display: inline-block;
    background: #1A1C23;
    border: 1px solid #333;
    border-radius: 8px;
    padding: 0.5rem 1rem;
    margin: 0.3rem;
    color: #90CAF9;
    cursor: pointer;
    transition: all 0.2s;
}
.example-btn:hover {
    border-color: #1E88E5;
    background: #252830;
}
</style>
""", unsafe_allow_html=True)

# ── Classifier Loading ───────────────────────────────────────────────────────
@st.cache_resource
def load_classifier():
    import spacy
    path = str(Path(__file__).resolve().parent.parent.parent / "models" / "classifier.joblib")
    data = joblib.load(path)
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    return data["model"], data["scaler"], nlp


def extract_features(query, nlp):
    doc = nlp(query)
    q_lower = query.lower()
    words = query.split()
    word_count = len(words)
    char_count = len(query)
    avg_word_length = char_count / max(word_count, 1)
    entity_count = len(doc.ents)
    comparison_kws = {"compare", "difference", "vs", "versus", "between", "similar", "contrast", "unlike", "differ"}
    reasoning_kws = {"why", "how", "explain", "reason", "cause", "because", "effect", "impact", "consequence"}
    multi_part_kws = {"and", "also", "both", "additionally", "furthermore"}
    has_comparison = float(any(w in q_lower for w in comparison_kws))
    has_reasoning = float(any(w in q_lower for w in reasoning_kws))
    has_multi_part = float(any(w in q_lower.split() for w in multi_part_kws) or query.count("?") > 1)
    q_type_map = {"who": 0, "what": 1, "when": 2, "where": 3, "which": 4, "how": 5, "why": 6}
    question_type = 7.0
    for token in doc:
        qt = q_type_map.get(token.text.lower())
        if qt is not None:
            question_type = float(qt)
            break
    num_clauses = float(query.count(",") + query.count(";") + q_lower.split().count("and") + q_lower.split().count("or"))
    has_relative = float(bool(re.search(r"\b(that|which|who|whom|whose)\b.*\b(is|was|are|were|has|had|did)\b", q_lower)))
    return np.array([float(word_count), float(char_count), float(entity_count), has_comparison, has_reasoning, has_multi_part, question_type, num_clauses, avg_word_length, has_relative])


# ── Constants ────────────────────────────────────────────────────────────────
CLASS_NAMES = ["SIMPLE", "MODERATE", "COMPLEX", "MULTI_HOP"]
CLASS_COLORS = {"SIMPLE": "#4CAF50", "MODERATE": "#FF9800", "COMPLEX": "#F44336", "MULTI_HOP": "#9C27B0"}

ROUTING_MAP = {
    "SIMPLE": {"bundle": "B4-Direct", "desc": "Direct LLM — no retrieval", "retrieval": "None", "reranker": "No", "multi_query": "No"},
    "MODERATE": {"bundle": "B3-Fixed-Light", "desc": "Light retrieval — top-3 contexts", "retrieval": "Top-3", "reranker": "No", "multi_query": "No"},
    "COMPLEX": {"bundle": "B2-Fixed-Medium", "desc": "Medium retrieval — top-5 + reranker", "retrieval": "Top-5", "reranker": "Yes → top-3", "multi_query": "No"},
    "MULTI_HOP": {"bundle": "B1-Fixed-Heavy", "desc": "Heavy retrieval — multi-query + top-10 + reranker", "retrieval": "Top-10", "reranker": "Yes → top-5", "multi_query": "Yes"},
}

BUNDLE_PERF = {
    "SIMPLE": {"latency": 0.96, "cpu": 0.009},
    "MODERATE": {"latency": 3.77, "cpu": 0.025},
    "COMPLEX": {"latency": 4.24, "cpu": 0.061},
    "MULTI_HOP": {"latency": 10.97, "cpu": 0.427},
}

HEAVY_PERF = {"latency": 10.97, "cpu": 0.427}

FEATURE_NAMES = [
    "Word Count", "Character Count", "Entity Count",
    "Has Comparison", "Has Reasoning", "Has Multi-Part",
    "Question Type", "Number of Clauses", "Avg Word Length",
    "Has Relative Clause",
]

EXAMPLE_QUERIES = [
    "Who is the president of USA?",
    "What is photosynthesis?",
    "How does climate change affect coral reefs and what are the economic consequences?",
    "Which country hosted the Olympics that the athlete who won the most gold medals in 2008 was from?",
]

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="demo-title">🧪 Live Query Complexity Demo</div>', unsafe_allow_html=True)
st.markdown('<div class="demo-subtitle">Type any question to see how CloudRAG-Adapt classifies its complexity and routes it to the optimal retrieval bundle.</div>', unsafe_allow_html=True)

# ── Load Model ───────────────────────────────────────────────────────────────
model_loaded = True
try:
    model, scaler, nlp = load_classifier()
except FileNotFoundError:
    model_loaded = False
    st.error("⚠️ Classifier model not found at `models/classifier.joblib`. Please train the classifier first by running the training pipeline.")
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Error loading classifier model: {e}")

if model_loaded:
    # ── Query Input ──────────────────────────────────────────────────────
    st.markdown("### 💬 Enter Your Query")
    
    # Example query buttons
    st.markdown("**Try an example:**")
    example_cols = st.columns(len(EXAMPLE_QUERIES))
    for i, (col, eq) in enumerate(zip(example_cols, EXAMPLE_QUERIES)):
        with col:
            if st.button(eq, key=f"example_{i}", use_container_width=True):
                st.session_state["demo_query"] = eq

    query = st.text_input(
        "Type your query below:",
        value=st.session_state.get("demo_query", ""),
        placeholder="e.g., What causes earthquakes and how do they affect coastal cities?",
        label_visibility="collapsed",
    )

    if query.strip():
        st.markdown("---")

        # ── Classification ───────────────────────────────────────────────
        features = extract_features(query, nlp)
        features_scaled = scaler.transform(features.reshape(1, -1))
        probabilities = model.predict_proba(features_scaled)[0]
        predicted_idx = int(np.argmax(probabilities))
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = probabilities[predicted_idx]

        route = ROUTING_MAP[predicted_class]
        perf = BUNDLE_PERF[predicted_class]

        # ── Results: Badge + Bundle ──────────────────────────────────────
        col_badge, col_bundle = st.columns([1, 2])
        with col_badge:
            st.markdown("#### Predicted Complexity")
            st.markdown(
                f'<div class="complexity-badge badge-{predicted_class}">'
                f'{predicted_class}<br><span style="font-size:0.8rem;font-weight:400;">'
                f'{confidence:.1%} confidence</span></div>',
                unsafe_allow_html=True,
            )

        with col_bundle:
            st.markdown("#### Selected Retrieval Bundle")
            st.markdown(
                f'<div class="bundle-card">'
                f'<h4>📦 {route["bundle"]}</h4>'
                f'<div class="bundle-config">{route["desc"]}</div>'
                f'<table class="feature-table" style="margin-top:0.6rem">'
                f'<tr><td>🔍 Retrieval</td><td><b>{route["retrieval"]}</b></td></tr>'
                f'<tr><td>🏆 Reranker</td><td><b>{route["reranker"]}</b></td></tr>'
                f'<tr><td>🔀 Multi-Query</td><td><b>{route["multi_query"]}</b></td></tr>'
                f'</table></div>',
                unsafe_allow_html=True,
            )

        st.markdown("")

        # ── Probability Distribution ─────────────────────────────────────
        st.markdown("#### 📊 Class Probability Distribution")
        fig_prob = go.Figure(
            go.Bar(
                x=CLASS_NAMES,
                y=probabilities,
                marker=dict(
                    color=[CLASS_COLORS[c] for c in CLASS_NAMES],
                    line=dict(width=0),
                ),
                text=[f"{p:.1%}" for p in probabilities],
                textposition="outside",
                textfont=dict(size=14, color="#FAFAFA"),
            )
        )
        fig_prob.update_layout(
            yaxis=dict(title="Probability", range=[0, 1.1], gridcolor="#2A2D35", tickformat=".0%"),
            xaxis=dict(title=""),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#FAFAFA"),
            height=350,
            margin=dict(t=20, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_prob, use_container_width=True)

        # ── Extracted Features Table ─────────────────────────────────────
        st.markdown("#### 🔬 Extracted Features")
        feature_df = pd.DataFrame({
            "Feature": FEATURE_NAMES,
            "Value": [round(float(v), 4) for v in features],
        })
        
        feature_html = '<table class="feature-table"><tr><th>#</th><th>Feature</th><th>Value</th></tr>'
        for idx, row in feature_df.iterrows():
            feature_html += f'<tr><td>{idx+1}</td><td>{row["Feature"]}</td><td><b>{row["Value"]}</b></td></tr>'
        feature_html += '</table>'
        st.markdown(feature_html, unsafe_allow_html=True)

        st.markdown("")

        # ── Resource Savings ─────────────────────────────────────────────
        st.markdown("#### 💰 Estimated Resource Savings vs. Fixed-Heavy Baseline")

        latency_saving = ((HEAVY_PERF["latency"] - perf["latency"]) / HEAVY_PERF["latency"]) * 100
        cpu_saving = ((HEAVY_PERF["cpu"] - perf["cpu"]) / HEAVY_PERF["cpu"]) * 100

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                f'<div class="savings-card">'
                f'<div class="savings-value">{perf["latency"]:.2f}s</div>'
                f'<div class="savings-label">Bundle Latency</div></div>',
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f'<div class="savings-card">'
                f'<div class="savings-value">{HEAVY_PERF["latency"]:.2f}s</div>'
                f'<div class="savings-label">Heavy Baseline Latency</div></div>',
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                f'<div class="savings-card" style="background:linear-gradient(135deg,#1B5E20,#2E7D32);">'
                f'<div class="savings-value">{latency_saving:.0f}%</div>'
                f'<div class="savings-label">Latency Reduction</div></div>',
                unsafe_allow_html=True,
            )
        with s4:
            st.markdown(
                f'<div class="savings-card" style="background:linear-gradient(135deg,#1B5E20,#2E7D32);">'
                f'<div class="savings-value">{cpu_saving:.0f}%</div>'
                f'<div class="savings-label">CPU Time Reduction</div></div>',
                unsafe_allow_html=True,
            )

        # CPU time details
        cpu_col1, cpu_col2 = st.columns(2)
        with cpu_col1:
            st.caption(f"Bundle CPU: **{perf['cpu']:.3f}s** | Heavy Baseline CPU: **{HEAVY_PERF['cpu']:.3f}s**")

        st.markdown("")

    # ── How It Works ─────────────────────────────────────────────────────
    with st.expander("🧠 How the Classifier Works", expanded=False):
        st.markdown("""
The CloudRAG-Adapt complexity classifier uses a **supervised machine learning model** trained on 500 queries 
from NQ-Open and HotpotQA datasets. Here's how it works:

**1. Feature Extraction** (10 features):
- **Linguistic features**: word count, character count, average word length, entity count
- **Structural features**: number of clauses, presence of relative clauses
- **Semantic indicators**: comparison keywords, reasoning keywords, multi-part signals
- **Question type**: mapped from interrogative words (who/what/when/where/which/how/why)

**2. Classification**:
- Features are scaled using a StandardScaler for normalization
- A trained classifier predicts probabilities across 4 complexity classes
- The class with the highest probability determines the routing

**3. Routing Decision**:
| Complexity | Bundle | Retrieval | Reranker | Multi-Query |
|:-----------|:-------|:----------|:---------|:------------|
| SIMPLE | Direct | None | No | No |
| MODERATE | Light | Top-3 | No | No |
| COMPLEX | Medium | Top-5 | Yes → top-3 | No |
| MULTI_HOP | Heavy | Top-10 | Yes → top-5 | Yes |

This adaptive routing achieves **52% latency reduction** and **64% CPU savings** compared to 
always using the heavy retrieval pipeline.
        """)
