"""
CloudRAG-Adapt — Home / Overview Page
Entry point for the Streamlit multi-page dashboard.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="CloudRAG-Adapt",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ─────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Hero ────────────────────────────────────────────────── */
.hero-container {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.hero-title {
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #1E88E5, #64B5F6, #00BFA5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
    letter-spacing: -1px;
}
.hero-tagline {
    font-size: 1.25rem;
    color: #90CAF9;
    font-weight: 500;
    margin-bottom: 1.2rem;
}
.hero-abstract {
    max-width: 820px;
    margin: 0 auto;
    font-size: 1.02rem;
    color: #B0BEC5;
    line-height: 1.7;
}

/* ── Metric cards ────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(145deg, #1A1C23, #232630);
    border: 1px solid #2A2D37;
    border-radius: 16px;
    padding: 1.8rem 1.2rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(30, 136, 229, 0.18);
}
.metric-value {
    font-size: 2.6rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}
.metric-label {
    font-size: 1.05rem;
    font-weight: 600;
    color: #E0E0E0;
    margin-bottom: 0.5rem;
}
.metric-detail {
    font-size: 0.82rem;
    color: #78909C;
    line-height: 1.5;
}
.green  { color: #00E676; }
.blue   { color: #42A5F5; }
.purple { color: #CE93D8; }

/* ── Section headers ─────────────────────────────────────── */
.section-header {
    font-size: 1.55rem;
    font-weight: 700;
    color: #E3F2FD;
    margin: 2.5rem 0 0.8rem;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid #1E88E5;
    display: inline-block;
}

/* ── Routing table ───────────────────────────────────────── */
.routing-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
}
.routing-table thead th {
    background: linear-gradient(135deg, #1E88E5, #1565C0);
    color: #fff;
    padding: 14px 18px;
    font-weight: 600;
    font-size: 0.92rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.routing-table tbody td {
    padding: 13px 18px;
    border-bottom: 1px solid #2A2D37;
    color: #CFD8DC;
    font-size: 0.93rem;
}
.routing-table tbody tr {
    background: #1A1C23;
    transition: background 0.15s;
}
.routing-table tbody tr:hover {
    background: #232630;
}
.routing-table tbody tr:last-child td {
    border-bottom: none;
}
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge-green  { background: rgba(0,230,118,0.15); color: #00E676; }
.badge-blue   { background: rgba(66,165,245,0.15); color: #42A5F5; }
.badge-orange { background: rgba(255,167,38,0.15); color: #FFA726; }
.badge-red    { background: rgba(239,83,80,0.15);  color: #EF5350; }
.check  { color: #00E676; }
.cross  { color: #78909C; }

/* ── Contribution cards ──────────────────────────────────── */
.contrib-card {
    background: linear-gradient(145deg, #1A1C23, #232630);
    border: 1px solid #2A2D37;
    border-radius: 14px;
    padding: 1.5rem;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    height: 100%;
}
.contrib-card h4 {
    color: #64B5F6;
    margin: 0 0 0.6rem;
    font-size: 1.05rem;
}
.contrib-card p {
    color: #B0BEC5;
    font-size: 0.93rem;
    line-height: 1.6;
    margin: 0;
}

/* ── Footer ──────────────────────────────────────────────── */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    margin-top: 3rem;
    border-top: 1px solid #2A2D37;
    color: #546E7A;
    font-size: 0.85rem;
    line-height: 1.8;
}
.footer a {
    color: #42A5F5;
    text-decoration: none;
}

/* ── Sidebar ─────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1117, #151920);
}
.sidebar-title {
    font-size: 1.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #1E88E5, #00BFA5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.1rem;
}
.sidebar-subtitle {
    font-size: 0.82rem;
    color: #78909C;
    line-height: 1.5;
    margin-bottom: 1rem;
}
.sidebar-nav-label {
    font-size: 0.78rem;
    color: #546E7A;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
    margin-top: 1.5rem;
}

/* ── Hide default Streamlit elements for cleaner look ──── */
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">🧠 CloudRAG-Adapt</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-subtitle">Query-Complexity-Aware<br>Retrieval Depth Routing</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        "[![GitHub](https://img.shields.io/badge/GitHub-Repository-1E88E5?style=for-the-badge&logo=github)]"
        "(https://github.com/BGVRkReddy18/CloudRAG-Adapt)"
    )
    st.markdown(
        '<div class="sidebar-nav-label">📂 Navigation</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Use the sidebar pages to explore **performance analysis**, "
        "**statistical tests**, **live classifier demo**, and more.",
    )

# ── Hero section ────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-title">CloudRAG-Adapt</div>
        <div class="hero-tagline">
            Query-Complexity-Aware Retrieval Depth Routing for Cost-Efficient Cloud RAG
        </div>
        <div class="hero-abstract">
            CloudRAG-Adapt introduces an adaptive retrieval-depth routing framework that
            classifies incoming queries by complexity and assigns a tailored retrieval
            bundle — from zero-retrieval direct answering to heavy multi-hop pipelines —
            eliminating wasted compute on simple queries while preserving answer quality
            for complex ones. Evaluated on 500 queries across 7 pipeline configurations,
            the system demonstrates substantial latency and resource savings with
            competitive relevancy.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("")

# ── Key metrics ─────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3, gap="large")

with col1:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value green">52%</div>
            <div class="metric-label">Latency Reduction</div>
            <div class="metric-detail">
                P1-Adaptive <b>5.27 s</b> vs B1-Fixed-Heavy <b>10.97 s</b><br>
                wall-time per query (mean)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value blue">64%</div>
            <div class="metric-label">CPU Savings</div>
            <div class="metric-detail">
                P1-Adaptive <b>0.15 s</b> vs B1-Fixed-Heavy <b>0.43 s</b><br>
                CPU time per query (mean)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value purple">20%</div>
            <div class="metric-label">Better Relevancy</div>
            <div class="metric-detail">
                P1-Adaptive <b>0.22</b> vs B1-Fixed-Heavy <b>0.18</b><br>
                answer_relevancy score (mean)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

# ── System Architecture — Plotly Sankey ─────────────────────────────────────
st.markdown('<div class="section-header">⚙️ System Architecture</div>', unsafe_allow_html=True)

# Node indices: 0=Query, 1=Classifier, 2=SIMPLE, 3=MODERATE, 4=COMPLEX, 5=MULTI_HOP,
#               6=Direct, 7=Light, 8=Medium, 9=Heavy, 10=Answer
labels = [
    "Query",        # 0
    "Classifier",   # 1
    "SIMPLE",       # 2
    "MODERATE",     # 3
    "COMPLEX",      # 4
    "MULTI_HOP",    # 5
    "Direct",       # 6
    "Light",        # 7
    "Medium",       # 8
    "Heavy",        # 9
    "Answer",       # 10
]

node_colors = [
    "#42A5F5",  # Query
    "#1E88E5",  # Classifier
    "#00E676",  # SIMPLE
    "#66BB6A",  # MODERATE
    "#FFA726",  # COMPLEX
    "#EF5350",  # MULTI_HOP
    "#00E676",  # Direct
    "#66BB6A",  # Light
    "#FFA726",  # Medium
    "#EF5350",  # Heavy
    "#CE93D8",  # Answer
]

link_colors = [
    "rgba(66,165,245,0.3)",   # Query → Classifier
    "rgba(0,230,118,0.3)",    # Classifier → SIMPLE
    "rgba(102,187,106,0.3)",  # Classifier → MODERATE
    "rgba(255,167,38,0.3)",   # Classifier → COMPLEX
    "rgba(239,83,80,0.3)",    # Classifier → MULTI_HOP
    "rgba(0,230,118,0.3)",    # SIMPLE → Direct
    "rgba(102,187,106,0.3)",  # MODERATE → Light
    "rgba(255,167,38,0.3)",   # COMPLEX → Medium
    "rgba(239,83,80,0.3)",    # MULTI_HOP → Heavy
    "rgba(0,230,118,0.25)",   # Direct → Answer
    "rgba(102,187,106,0.25)", # Light → Answer
    "rgba(255,167,38,0.25)",  # Medium → Answer
    "rgba(239,83,80,0.25)",   # Heavy → Answer
]

fig = go.Figure(go.Sankey(
    arrangement="snap",
    node=dict(
        pad=28,
        thickness=28,
        line=dict(color="#0E1117", width=1),
        label=labels,
        color=node_colors,
    ),
    link=dict(
        source=[0, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        target=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10],
        value= [4, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  1,  1],
        color=link_colors,
    ),
))

fig.update_layout(
    font=dict(size=13, color="#E0E0E0", family="Inter, sans-serif"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=400,
    margin=dict(l=30, r=30, t=20, b=20),
)

st.plotly_chart(fig, use_container_width=True)

# ── Routing Table ───────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🗺️ Routing Configuration</div>', unsafe_allow_html=True)

routing_html = """
<table class="routing-table">
<thead>
    <tr>
        <th>Complexity</th>
        <th>Bundle</th>
        <th>Retrieval</th>
        <th>Reranker</th>
        <th>Multi-Query</th>
    </tr>
</thead>
<tbody>
    <tr>
        <td><span class="badge badge-green">SIMPLE</span></td>
        <td>Direct</td>
        <td>None</td>
        <td><span class="cross">✗</span></td>
        <td><span class="cross">✗</span></td>
    </tr>
    <tr>
        <td><span class="badge badge-blue">MODERATE</span></td>
        <td>Light</td>
        <td>Top-3</td>
        <td><span class="cross">✗</span></td>
        <td><span class="cross">✗</span></td>
    </tr>
    <tr>
        <td><span class="badge badge-orange">COMPLEX</span></td>
        <td>Medium</td>
        <td>Top-5</td>
        <td><span class="check">✓</span> → top-3</td>
        <td><span class="cross">✗</span></td>
    </tr>
    <tr>
        <td><span class="badge badge-red">MULTI_HOP</span></td>
        <td>Heavy</td>
        <td>Top-10</td>
        <td><span class="check">✓</span> → top-5</td>
        <td><span class="check">✓</span></td>
    </tr>
</tbody>
</table>
"""

st.markdown(routing_html, unsafe_allow_html=True)

st.markdown("")

# ── Research Contributions ──────────────────────────────────────────────────
st.markdown('<div class="section-header">🎯 Research Contributions</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3, gap="large")

with c1:
    st.markdown(
        """
        <div class="contrib-card">
            <h4>🔀 Adaptive Routing Framework</h4>
            <p>
                A novel query-complexity classifier that routes each query to the
                minimal retrieval bundle needed, replacing one-size-fits-all
                pipelines with cost-aware, per-query decisions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="contrib-card">
            <h4>📊 Comprehensive Benchmarking</h4>
            <p>
                Rigorous evaluation across 7 pipeline configurations and 500 queries
                with RAGAS metrics, statistical significance tests, and
                per-stage latency breakdowns.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        """
        <div class="contrib-card">
            <h4>☁️ Cloud-Cost Optimization</h4>
            <p>
                Demonstrates that adaptive retrieval depth can cut CPU time by 64%
                and wall-clock latency by 52% while improving answer relevancy —
                directly reducing cloud compute costs.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown("")
st.markdown(
    """
    <div class="footer">
        <strong>CloudRAG-Adapt</strong> — Query-Complexity-Aware Retrieval Depth Routing for Cost-Efficient Cloud RAG<br>
        B. G. V. R. Krishna Reddy &nbsp;|&nbsp;
        <a href="https://github.com/BGVRkReddy18/CloudRAG-Adapt" target="_blank">GitHub Repository</a><br><br>
        <em>If you use this work, please cite:</em><br>
        <code style="color:#78909C; font-size: 0.8rem;">
            Reddy, B.G.V.R.K. (2024). CloudRAG-Adapt: Query-Complexity-Aware Retrieval Depth Routing.
        </code>
    </div>
    """,
    unsafe_allow_html=True,
)
