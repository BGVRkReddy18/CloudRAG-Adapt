"""
CloudRAG-Adapt — Paper & Citation Page
Displays research abstract, contributions, methodology, citation, and links.
"""

import streamlit as st

st.set_page_config(page_title="Paper & Citation — CloudRAG-Adapt", page_icon="📄", layout="wide")

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.abstract-card {
    background: linear-gradient(145deg, #1A1C23, #232630);
    border: 1px solid #2A2D37;
    border-left: 4px solid #1E88E5;
    border-radius: 12px;
    padding: 2rem 2.2rem;
    margin: 1rem 0 2rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
}
.abstract-card p {
    color: #B0BEC5;
    font-size: 1.05rem;
    line-height: 1.85;
    margin: 0;
}
.abstract-card .highlight {
    color: #64B5F6;
    font-weight: 600;
}

.section-header {
    font-size: 1.45rem;
    font-weight: 700;
    color: #E3F2FD;
    margin: 2.2rem 0 0.8rem;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid #1E88E5;
    display: inline-block;
}

.contrib-item {
    background: linear-gradient(145deg, #1A1C23, #232630);
    border: 1px solid #2A2D37;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
}
.contrib-item .num {
    display: inline-block;
    width: 32px;
    height: 32px;
    line-height: 32px;
    text-align: center;
    border-radius: 50%;
    background: #1E88E5;
    color: #fff;
    font-weight: 700;
    font-size: 0.9rem;
    margin-right: 12px;
    vertical-align: middle;
}
.contrib-item .text {
    display: inline;
    color: #CFD8DC;
    font-size: 1rem;
    line-height: 1.6;
}
.contrib-item .label {
    color: #64B5F6;
    font-weight: 600;
}

.venue-card {
    background: linear-gradient(145deg, #1A1C23, #232630);
    border: 1px solid #2A2D37;
    border-radius: 10px;
    padding: 1rem 1.3rem;
    text-align: center;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
}
.venue-card .venue-name {
    color: #E0E0E0;
    font-weight: 600;
    font-size: 0.95rem;
}
.venue-card .venue-full {
    color: #78909C;
    font-size: 0.8rem;
    margin-top: 4px;
}

.tech-pill {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 4px 6px;
    border: 1px solid #2A2D37;
}

.routing-table-sm {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    margin: 0.8rem 0;
}
.routing-table-sm thead th {
    background: linear-gradient(135deg, #1E88E5, #1565C0);
    color: #fff;
    padding: 10px 14px;
    font-weight: 600;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.routing-table-sm tbody td {
    padding: 10px 14px;
    border-bottom: 1px solid #2A2D37;
    color: #CFD8DC;
    font-size: 0.88rem;
}
.routing-table-sm tbody tr { background: #1A1C23; }
.routing-table-sm tbody tr:hover { background: #232630; }
.routing-table-sm tbody tr:last-child td { border-bottom: none; }

.badge-sm {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 0.75rem;
    font-weight: 600;
}
.bg-green  { background: rgba(0,230,118,0.15); color: #00E676; }
.bg-blue   { background: rgba(66,165,245,0.15); color: #42A5F5; }
.bg-orange { background: rgba(255,167,38,0.15); color: #FFA726; }
.bg-red    { background: rgba(239,83,80,0.15);  color: #EF5350; }

.links-section a {
    color: #42A5F5;
    text-decoration: none;
    font-weight: 500;
}
.links-section a:hover { text-decoration: underline; }

#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Title ───────────────────────────────────────────────────────────────────
st.markdown("# 📄 Paper & Citation")
st.markdown("---")

# ── Abstract ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📝 Abstract</div>', unsafe_allow_html=True)
st.markdown("""
<div class="abstract-card">
<p>
<strong>CloudRAG-Adapt</strong> is a research framework that demonstrates how
<span class="highlight">adaptive query routing</span> in Retrieval-Augmented
Generation (RAG) pipelines can reduce cloud resource consumption while
maintaining answer quality. Instead of applying expensive heavy retrieval to
every query, a lightweight complexity classifier routes queries to the
appropriate retrieval depth — from <span class="highlight">direct LLM-only
generation</span> for simple factoid questions to full
<span class="highlight">multi-query decomposition with reranking</span> for
complex multi-hop reasoning.
</p>
<br>
<p>
Evaluated on <span class="highlight">500 queries</span> from NQ-Open and
HotpotQA across <span class="highlight">7 pipeline configurations</span>,
the adaptive approach achieves <span class="highlight">52% latency
reduction</span> and <span class="highlight">64% CPU time savings</span>
compared to fixed-heavy retrieval, with statistically significant
improvements in answer relevancy
(<em>p</em> &lt; 0.005, Cohen's <em>d</em> = 0.14). The framework provides the
first empirical study linking RAG retrieval depth routing to actual
containerized resource consumption (CPU, memory, latency), together with an
open-source benchmarking toolkit for quality–resource Pareto analysis.
</p>
</div>
""", unsafe_allow_html=True)

# ── Research Contributions ──────────────────────────────────────────────────
st.markdown('<div class="section-header">🎯 Research Contributions</div>', unsafe_allow_html=True)

contributions = [
    (
        "Adaptive Routing Framework",
        "First empirical study linking RAG retrieval depth routing to actual "
        "containerized resource consumption (CPU, memory, latency), demonstrating "
        "that query-complexity-aware routing achieves 52% latency and 64% CPU "
        "savings without degrading answer relevancy."
    ),
    (
        "Open-Source Benchmarking Toolkit",
        "A complete, reproducible benchmarking framework for quality–resource "
        "Pareto analysis in RAG systems, with 7 experiment configurations, "
        "RAGAS-style evaluation metrics, and statistical significance testing "
        "with Holm–Bonferroni correction."
    ),
    (
        "Practical Deployment Guidelines",
        "Actionable guidelines for deploying adaptive routing in cloud RAG "
        "pipelines, including classifier design decisions, bundle configuration "
        "strategies, and resource monitoring methodology for production systems."
    ),
]

for i, (label, text) in enumerate(contributions, 1):
    st.markdown(f"""
    <div class="contrib-item">
        <span class="num">{i}</span>
        <span class="text"><span class="label">{label}:</span> {text}</span>
    </div>
    """, unsafe_allow_html=True)

# ── Methodology Overview ────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔬 Methodology Overview</div>', unsafe_allow_html=True)

st.markdown("""
The CloudRAG-Adapt framework operates in three stages:

1. **Query Complexity Classification** — A lightweight logistic regression
   classifier (10 hand-crafted features, <10ms inference) assigns each incoming
   query to one of four complexity levels.

2. **Adaptive Bundle Routing** — Each complexity level maps to a retrieval
   depth bundle with increasing compute cost:
""")

st.markdown("""
<table class="routing-table-sm">
<thead>
    <tr><th>Complexity</th><th>Bundle</th><th>Retrieval</th><th>Reranker</th><th>Multi-Query</th></tr>
</thead>
<tbody>
    <tr>
        <td><span class="badge-sm bg-green">SIMPLE</span></td>
        <td>Direct</td><td>None</td><td>✗</td><td>✗</td>
    </tr>
    <tr>
        <td><span class="badge-sm bg-blue">MODERATE</span></td>
        <td>Light</td><td>Top-3</td><td>✗</td><td>✗</td>
    </tr>
    <tr>
        <td><span class="badge-sm bg-orange">COMPLEX</span></td>
        <td>Medium</td><td>Top-5</td><td>✓ → top-3</td><td>✗</td>
    </tr>
    <tr>
        <td><span class="badge-sm bg-red">MULTI_HOP</span></td>
        <td>Heavy</td><td>Top-10</td><td>✓ → top-5</td><td>✓</td>
    </tr>
</tbody>
</table>
""", unsafe_allow_html=True)

st.markdown("""
3. **Evaluation & Analysis** — Each configuration is evaluated on RAGAS-style
   quality metrics (answer relevancy, faithfulness, context precision/recall)
   and resource metrics (CPU time, memory, wall time), with paired t-tests,
   Holm–Bonferroni correction, and bootstrap 95% confidence intervals.
""")

# ── Target Venues ───────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🏛️ Target Venues</div>', unsafe_allow_html=True)

v1, v2, v3, v4 = st.columns(4, gap="medium")

venues = [
    ("IEEE CLOUD", "IEEE International Conference on Cloud Computing"),
    ("ACM/IEEE UCC", "Utility and Cloud Computing Conference"),
    ("Springer JoCCC", "Journal of Cloud Computing: Advances, Systems and Applications"),
    ("IEEE Access", "IEEE Access / MDPI AI (backup)"),
]

for col, (short, full) in zip([v1, v2, v3, v4], venues):
    with col:
        st.markdown(f"""
        <div class="venue-card">
            <div class="venue-name">{short}</div>
            <div class="venue-full">{full}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("")

# ── BibTeX Citation ─────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📋 Citation</div>', unsafe_allow_html=True)

st.markdown("If you use this work in your research, please cite:")

bibtex = """@article{cloudrag-adapt-2026,
  title   = {CloudRAG-Adapt: Query-Complexity-Aware Retrieval Depth Routing
             for Resource-Efficient Cloud-Deployed RAG Pipelines},
  author  = {Reddy, B. G. V. R. Krishna},
  year    = {2026},
  url     = {https://github.com/BGVRkReddy18/CloudRAG-Adapt},
  note    = {Open-source research framework}
}"""

st.code(bibtex, language="bibtex")

# ── Links ───────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔗 Links</div>', unsafe_allow_html=True)

l1, l2, l3 = st.columns(3)

with l1:
    st.markdown(
        "[![GitHub](https://img.shields.io/badge/GitHub-Repository-1E88E5?"
        "style=for-the-badge&logo=github)](https://github.com/BGVRkReddy18/CloudRAG-Adapt)"
    )

with l2:
    st.markdown(
        "[![License](https://img.shields.io/badge/License-MIT-00E676?"
        "style=for-the-badge)](https://github.com/BGVRkReddy18/CloudRAG-Adapt/blob/main/LICENSE)"
    )

with l3:
    st.markdown(
        "[![Python](https://img.shields.io/badge/Python-3.10+-FFA726?"
        "style=for-the-badge&logo=python&logoColor=white)](https://python.org)"
    )

st.markdown("")

# ── Tech Stack ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🛠️ Tech Stack</div>', unsafe_allow_html=True)

tech_items = [
    ("#1E88E5", "Python"),
    ("#EF5350", "Streamlit"),
    ("#00BFA5", "FAISS"),
    ("#FFA726", "Ollama"),
    ("#CE93D8", "scikit-learn"),
    ("#66BB6A", "spaCy"),
    ("#42A5F5", "Plotly"),
    ("#FF7043", "sentence-transformers"),
    ("#78909C", "pandas"),
    ("#FFCA28", "Docker"),
    ("#AB47BC", "Prometheus"),
]

pills_html = ""
for color, name in tech_items:
    pills_html += (
        f'<span class="tech-pill" style="background: {color}15; '
        f'color: {color}; border-color: {color}44;">{name}</span>'
    )

st.markdown(f'<div style="text-align:center;margin:1rem 0 2rem;">{pills_html}</div>', unsafe_allow_html=True)

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#546E7A;font-size:0.85rem;padding:1rem 0;">'
    '© 2026 B. G. V. R. Krishna Reddy — CloudRAG-Adapt. MIT License.'
    '</div>',
    unsafe_allow_html=True,
)
