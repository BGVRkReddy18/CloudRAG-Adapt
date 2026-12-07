"""
Visual components for the CloudRAG-Adapt demo.

Everything here only builds HTML/CSS and calls st.markdown, so the app logic in
streamlit_app.py stays readable. All text that comes from users, documents or
the LLM is escaped before it is placed inside HTML.
"""

import re
import string
from html import escape
from typing import Dict, List, Optional

import streamlit as st

ROUTES = {
    "direct": {"name": "Direct", "color": "#34d399", "desc": "No retrieval. The LLM answers from its own knowledge.", "k": 0},
    "light":  {"name": "Light",  "color": "#38bdf8", "desc": "Top-3 passages from the vector index.", "k": 3},
    "medium": {"name": "Medium", "color": "#fbbf24", "desc": "Top-5 passages, reranked by a cross-encoder to the best 3.", "k": 5},
    "heavy":  {"name": "Heavy",  "color": "#fb7185", "desc": "Split into sub-questions, top-10 passages each, reranked to the best 5.", "k": 10},
}
LEVELS = [("SIMPLE", "Simple", "direct"), ("MODERATE", "Moderate", "light"),
          ("COMPLEX", "Complex", "medium"), ("MULTI_HOP", "Multi-hop", "heavy")]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput input, button { font-family: 'Inter', system-ui, sans-serif !important; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }
#MainMenu, footer { visibility: hidden; }

:root { --card:#141821; --card2:#10131a; --line:#262b38; --muted:#8a93a8; --text:#e9edf5; --accent:#6d8cff; }

.hero { padding: 26px 30px; border-radius: 18px; border: 1px solid var(--line);
        background: radial-gradient(1200px 300px at 0% 0%, rgba(109,140,255,.18), transparent 60%),
                    radial-gradient(800px 260px at 100% 0%, rgba(251,113,133,.10), transparent 60%), var(--card2);
        margin-bottom: 18px; }
.hero h1 { font-size: 2.05rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 6px 0; color: var(--text); }
.hero p { color: #b5bdd0; font-size: 1.02rem; margin: 0 0 16px 0; max-width: 780px; line-height: 1.55; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { font-size: .78rem; color: #c9d1e4; padding: 5px 11px; border-radius: 999px; border: 1px solid var(--line); background: rgba(255,255,255,.03); }
.chip b { color: var(--text); }

.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 16px 18px; margin-bottom: 12px; }
.card-title { font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; color: var(--muted); margin-bottom: 10px; font-weight: 600; }

.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; min-width: 0; overflow: hidden; }
.kpi .s, .kpi .l { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi .l { font-size: .7rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }
.kpi .v { font-size: 1.3rem; font-weight: 700; color: var(--text); margin-top: 2px; }
.kpi .s { font-size: .75rem; color: var(--muted); }

.route-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: .82rem; }

.levels { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
.level { border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; background: var(--card2); }
.level.active { border-color: var(--c); box-shadow: 0 0 0 1px var(--c) inset; }
.level .name { font-weight: 600; font-size: .86rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.level .route { font-size: .72rem; color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; }
.level .route b { color: var(--text); font-family: 'JetBrains Mono', monospace; font-weight: 500; }
.bar { height: 6px; border-radius: 4px; background: #232836; overflow: hidden; }
.bar > span { display: block; height: 100%; border-radius: 4px; background: var(--c); }

.pipeline { display: flex; align-items: stretch; gap: 6px; }
.step { flex: 1; border: 1px solid var(--line); border-radius: 11px; padding: 10px 11px; background: var(--card2); min-width: 0; }
.step.on { border-color: var(--c); background: color-mix(in srgb, var(--c) 9%, var(--card2)); }
.step.off { opacity: .35; }
.step .t { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: .66rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }
.step .n { font-weight: 600; font-size: .86rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.step .s { font-family: 'JetBrains Mono', monospace; font-size: .76rem; color: #aebcff; margin-top: 3px; }
.arrow { align-self: center; color: #4a5166; font-size: .9rem; }

.answer { font-size: 1.06rem; line-height: 1.65; color: var(--text); }
.expected { margin-top: 12px; padding-top: 10px; border-top: 1px dashed var(--line); font-size: .86rem; color: var(--muted); display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.badge { font-size: .74rem; font-weight: 600; padding: 3px 9px; border-radius: 999px; }
.badge.ok { background: rgba(52,211,153,.12); color: #34d399; border: 1px solid rgba(52,211,153,.35); }
.fallback { margin: 0 0 12px 0; padding: 10px 12px; border-radius: 10px; font-size: .86rem; line-height: 1.5;
            color: #fcd34d; background: rgba(251,191,36,.08); border: 1px solid rgba(251,191,36,.35); }
.fallback .orig { display: block; margin-top: 4px; color: var(--muted); font-size: .8rem; }
.grounded { margin: 0 0 12px 0; font-size: .8rem; color: #34d399; }
.badge.miss { background: rgba(251,191,36,.10); color: #fbbf24; border: 1px solid rgba(251,191,36,.35); }

.subq { font-size: .88rem; color: #c9d1e4; margin: 4px 0; }
.subq code { font-family: 'JetBrains Mono', monospace; color: #aebcff; background: none; }

details.src { background: var(--card2); border: 1px solid var(--line); border-radius: 11px; padding: 10px 14px; margin-bottom: 8px; }
details.src summary { cursor: pointer; list-style: none; display: flex; justify-content: space-between; gap: 12px; align-items: center; }
details.src summary::-webkit-details-marker { display: none; }
details.src .ttl { font-weight: 600; color: var(--text); font-size: .9rem; }
details.src .sc { font-family: 'JetBrains Mono', monospace; font-size: .74rem; color: var(--muted); white-space: nowrap; }
details.src .body { margin-top: 8px; font-size: .86rem; line-height: 1.55; color: #b5bdd0; }
.minibar { width: 70px; height: 5px; border-radius: 3px; background: #232836; display: inline-block; vertical-align: middle; margin-left: 8px; overflow: hidden; }
.minibar > span { display: block; height: 100%; background: var(--accent); }

.summary { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 6px 0 16px 0; }
.summary .item { border-radius: 12px; padding: 14px 16px; border: 1px solid rgba(52,211,153,.3); background: rgba(52,211,153,.06); }
.summary .item.neutral { border-color: var(--line); background: var(--card); }
.summary .big { font-size: 1.45rem; font-weight: 800; color: var(--text); }
.summary .lab { font-size: .76rem; color: var(--muted); }

.col-head { display: flex; align-items: center; gap: 10px; margin: 4px 0 10px 0; }
.col-head h3 { margin: 0; font-size: 1.1rem; color: var(--text); }

.how { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
.how .card { border-top: 3px solid var(--c); }
.how h4 { margin: 0 0 4px 0; font-size: 1rem; color: var(--text); }
.how p { font-size: .85rem; color: #b5bdd0; margin: 0; line-height: 1.5; }
.muted { color: var(--muted); font-size: .85rem; }
.empty { text-align: center; padding: 40px 20px; color: var(--muted); border: 1px dashed var(--line); border-radius: 14px; }

@media (max-width: 900px) { .kpis, .levels, .how, .summary { grid-template-columns: repeat(2, 1fr); } .pipeline { flex-wrap: wrap; } .arrow { display: none; } }
</style>
"""


def safe(text: str) -> str:
    """Escape text for HTML, keep line breaks, and turn **bold** into <b>.
    Newlines become <br> so a blank line cannot end the HTML block early."""
    t = escape(str(text or "")).strip()
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\n{2,}", "<br><br>", t)
    return t.replace("\n", "<br>")


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def html(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def route_pill(bundle: str) -> str:
    r = ROUTES[bundle]
    return (f'<span class="route-pill" style="color:{r["color"]};border:1px solid {r["color"]}55;'
            f'background:{r["color"]}1a">{r["name"]}</span>')


# ── Header ────────────────────────────────────────────

def hero(n_passages: int, n_examples: int, llm_label: str):
    html(f"""
<div class="hero">
  <h1>🔀 CloudRAG-Adapt</h1>
  <p>Retrieval-augmented generation that adapts to the question. A lightweight classifier predicts how
  complex each question is and sends it down the cheapest pipeline that should still answer it.
  Simple questions skip retrieval; only multi-hop questions pay for the heavy path.</p>
  <div class="chips">
    <span class="chip"><b>4</b> retrieval depths</span>
    <span class="chip"><b>{n_passages:,}</b> Wikipedia passages</span>
    <span class="chip"><b>{n_examples}</b> example questions with answers</span>
    <span class="chip">LLM <b>{escape(llm_label)}</b></span>
    <span class="chip">FAISS · MiniLM · cross-encoder</span>
  </div>
</div>""")


# ── Result components ─────────────────────────────────

def kpis(res: dict, route: Optional[dict], fixed_label: Optional[str] = None):
    bundle = res["bundle"]
    if fixed_label:
        comp, comp_sub = "Not used", fixed_label
    elif route:
        comp = route["complexity"].replace("_", "-").title()
        comp_sub = f'{route["confidence"]:.0%} confidence'
    else:
        comp, comp_sub = "Manual", "route chosen by you"
    n_docs = len(res.get("docs", []))
    html(f"""
<div class="kpis">
  <div class="kpi"><div class="l">Complexity</div><div class="v">{escape(comp)}</div><div class="s">{escape(comp_sub)}</div></div>
  <div class="kpi"><div class="l">Route</div><div class="v">{route_pill(bundle)}</div><div class="s">{n_docs} passage(s) used</div></div>
  <div class="kpi"><div class="l">Total time</div><div class="v">{res["total_time"]:.2f}s</div><div class="s">{"cached result" if res.get("cached") else "this run"}</div></div>
  <div class="kpi"><div class="l">LLM calls</div><div class="v">{res["llm_calls"]}</div><div class="s">API requests made</div></div>
</div>""")


def complexity_levels(route: dict):
    probs = route.get("probabilities", {})
    cells = []
    for key, label, bundle in LEVELS:
        p = float(probs.get(key, 0.0))
        active = "active" if key == route.get("complexity") else ""
        c = ROUTES[bundle]["color"]
        cells.append(f"""
  <div class="level {active}" style="--c:{c}">
    <div class="name">{label}</div>
    <div class="route"><span>→ {ROUTES[bundle]["name"]}</span><b>{p:.0%}</b></div>
    <div class="bar"><span style="width:{max(p * 100, 2):.1f}%"></span></div>
  </div>""")
    html(f'<div class="card"><div class="card-title">Classifier output</div><div class="levels">{"".join(cells)}</div></div>')


def pipeline(res: dict, route: Optional[dict], compact: bool = False):
    b = res["bundle"]
    t = res.get("timings", {})
    c = ROUTES[b]["color"]
    k = ROUTES[b]["k"]
    steps = [
        ("1 · Classify", "Classifier" if compact else "Complexity", route is not None, (route or {}).get("routing_time_ms", 0) / 1000),
        ("2 · Split", "Sub-Qs" if compact else "Sub-questions", b == "heavy", t.get("decompose_time", 0.0)),
        ("3 · Retrieve", (f"Top-{k}" if compact else f"Top-{k} search") if k else "Search", b != "direct", t.get("retrieval_time", 0.0)),
        ("4 · Rerank", "Rerank" if compact else "Cross-encoder", b in ("medium", "heavy"), t.get("rerank_time", 0.0)),
        ("5 · Generate", ("LLM + fallback" if compact else "LLM answer + fallback") if res.get("fallback")
         else ("LLM" if compact else "LLM answer"), True, t.get("generation_time", 0.0) + t.get("fallback_time", 0.0)),
    ]
    parts = []
    for i, (title, name, on, secs) in enumerate(steps):
        cls = "on" if on else "off"
        val = f"{secs:.2f}s" if on else "skipped"
        parts.append(f'<div class="step {cls}" style="--c:{c}"><div class="t">{title}</div>'
                     f'<div class="n">{name}</div><div class="s">{val}</div></div>')
        if i < len(steps) - 1 and not compact:
            parts.append('<div class="arrow">›</div>')
    html(f'<div class="card"><div class="card-title">Pipeline for this question</div>'
         f'<div class="pipeline">{"".join(parts)}</div></div>')


def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def answer_matches(answer: str, expected: str) -> bool:
    """Lenient check: the normalised expected answer appears in the answer."""
    e, a = _norm(expected), _norm(answer)
    return bool(e) and (e in a or (e in ("yes", "no") and a.split()[:1] == [e]))


def answer_card(res: dict, expected: Optional[str]):
    exp_html = ""
    if expected:
        ok = answer_matches(res["answer"], expected)
        badge = '<span class="badge ok">✓ matches</span>' if ok else '<span class="badge miss">check manually</span>'
        exp_html = f'<div class="expected"><span>Expected answer: <b>{escape(expected)}</b></span>{badge}</div>'
    sub_html = ""
    if res.get("sub_queries"):
        items = "".join(f'<div class="subq">↳ <code>{safe(q)}</code></div>' for q in res["sub_queries"])
        sub_html = f'<div class="expected" style="display:block"><div class="card-title" style="margin-bottom:4px">Sub-questions used for retrieval</div>{items}</div>'
    if res.get("fallback"):
        note = ('<div class="fallback">⚠️ <b>From the model\'s own knowledge — not verified by sources.</b> '
                'The retrieved passages did not contain the answer, so the app asked the LLM again without them.'
                f'<span class="orig">Document-only reply was: “{safe(res.get("grounded_answer", ""))}”</span></div>')
    elif res.get("docs"):
        note = '<div class="grounded">✓ Answer grounded in the retrieved sources below</div>'
    else:
        note = ''
    html(f'<div class="card"><div class="card-title">Answer</div>{note}<div class="answer">{safe(res["answer"])}</div>{exp_html}{sub_html}</div>')


def sources(docs: List[dict]):
    if not docs:
        html('<div class="card"><div class="card-title">Sources</div><div class="muted">No retrieval on this route — the answer comes from the LLM\'s own knowledge.</div></div>')
        return
    items = []
    for i, d in enumerate(docs, 1):
        if d.get("rerank_score") is not None:
            sc = float(d["rerank_score"])
            width = max(0.0, min(1.0, (sc + 10) / 20)) * 100  # cross-encoder logits ≈ -10..10
            label = f"rerank {sc:+.2f}"
        else:
            sc = float(d.get("score") or 0.0)
            width = max(0.0, min(1.0, sc)) * 100
            label = f"similarity {sc:.2f}"
        items.append(f"""
<details class="src" {"open" if i == 1 else ""}>
  <summary><span class="ttl">{i}. {escape(d.get("title") or "Untitled")}</span>
  <span class="sc">{label}<span class="minibar"><span style="width:{width:.0f}%"></span></span></span></summary>
  <div class="body">{safe(d.get("text") or "")}</div>
</details>""")
    html(f'<div class="card"><div class="card-title">Sources given to the LLM ({len(docs)})</div>{"".join(items)}</div>')


def compare_summary(res_a: dict, res_h: dict):
    dt = res_h["total_time"] - res_a["total_time"]
    pct = (dt / res_h["total_time"] * 100) if res_h["total_time"] > 0 else 0.0
    calls = res_h["llm_calls"] - res_a["llm_calls"]
    docs = len(res_h.get("docs", [])) - len(res_a.get("docs", []))
    docs_txt = f"{docs:+d}" if docs else "same"
    cls = "" if dt > 0 else "neutral"
    time_txt = f"{dt:.2f}s faster" if dt >= 0 else f"{-dt:.2f}s slower"
    html(f"""
<div class="summary">
  <div class="item {cls}"><div class="big">{time_txt}</div><div class="lab">{f"{pct:.0f}% less time than always-heavy" if dt >= 0 else "than always-heavy on this question"}</div></div>
  <div class="item {"" if calls > 0 else "neutral"}"><div class="big">{calls} fewer</div><div class="lab">LLM calls</div></div>
  <div class="item neutral"><div class="big">{docs_txt}</div><div class="lab">{"extra passages heavy put in the prompt" if docs else "number of passages in the prompt"}</div></div>
</div>""")


def column_heading(title: str, bundle: str):
    html(f'<div class="col-head"><h3>{escape(title)}</h3>{route_pill(bundle)}</div>')


def empty_state():
    html('<div class="empty">Pick an example or type a question, then press <b>Ask</b>.<br>'
         '<span style="font-size:.82rem">Tip: try <b>Compare</b> mode on a multi-hop question to see what adaptive routing saves.</span></div>')


# ── "How it works" tab ────────────────────────────────

def how_it_works():
    cards = []
    for key, label, bundle in LEVELS:
        r = ROUTES[bundle]
        cards.append(f'<div class="card" style="--c:{r["color"]}"><div class="card-title">{label} question</div>'
                     f'<h4>{route_pill(bundle)}</h4><p style="margin-top:8px">{escape(r["desc"])}</p></div>')
    html(f'<div class="how">{"".join(cards)}</div>')
    html("""
<div class="card"><div class="card-title">The classifier</div>
<p class="muted" style="font-size:.92rem;line-height:1.6">A logistic-regression model reads ten cheap features of the question —
word and character count, number of named entities (spaCy), the question word, comparison words
(<i>compare, versus, between</i>), reasoning words (<i>why, how, explain</i>), multi-part words,
clause count, average word length and relative clauses. It runs in a few milliseconds, so routing
costs almost nothing compared with an extra LLM call.</p></div>
<div class="card"><div class="card-title">Why it matters</div>
<p class="muted" style="font-size:.92rem;line-height:1.6">In a cloud deployment every LLM call and every reranker pass costs
time and money. Running the heavy pipeline for <i>"What is the capital of Japan?"</i> wastes both.
Routing by complexity keeps the heavy path for the questions that need several facts combined.</p></div>
""")
