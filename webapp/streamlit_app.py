"""
CloudRAG-Adapt — live demo.

Ask a question. A small classifier estimates how complex it is and picks a
retrieval depth (direct / light / medium / heavy). The app shows the route,
the pipeline steps, the passages used, the answer and the time each step took.
"Compare" runs the same question through adaptive routing and the always-heavy
pipeline side by side.

Run locally from the project root:
    streamlit run webapp/streamlit_app.py
"""

import os
import sys
import time
import json
import random
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import CloudRAGConfig  # noqa: E402
from src.llm import LLMClient, LLMError, RateLimitError  # noqa: E402
import ui  # noqa: E402

APP_DATA = ROOT / "app_data"
MAX_QUESTION_CHARS = 300
MAX_QUESTIONS_PER_MINUTE = 6  # per browser session; protects the free API quota
GITHUB_URL = "https://github.com/BGVRkReddy18/CloudRAG-Adapt"

# One verified example per route: the classifier sent each of these to this
# route in the original experiments (results_final_500/P1-Adaptive.csv).
QUICK_TRY = [
    ("direct", "who sings only love can break your heart", "Neil Young"),
    ("light", "who sang the end of the world as we know it", "R.E.M."),
    ("medium", "Who is older, Ferdi Taygan or Mahesh Bhupathi?", "Ferdi Taygan"),
    ("heavy", "Blinding Edge Pictures produced which 2000 film starring Bruce Willis?", "Unbreakable"),
]
TYPE_LABEL = {"simple": "General", "comparison": "Comparison", "bridge": "Multi-step"}

st.set_page_config(page_title="CloudRAG-Adapt · Adaptive RAG demo", page_icon="🔀", layout="wide")
ui.inject_css()


# ─────────────────────────────────────────
#  Settings and secrets
# ─────────────────────────────────────────

def _setting(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets first, then environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file — fine when running locally with env vars
        pass
    return os.environ.get(name, default)


PROVIDER = _setting("LLM_PROVIDER", "groq").lower()
MODEL = _setting("LLM_MODEL", "openai/gpt-oss-20b" if PROVIDER == "groq" else "phi3:mini")
API_KEY = _setting("GROQ_API_KEY")
OLLAMA_URL = _setting("OLLAMA_BASE_URL", "http://localhost:11434")


def make_config() -> CloudRAGConfig:
    cfg = CloudRAGConfig()
    cfg.llm.provider = PROVIDER
    cfg.llm.model_name = MODEL
    cfg.llm.base_url = OLLAMA_URL
    cfg.llm.request_timeout = 60
    return cfg


# ─────────────────────────────────────────
#  Cached resources (loaded once per server)
# ─────────────────────────────────────────

@st.cache_resource(show_spinner="Loading the embedding model…")
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(CloudRAGConfig().embedding.model_name, device="cpu")


@st.cache_resource(show_spinner="Loading the vector index…")
def load_vector_store():
    from src.indexer import VectorStore
    vs = VectorStore(index_dir=str(APP_DATA))
    vs.load()
    vs._model = load_embedder()  # share one embedding model
    return vs


@st.cache_resource(show_spinner="Loading the complexity classifier…")
def load_router():
    from src.classifier import QueryComplexityClassifier
    from src.router import QueryRouter
    clf = QueryComplexityClassifier()
    clf.load_json(str(APP_DATA / "classifier.json"))
    clf._get_nlp()  # load spaCy now, not during the first question
    return QueryRouter(clf)


@st.cache_resource(show_spinner="Loading the reranker…")
def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(CloudRAGConfig().reranker.model_name, device="cpu")


class LazyReranker:
    """Loads the cross-encoder only when a medium/heavy question needs it."""

    def predict(self, pairs):
        return load_reranker().predict(pairs)


@st.cache_data(show_spinner=False)
def load_examples():
    with open(APP_DATA / "demo_questions.json", encoding="utf-8") as f:
        return json.load(f)["questions"]


@st.cache_data(show_spinner=False)
def count_passages() -> int:
    with open(APP_DATA / "metadata.json", encoding="utf-8") as f:
        return len(json.load(f))


# ─────────────────────────────────────────
#  Running a question
# ─────────────────────────────────────────

@st.cache_data(show_spinner=False, ttl=24 * 3600, max_entries=500)
def _run_bundle_cached(question: str, bundle: str, provider: str, model: str) -> dict:
    """Run one question through one bundle. Cached, so repeats cost no API calls."""
    from src.rag_pipeline import RAGPipeline
    llm = LLMClient(provider=provider, model=model, timeout=60,
                    base_url=OLLAMA_URL, api_key=API_KEY or None)
    pipeline = RAGPipeline(load_vector_store(), config=make_config(),
                           llm_client=llm, reranker=LazyReranker(), fallback_to_llm=True)
    t0 = time.perf_counter()
    res = pipeline.process_query(question, bundle)
    res["total_time"] = time.perf_counter() - t0
    res["docs"] = [{k: d.get(k) for k in ("title", "text", "score", "rerank_score")} for d in res["docs"]]
    res.pop("contexts", None)
    return res


def run_bundle(question: str, bundle: str) -> dict:
    t0 = time.perf_counter()
    res = dict(_run_bundle_cached(question, bundle, PROVIDER, MODEL))
    res["cached"] = (time.perf_counter() - t0) < 0.05 and res["total_time"] > 0.05
    return res


def allow_request() -> bool:
    """Simple per-session limit so one visitor cannot use up the free API quota."""
    now = time.time()
    recent = [t for t in st.session_state.get("req_times", []) if now - t < 60]
    if len(recent) >= MAX_QUESTIONS_PER_MINUTE:
        st.session_state["req_times"] = recent
        return False
    recent.append(now)
    st.session_state["req_times"] = recent
    return True


def memory_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return float("nan")


def log_history(question: str, mode: str, res: dict, expected, route=None, heavy=None):
    st.session_state.setdefault("history", []).insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Question": question,
        "Mode": mode,
        "Complexity": (route or {}).get("complexity", "—").replace("_", "-").title() if route else "—",
        "Route": ui.ROUTES[res["bundle"]]["name"],
        "Seconds": round(res["total_time"], 2),
        "LLM calls": res["llm_calls"],
        "Answer source": "Model knowledge" if res.get("fallback") else ("Documents" if res.get("docs") else "Model (direct)"),
        "Heavy seconds": round(heavy["total_time"], 2) if heavy else None,
        "Matches expected": (ui.answer_matches(res["answer"], expected) if expected else None),
    })


# ─────────────────────────────────────────
#  Rendering a stored result
# ─────────────────────────────────────────

def render_single(r: dict):
    res, route = r["res"], r.get("route")
    ui.kpis(res, route)
    ui.pipeline(res, route)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        ui.answer_card(res, r.get("expected"))
    with right:
        if route:
            ui.complexity_levels(route)
        else:
            ui.html(f'<div class="card"><div class="card-title">Route</div>{ui.route_pill(res["bundle"])}'
                    f'<p class="muted" style="margin-top:8px">{ui.ROUTES[res["bundle"]]["desc"]}</p></div>')
    ui.sources(res.get("docs", []))


def render_compare(r: dict):
    res_a, res_h, route = r["res"], r["heavy"], r["route"]
    if res_a["bundle"] == "heavy":
        st.info("The classifier chose the heavy route for this question, so adaptive and always-heavy are the same run.")
    else:
        ui.compare_summary(res_a, res_h)
    ui.complexity_levels(route)
    left, right = st.columns(2, gap="medium")
    for col, title, res, rt, fixed in ((left, "Adaptive", res_a, route, None),
                                       (right, "Always heavy", res_h, None, "always heavy")):
        with col:
            ui.column_heading(title, res["bundle"])
            ui.kpis(res, rt, fixed_label=fixed)
            ui.pipeline(res, rt, compact=True)
            ui.answer_card(res, r.get("expected"))
            ui.sources(res.get("docs", []))


# ─────────────────────────────────────────
#  Page
# ─────────────────────────────────────────

examples = load_examples()
expected_by_q = {e["question"]: e["answer"] for e in examples}
expected_by_q.update({q: a for _, q, a in QUICK_TRY})
type_by_q = {e["question"]: TYPE_LABEL.get(e.get("type"), "") for e in examples}

ui.hero(count_passages(), len(examples), f"{MODEL} · {PROVIDER.title()}")

if not (APP_DATA / "classifier.json").exists():
    st.error("app_data/classifier.json is missing. Run `python scripts/export_classifier.py` once (see DEPLOY.md).")
    st.stop()
if PROVIDER == "groq" and not API_KEY:
    st.error("GROQ_API_KEY is not set. Add it to `.streamlit/secrets.toml` (local) or the app's Secrets (Streamlit Cloud).")
    st.stop()

tab_ask, tab_how, tab_hist, tab_about = st.tabs(["💬  Ask", "🧭  How it works", "🕘  Session history", "ℹ️  About"])

# ── Ask ───────────────────────────────────────
with tab_ask:
    if "question" not in st.session_state:
        st.session_state["question"] = examples[5]["question"] if len(examples) > 5 else ""

    def _pick_random():
        st.session_state["question"] = random.choice(examples)["question"]

    def _quick(question: str):
        st.session_state["question"] = question
        st.session_state["mode"] = "Adaptive"

    def _pick_example():
        choice = st.session_state.get("example_choice")
        if choice and choice != "—":
            st.session_state["question"] = choice

    with st.container(border=True):
        mode = st.radio(
            "Mode", key="mode",
            options=
            ["Adaptive", "Compare with always-heavy", "Choose depth manually"],
            horizontal=True,
            help="Adaptive: the classifier picks the route. Compare: runs adaptive and the heavy pipeline side by side. "
                 "Manual: you pick the route.",
        )
        st.caption("Quick try — one question for each route:")
        qcols = st.columns(4)
        for col, (bundle, q, _) in zip(qcols, QUICK_TRY):
            col.button(f"{ {'direct': '🟢', 'light': '🔵', 'medium': '🟡', 'heavy': '🔴'}[bundle] } "
                       f"{ui.ROUTES[bundle]['name']} example", key=f"quick_{bundle}",
                       on_click=_quick, args=(q,), help=q)
        c1, c2 = st.columns([4, 1])
        with c1:
            st.selectbox("Example questions — each has a known answer from the dataset",
                         ["—"] + [e["question"] for e in examples[:80]],
                         format_func=lambda q: q if q == "—" else f"[{type_by_q.get(q, '')}]  {q}",
                         key="example_choice", on_change=_pick_example)
        with c2:
            st.write("")
            st.write("")
            st.button("🎲 Random", on_click=_pick_random, help="Load a random example question")

        manual_bundle = None
        if mode == "Choose depth manually":
            manual_bundle = st.select_slider("Retrieval depth", options=list(ui.ROUTES), value="medium",
                                             format_func=lambda b: ui.ROUTES[b]["name"])

        q_col, b_col = st.columns([5, 1])
        with q_col:
            st.text_input("Your question", key="question", max_chars=MAX_QUESTION_CHARS,
                          placeholder="e.g. Were Scott Derrickson and Ed Wood of the same nationality?")
        with b_col:
            st.write("")
            st.write("")
            ask = st.button("Ask  →", type="primary")

    if ask:
        question = (st.session_state.get("question") or "").strip()
        if not question:
            st.warning("Please type a question.")
        elif not allow_request():
            st.warning(f"Limit of {MAX_QUESTIONS_PER_MINUTE} questions per minute reached — this keeps the free API "
                       "quota available for everyone. Please wait a moment.")
        else:
            expected = expected_by_q.get(question)
            try:
                if mode == "Choose depth manually":
                    with st.spinner(f"Running the {ui.ROUTES[manual_bundle]['name'].lower()} pipeline…"):
                        res = run_bundle(question, manual_bundle)
                    st.session_state["last"] = {"kind": "single", "res": res, "route": None, "expected": expected}
                    log_history(question, "Manual", res, expected)
                else:
                    with st.spinner("Classifying the question…"):
                        route = load_router().route(question)
                    chosen = route["bundle"]
                    if mode == "Adaptive":
                        with st.spinner(f"{route['complexity'].replace('_', '-').title()} → running the "
                                        f"{ui.ROUTES[chosen]['name'].lower()} pipeline…"):
                            res = run_bundle(question, chosen)
                        st.session_state["last"] = {"kind": "single", "res": res, "route": route, "expected": expected}
                        log_history(question, "Adaptive", res, expected, route=route)
                    else:
                        with st.spinner("Running adaptive and heavy pipelines…"):
                            res_a = run_bundle(question, chosen)
                            res_h = res_a if chosen == "heavy" else run_bundle(question, "heavy")
                        st.session_state["last"] = {"kind": "compare", "res": res_a, "heavy": res_h,
                                                    "route": route, "expected": expected}
                        log_history(question, "Compare", res_a, expected, route=route, heavy=res_h)
            except RateLimitError as e:
                wait = f"about {int(e.retry_after) + 1} seconds" if e.retry_after else "a minute"
                st.warning(f"The free LLM quota is busy right now. Please try again in {wait}.")
            except LLMError as e:
                st.error(f"The LLM call failed: {e}")

    last = st.session_state.get("last")
    if not last:
        ui.empty_state()
    elif last["kind"] == "compare":
        render_compare(last)
    else:
        render_single(last)

# ── How it works ──────────────────────────────
with tab_how:
    ui.how_it_works()

# ── Session history ───────────────────────────
with tab_hist:
    hist = st.session_state.get("history", [])
    if not hist:
        ui.html('<div class="empty">Questions you ask in this session will appear here.</div>')
    else:
        df = pd.DataFrame(hist)
        n = len(df)
        routes = df["Route"].value_counts()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Questions", n)
        m2.metric("Average time", f"{df['Seconds'].mean():.2f}s")
        m3.metric("LLM calls", int(df["LLM calls"].sum()))
        checked = df["Matches expected"].dropna()
        m4.metric("Matched expected answer", f"{int(checked.sum())}/{len(checked)}" if len(checked) else "—")
        st.caption("Routes used: " + " · ".join(f"{r} {c}" for r, c in routes.items()))
        st.dataframe(
            df, hide_index=True,
            column_config={
                "Question": st.column_config.TextColumn(width="large"),
                "Seconds": st.column_config.NumberColumn(format="%.2f"),
                "Heavy seconds": st.column_config.NumberColumn(format="%.2f", help="Compare mode only"),
                "Matches expected": st.column_config.CheckboxColumn(help="Only for example questions"),
            },
        )
        if st.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()

# ── About ─────────────────────────────────────
with tab_about:
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.markdown("#### About this project")
        st.markdown(
            "CloudRAG-Adapt comes from my M.Tech research on making RAG pipelines cheaper to run in the cloud. "
            "The idea: most questions don't need the most expensive retrieval pipeline, so predict the "
            "question's complexity first and choose the retrieval depth to match."
        )
        st.markdown("#### What's honest to know")
        st.markdown(
            "- The demo uses **Groq** (`" + MODEL + "`) so it can run on free hosting; the original experiments "
            "used **phi3:mini on Ollama**.\n"
            "- The knowledge base is **5,000 Wikipedia passages** from HotpotQA. Questions on other topics may get "
            "*\"I don't have enough information\"* unless they are simple enough to answer directly.\n"
            "- Timings come from shared hosting and vary between runs; they illustrate the trade-off, they are not "
            "benchmark results.\n"
            "- The complexity labels used for training are heuristic. Improving them is the next research step "
            "(see the README)."
        )
    with b:
        st.markdown("#### Tech stack")
        st.markdown(
            "| Part | Tool |\n|---|---|\n"
            "| Classifier | spaCy features + logistic regression |\n"
            "| Embeddings | all-MiniLM-L6-v2 |\n"
            "| Vector search | FAISS |\n"
            "| Reranker | ms-marco-MiniLM-L6-v2 |\n"
            f"| LLM | {MODEL} ({PROVIDER.title()}) |\n"
            "| App | Streamlit |"
        )
        st.link_button("View code on GitHub", GITHUB_URL)

# ── Sidebar ───────────────────────────────────
with st.sidebar:
    st.markdown("### 🔀 CloudRAG-Adapt")
    st.caption("Adaptive retrieval depth for RAG")
    st.markdown("**Routes**")
    for key in ui.ROUTES:
        ui.html(f'<div style="margin:4px 0">{ui.route_pill(key)} '
                f'<span class="muted" style="font-size:.8rem">{ui.ROUTES[key]["desc"]}</span></div>')
    st.divider()
    st.caption(f"Questions per minute (this session): {len(st.session_state.get('req_times', []))}/{MAX_QUESTIONS_PER_MINUTE}")
    st.caption(f"App memory: {memory_mb():.0f} MB")
