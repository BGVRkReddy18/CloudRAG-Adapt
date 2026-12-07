# 🔀 CloudRAG-Adapt

**Query-complexity-aware retrieval for RAG: spend heavy retrieval only on questions that need it.**

🔗 **Live demo: [cloudrag-adapt.streamlit.app](https://cloudrag-adapt.streamlit.app/)**  
_(free hosting: if the app has been idle it may take about a minute to wake up)_

![Compare mode: adaptive routing vs. always-heavy on a real question](docs/demo_compare.png)
<sub>Compare mode on the live app. The classifier sent this comparison question to the Medium route,
which was 45% faster than the heavy pipeline. Medium's top passages missed one of the two players, so
the app fell back to the model's own knowledge and labelled the answer as unverified; the heavy route
found both passages and answered from sources.</sub>

Most RAG systems run the same pipeline for every question. A simple question like
*"What is the capital of Japan?"* gets the same retrieval, reranking and multi-step
reasoning as a hard multi-hop question, which wastes time and API calls.

CloudRAG-Adapt puts a small, fast classifier in front of the pipeline. It estimates how
complex a question is and sends it to one of four retrieval depths:

| Predicted complexity | Route | What happens | LLM calls |
|---|---|---|---|
| Simple | **Direct** | No retrieval; the LLM answers from its own knowledge | 1 |
| Moderate | **Light** | Top-3 passages from a FAISS index | 1 |
| Complex | **Medium** | Top-5 passages → cross-encoder reranks to best 3 | 1 |
| Multi-hop | **Heavy** | LLM splits the question into sub-questions → top-10 each → rerank to best 5 | 2 |

## What the demo shows

- **Adaptive mode:** the predicted complexity and confidence, the chosen route, the answer, the passages used, and time per step.
- **Compare mode:** the same question through adaptive routing and the always-heavy pipeline, side by side: time, LLM calls and answers.
- **Manual mode:** force any retrieval depth and see how the answer changes.
- Example questions come with the dataset's expected answer, so you can check correctness.
- **Pipeline view:** the five steps (classify → split → retrieve → rerank → generate) light up only when the route uses them, with the time for each.
- **Session history:** every question you ask, its route, time, LLM calls and whether it matched the expected answer.
- **Smart fallback:** if the retrieved passages don't contain the answer, the app asks the LLM again without
  them and clearly labels the reply *"from the model's own knowledge, not verified by sources"*. Answers that
  come from the passages get a green *grounded* label. (Research runs keep this off, so experiments stay strictly grounded.)
- **Free-tier safeguards:** cached answers for repeated questions, a per-visitor limit of 6 questions a minute,
  and friendly messages when the LLM API's rate limit is reached.

### Try these questions

| Route | Question | Expected answer |
|---|---|---|
| 🟢 Direct | who sings only love can break your heart | Neil Young |
| 🔵 Light | who sang the end of the world as we know it | R.E.M. |
| 🟡 Medium | Who is older, Ferdi Taygan or Mahesh Bhupathi? | Ferdi Taygan |
| 🔴 Heavy | Blinding Edge Pictures produced which 2000 film starring Bruce Willis? | Unbreakable |

The app has one-click buttons for these, plus 525 more HotpotQA questions whose supporting passages are all in the index.

## Architecture

![How the routes work](docs/how_it_works.png)

```mermaid
flowchart LR
    Q[User question] --> C[Complexity classifier<br/>spaCy features + logistic regression]
    C -->|Simple| D[Direct]
    C -->|Moderate| L[Light: top-3]
    C -->|Complex| M[Medium: top-5 + rerank]
    C -->|Multi-hop| H[Heavy: decompose + top-10 + rerank]
    L & M & H --> R[(FAISS index<br/>all-MiniLM-L6-v2)]
    D & L & M & H --> G[LLM<br/>Groq gpt-oss-20b or local Ollama]
    G --> F{Answer found<br/>in passages?}
    F -->|yes| A[Grounded answer + sources + timings]
    F -->|no| FB[Ask LLM without passages<br/>label as unverified] --> A
```

## Tech stack

| Part | Tool |
|---|---|
| Complexity classifier | 10 hand-crafted features (length, named entities, question word, comparison/reasoning words, clauses), spaCy, logistic regression (scikit-learn for training, NumPy at inference) |
| Embeddings & search | sentence-transformers `all-MiniLM-L6-v2`, FAISS (cosine / inner product) |
| Reranker | cross-encoder `ms-marco-MiniLM-L6-v2` |
| LLM | Groq API `openai/gpt-oss-20b` (demo) · Ollama `phi3:mini` (local research runs) |
| App & hosting | Streamlit (custom HTML/CSS components), Streamlit Community Cloud |
| Data | HotpotQA (multi-hop) and NQ-Open (single-hop); 5,000 Wikipedia passages indexed |

## Project structure

```
CloudRAG-Adapt/
├── webapp/streamlit_app.py   # the live demo (logic)
├── webapp/ui.py              # the demo's visual components (HTML/CSS)
├── run_local.sh              # one-command local setup and launch
├── app_data/                 # what the demo needs: FAISS index, passages, classifier.json, example questions
├── src/
│   ├── classifier.py         # complexity classifier (train with sklearn, run with NumPy)
│   ├── router.py             # complexity → route (adaptive, random, oracle routers)
│   ├── rag_pipeline.py       # the four retrieval depths
│   ├── llm.py                # Groq / Ollama client with clear error handling
│   ├── indexer.py            # FAISS vector store
│   ├── data_preparation.py   # dataset download, corpus, complexity labels
│   ├── evaluator.py, monitor.py, experiment_runner.py, analysis.py   # research experiments
├── main.py                   # CLI for the research pipeline
└── scripts/export_classifier.py
```

## Run locally

```bash
pip install -r webapp/requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your Groq API key
streamlit run webapp/streamlit_app.py
```

To use a local model instead of Groq: install [Ollama](https://ollama.com), run `ollama pull phi3:mini`,
and set `LLM_PROVIDER = "ollama"` in `secrets.toml`.

See [DEPLOY.md](DEPLOY.md) for the full step-by-step guide, including deployment.

## Research pipeline

The research side runs controlled experiments: four fixed-depth baselines, adaptive routing,
an oracle router and a random router, measuring answer-quality proxies, latency and CPU time.

```bash
pip install -r requirements.txt
python main.py prepare            # download NQ-Open + HotpotQA, label complexity
python main.py index              # build the FAISS index
python main.py train-classifier
python main.py run-experiments --limit 50
python main.py analyze
```

### Research status and known limitations

I'm listing these openly; fixing them is the next step of the research:

- **No exact-match/F1 metric yet.** Quality was measured with similarity-based proxies only.
- **Corpus coverage.** The 5,000-passage index holds the supporting passages for only part of the
  evaluation questions, so retrieval often had nothing useful to find. (The demo's example
  questions are chosen from the 525 HotpotQA questions that *are* fully covered.)
- **Labels follow the dataset.** Complexity labels come from heuristics and HotpotQA metadata,
  so they largely separate NQ from HotpotQA rather than measuring the cheapest route that answers correctly.
- **Train/test overlap.** The classifier was trained on all labelled queries, including the evaluation set.
- **Resource measurement** covers the Python process only; the Ollama LLM server was a separate process.

The earlier results dashboard is archived in `webapp/old_dashboard/` for reference.

## License

MIT
