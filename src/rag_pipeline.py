"""
RAG Pipeline for CloudRAG-Adapt.

Implements 4 retrieval depth bundles:
  - Direct:  No retrieval, LLM-only generation
  - Light:   Top-3 retrieval, no reranking
  - Medium:  Top-5 retrieval + cross-encoder reranking (top-3)
  - Heavy:   Multi-query decomposition + top-10 retrieval + reranking (top-5)

Each bundle records per-component timing for resource analysis.
The LLM is reached through src/llm.py, so the same pipeline runs on local
Ollama (research) or the Groq API (deployed web app).
"""

import re
import time
import logging
from typing import List, Dict, Any, Optional

from src.config import get_default_config, CloudRAGConfig
from src.llm import LLMClient, client_from_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _empty_timings() -> Dict[str, float]:
    return {"classifier_time": 0.0, "retrieval_time": 0.0,
            "rerank_time": 0.0, "decompose_time": 0.0, "generation_time": 0.0,
            "fallback_time": 0.0}


_REFUSAL_PATTERNS = [
    r"\b(?:do not|don't|dont|doesn't|does not)\s+have\s+enough\s+information\b",
    r"\bnot\s+enough\s+information\b",
    r"\binsufficient\s+information\b",
    r"\b(?:documents?|context)\s+(?:do|does)\s+not\s+(?:contain|mention|provide)\b",
]


def is_refusal(answer: str) -> bool:
    """True if the grounded answer says the documents did not contain the answer."""
    a = (answer or "").lower().replace("’", "'")
    return any(re.search(p, a) for p in _REFUSAL_PATTERNS)


class RAGPipeline:
    """
    RAG pipeline with 4 retrieval depth bundles.

    Args:
        vector_store: A VectorStore (src/indexer.py) with a loaded index.
        config:       CloudRAGConfig. If None, uses default.
        llm_client:   Optional LLMClient. If None, built from config.
        reranker:     Optional preloaded sentence_transformers CrossEncoder.
        fallback_to_llm: If True, when the retrieved documents do not contain
                      the answer, ask the LLM again without documents and mark
                      the answer as unverified (used by the web app). Off by
                      default so research experiments stay strictly grounded.
    """

    def __init__(self, vector_store, config: Optional[CloudRAGConfig] = None,
                 llm_client: Optional[LLMClient] = None, reranker=None,
                 fallback_to_llm: bool = False):
        self.vector_store = vector_store
        self.config = config or get_default_config()
        self.llm = llm_client or client_from_config(self.config.llm)
        self._reranker = reranker
        self.fallback_to_llm = fallback_to_llm

    # ─────────────────────────────────────────
    #  LLM
    # ─────────────────────────────────────────

    def _call_llm(self, prompt: str) -> str:
        """Call the configured LLM. Raises src.llm.LLMError on failure."""
        return self.llm.generate(prompt)

    # ─────────────────────────────────────────
    #  Reranker (Cross-Encoder)
    # ─────────────────────────────────────────

    def _get_reranker(self):
        """Lazy-load cross-encoder reranker."""
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            model_name = self.config.reranker.model_name
            logger.info(f"Loading reranker: {model_name}")
            self._reranker = CrossEncoder(model_name)
        return self._reranker

    def _rerank(self, query: str, docs: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:
        """Rerank retrieved documents using cross-encoder scores."""
        if not docs or top_n <= 0:
            return docs

        reranker = self._get_reranker()
        scores = reranker.predict([[query, d["text"]] for d in docs])

        ranked = []
        for d, s in sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)[:top_n]:
            d = dict(d)
            d["rerank_score"] = float(s)
            ranked.append(d)
        return ranked

    # ─────────────────────────────────────────
    #  Multi-Query Decomposition
    # ─────────────────────────────────────────

    def _decompose_query(self, query: str) -> List[str]:
        """
        Break a complex query into 2-3 simpler sub-queries using the LLM.
        Falls back to the original query if decomposition gives nothing usable.
        """
        prompt = (
            "Break the following complex question into 2-3 simpler sub-questions. "
            "Output ONLY the sub-questions, one per line, with no numbering or bullets.\n\n"
            f"Question: {query}\n\n"
            "Sub-questions:"
        )
        response = self._call_llm(prompt)
        sub_queries = []
        for line in response.split("\n"):
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if line:
                sub_queries.append(line)
        return sub_queries[:3] if sub_queries else [query]

    # ─────────────────────────────────────────
    #  Prompt Formatting
    # ─────────────────────────────────────────

    def _format_rag_prompt(self, query: str, contexts: List[str]) -> str:
        """Format the RAG prompt with retrieved contexts."""
        if not contexts:
            return f"Answer the following question concisely.\n\nQuestion: {query}\n\nAnswer:"

        context_block = "\n\n".join(
            f"[Document {i+1}]: {ctx}" for i, ctx in enumerate(contexts)
        )
        return (
            "Use ONLY the following documents to answer the question. "
            "If the answer is not in the documents, say 'I don't have enough information.'\n\n"
            f"{context_block}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

    def _generate(self, query: str, docs: List[Dict[str, Any]], timings: Dict[str, float]) -> str:
        t0 = time.perf_counter()
        prompt = self._format_rag_prompt(query, [d["text"] for d in docs])
        answer = self._call_llm(prompt)
        timings["generation_time"] = time.perf_counter() - t0
        return answer

    # ─────────────────────────────────────────
    #  Retrieval Bundles
    # ─────────────────────────────────────────

    def _run_direct(self, query: str) -> Dict[str, Any]:
        """Bundle: Direct — No retrieval, LLM only."""
        timings = _empty_timings()
        answer = self._generate(query, [], timings)
        return {"answer": answer, "docs": [], "timings": timings}

    def _run_light(self, query: str) -> Dict[str, Any]:
        """Bundle: Light — Top-3 retrieval, no reranking."""
        timings = _empty_timings()
        cfg = self.config.retriever.bundles["light"]

        t0 = time.perf_counter()
        docs = self.vector_store.search(query, top_k=cfg.top_k)
        timings["retrieval_time"] = time.perf_counter() - t0

        answer = self._generate(query, docs, timings)
        return {"answer": answer, "docs": docs, "timings": timings}

    def _run_medium(self, query: str) -> Dict[str, Any]:
        """Bundle: Medium — Top-5 retrieval + reranking to top-3."""
        timings = _empty_timings()
        cfg = self.config.retriever.bundles["medium"]

        t0 = time.perf_counter()
        docs = self.vector_store.search(query, top_k=cfg.top_k)
        timings["retrieval_time"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        docs = self._rerank(query, docs, top_n=cfg.rerank_top_n)
        timings["rerank_time"] = time.perf_counter() - t0

        answer = self._generate(query, docs, timings)
        return {"answer": answer, "docs": docs, "timings": timings}

    def _run_heavy(self, query: str) -> Dict[str, Any]:
        """Bundle: Heavy — Multi-query decomposition + top-10 retrieval + reranking to top-5."""
        timings = _empty_timings()
        cfg = self.config.retriever.bundles["heavy"]

        t0 = time.perf_counter()
        sub_queries = self._decompose_query(query)
        timings["decompose_time"] = time.perf_counter() - t0

        # Retrieve for each sub-query and deduplicate
        t0 = time.perf_counter()
        all_docs, seen = [], set()
        for sq in sub_queries:
            for doc in self.vector_store.search(sq, top_k=cfg.top_k):
                if doc["text"] not in seen:
                    seen.add(doc["text"])
                    all_docs.append(doc)
        timings["retrieval_time"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        docs = self._rerank(query, all_docs, top_n=cfg.rerank_top_n)
        timings["rerank_time"] = time.perf_counter() - t0

        answer = self._generate(query, docs, timings)
        return {"answer": answer, "docs": docs, "timings": timings,
                "sub_queries": sub_queries, "candidates": len(all_docs)}

    # ─────────────────────────────────────────
    #  Public Interface
    # ─────────────────────────────────────────

    _BUNDLE_METHODS = {
        "direct": "_run_direct",
        "light": "_run_light",
        "medium": "_run_medium",
        "heavy": "_run_heavy",
    }

    def process_query(self, query: str, bundle: str) -> Dict[str, Any]:
        """
        Process a query through the specified retrieval bundle.

        Returns a dict with:
          answer     (str)
          contexts   (List[str])  passage texts given to the LLM
          docs       (List[dict]) passages with id/title/text/score
          timings    (Dict[str, float]) seconds per component
          llm_calls  (int)
          bundle     (str)
          sub_queries (heavy only)
          fallback   (bool) True if the answer came from the LLM's own knowledge
          grounded_answer (str, only when fallback) the original document-only reply
        Raises src.llm.LLMError if the LLM call fails.
        """
        method_name = self._BUNDLE_METHODS.get(bundle)
        if method_name is None:
            logger.warning(f"Unknown bundle '{bundle}', defaulting to 'medium'")
            bundle, method_name = "medium", "_run_medium"

        calls_before = self.llm.calls
        result = getattr(self, method_name)(query)

        result["fallback"] = False
        if self.fallback_to_llm and result["docs"] and is_refusal(result["answer"]):
            t0 = time.perf_counter()
            fallback_answer = self._call_llm(self._format_rag_prompt(query, []))
            result["timings"]["fallback_time"] = time.perf_counter() - t0
            result["grounded_answer"] = result["answer"]
            result["answer"] = fallback_answer
            result["fallback"] = True

        result["contexts"] = [d["text"] for d in result["docs"]]
        result["llm_calls"] = self.llm.calls - calls_before
        result["bundle"] = bundle
        return result

    # Backward-compatible alias
    def generate(self, query: str, bundle: str) -> Dict[str, Any]:
        """Alias for process_query() — backward compatibility."""
        return self.process_query(query, bundle)
