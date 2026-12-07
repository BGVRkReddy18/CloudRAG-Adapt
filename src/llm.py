"""
LLM client for CloudRAG-Adapt.

Two providers behind one interface:
  - "ollama": local models (research experiments on a laptop)
  - "groq":   hosted API (the deployed web app)

Choose with the LLM_PROVIDER environment variable (default: ollama).
Errors are raised as LLMError so callers can show a clear message instead of
treating an error string as if it were an answer.
"""

import os
import time
import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(Exception):
    """Any failure while calling the LLM."""


class RateLimitError(LLMError):
    """The provider refused the request because a rate limit was reached."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after


class LLMClient:
    """Small, dependency-free client (uses only `requests`)."""

    def __init__(self, provider: str, model: str, temperature: float = 0.1,
                 max_tokens: int = 512, timeout: int = 120,
                 base_url: str = "http://localhost:11434",
                 api_key: Optional[str] = None):
        self.provider = provider.lower().strip()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.calls = 0  # number of LLM calls made (shown in the app)

        if self.provider not in ("ollama", "groq"):
            raise ValueError(f"Unknown LLM provider '{provider}'. Use 'ollama' or 'groq'.")
        if self.provider == "groq" and not self.api_key:
            raise LLMError("GROQ_API_KEY is not set. Add it to your environment or Streamlit secrets.")

    @property
    def description(self) -> str:
        return f"{self.provider}:{self.model}"

    def generate(self, prompt: str) -> str:
        """Send one prompt, return the answer text."""
        self.calls += 1
        if self.provider == "groq":
            return self._groq(prompt)
        return self._ollama(prompt)

    # ── Ollama ──────────────────────────────────────────────
    def _ollama(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        try:
            resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError as e:
            raise LLMError("Cannot connect to Ollama. Is it running? Start it with: ollama serve") from e
        except requests.exceptions.Timeout as e:
            raise LLMError(f"Ollama timed out after {self.timeout}s") from e
        except requests.exceptions.RequestException as e:
            raise LLMError(f"Ollama error: {e}") from e
        return resp.json().get("response", "").strip()

    # ── Groq (OpenAI-compatible chat API) ───────────────────
    def _groq(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            # gpt-oss models think before answering; the thinking also uses
            # tokens, so leave generous room for the final answer.
            "max_completion_tokens": max(self.max_tokens, 1024),
        }
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
            payload["include_reasoning"] = False

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            resp = requests.post(GROQ_URL, json=payload, headers=headers, timeout=self.timeout)
        except requests.exceptions.Timeout as e:
            raise LLMError(f"Groq timed out after {self.timeout}s") from e
        except requests.exceptions.RequestException as e:
            raise LLMError(f"Could not reach Groq: {e}") from e

        if resp.status_code == 429:
            retry = resp.headers.get("retry-after")
            try:
                retry_s = float(retry) if retry else None
            except ValueError:
                retry_s = None
            raise RateLimitError("Groq rate limit reached.", retry_after=retry_s)
        if resp.status_code == 401:
            raise LLMError("Groq rejected the API key (401). Check GROQ_API_KEY.")
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("error", {}).get("message", resp.text[:200])
            except ValueError:
                detail = resp.text[:200]
            raise LLMError(f"Groq error {resp.status_code}: {detail}")

        try:
            content = resp.json()["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError) as e:
            raise LLMError("Unexpected response format from Groq.") from e
        content = content.strip()
        if not content:
            raise LLMError("Groq returned an empty answer.")
        return content


def client_from_config(llm_config, api_key: Optional[str] = None) -> LLMClient:
    """Build an LLMClient from an LLMConfig dataclass (see src/config.py)."""
    return LLMClient(
        provider=llm_config.provider,
        model=llm_config.model_name,
        temperature=llm_config.temperature,
        max_tokens=llm_config.max_tokens,
        timeout=llm_config.request_timeout,
        base_url=llm_config.base_url,
        api_key=api_key or os.environ.get("GROQ_API_KEY"),
    )
