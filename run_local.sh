#!/usr/bin/env bash
# One-command local setup and launch for the CloudRAG-Adapt demo.
# Usage (from anywhere):  bash run_local.sh
set -e
cd "$(dirname "$0")"

echo "== CloudRAG-Adapt: local run =="

# 1. Use the project's Python environment if it exists
if [ -f "../.venv/bin/activate" ]; then
  source "../.venv/bin/activate"
  echo "✓ Using environment ../.venv ($(python --version))"
elif [ -f ".venv/bin/activate" ]; then
  source ".venv/bin/activate"
  echo "✓ Using environment .venv ($(python --version))"
else
  echo "! No virtual environment found — using system Python ($(python3 --version))"
fi
PY=python; command -v python >/dev/null 2>&1 || PY=python3

# 2. Install anything the app needs that is missing
$PY - <<'CHECK' || $PY -m pip install -q -r webapp/requirements.txt
import streamlit, psutil, sentence_transformers, faiss, spacy, en_core_web_sm  # noqa
CHECK
echo "✓ Packages ready"

# 3. Export the classifier to JSON (one time)
if [ ! -f app_data/classifier.json ]; then
  $PY scripts/export_classifier.py
fi
echo "✓ Classifier ready"

# 4. Secrets: create the file and open it if the key is missing
if [ ! -f .streamlit/secrets.toml ]; then
  cp .streamlit/secrets.toml.example .streamlit/secrets.toml
fi
if grep -q "paste-your-groq-key-here" .streamlit/secrets.toml; then
  echo ""
  echo ">>> Add your Groq API key: a TextEdit window is opening."
  echo ">>> Replace  paste-your-groq-key-here  with your key, save (Cmd+S), close it,"
  echo ">>> then run  bash run_local.sh  again."
  open -e .streamlit/secrets.toml 2>/dev/null || echo "Edit .streamlit/secrets.toml in any editor."
  exit 0
fi
echo "✓ Groq key found"

# 5. Launch
echo "Starting the app — your browser will open. Press Ctrl+C here to stop it."
$PY -m streamlit run webapp/streamlit_app.py
