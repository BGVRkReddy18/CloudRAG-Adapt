"""
Shared data loading utilities for the CloudRAG-Adapt Streamlit dashboard.
Provides cached loaders for experiment results, summaries, and model paths.
"""

from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st


def get_project_root() -> Path:
    """Return the CloudRAG-Adapt project root directory."""
    return Path(__file__).resolve().parent.parent.parent


EXPERIMENT_FILES = {
    "B1-Fixed-Heavy": "B1-Fixed-Heavy.csv",
    "B2-Fixed-Medium": "B2-Fixed-Medium.csv",
    "B3-Fixed-Light": "B3-Fixed-Light.csv",
    "B4-Direct": "B4-Direct.csv",
    "P1-Adaptive": "P1-Adaptive.csv",
    "P2-Oracle": "P2-Oracle.csv",
    "A1-Random": "A1-Random.csv",
}

EXPECTED_COLUMNS = [
    "query_id", "query", "ground_truth", "bundle", "complexity",
    "answer", "answer_relevancy", "context_precision", "context_recall",
    "faithfulness", "cpu_time_seconds", "memory_peak_mb", "memory_delta_mb",
    "wall_time_seconds", "cpu_percent", "classifier_time", "retrieval_time",
    "rerank_time", "decompose_time", "generation_time", "num_contexts", "error",
]


@st.cache_data
def load_experiment_results() -> Dict[str, pd.DataFrame]:
    """
    Load all experiment CSV files from results_final_500/.

    Returns a dict mapping experiment name (e.g. 'B1-Fixed-Heavy') to its
    DataFrame. Skips experiment_summary.csv and any _intermediate files.
    """
    results_dir = get_project_root() / "results_final_500"
    data: Dict[str, pd.DataFrame] = {}

    try:
        for name, filename in EXPERIMENT_FILES.items():
            filepath = results_dir / filename
            if filepath.exists():
                data[name] = pd.read_csv(filepath)
            else:
                st.warning(f"Experiment file not found: {filename}")
    except FileNotFoundError:
        st.error(
            "Results directory not found: results_final_500/. "
            "Please ensure experiment results have been generated."
        )
        return {}
    except Exception as e:
        st.error(f"Error loading experiment results: {e}")
        return {}

    if not data:
        st.error("No experiment result files could be loaded.")

    return data


@st.cache_data
def load_experiment_summary() -> pd.DataFrame:
    """Load the experiment summary CSV as a DataFrame."""
    summary_path = get_project_root() / "results_final_500" / "experiment_summary.csv"
    try:
        return pd.read_csv(summary_path)
    except FileNotFoundError:
        st.error(
            "Experiment summary not found: results_final_500/experiment_summary.csv. "
            "Please run the experiments first."
        )
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading experiment summary: {e}")
        return pd.DataFrame()


@st.cache_data
def load_statistical_report() -> str:
    """Load the statistical report as a plain-text string."""
    report_path = get_project_root() / "results_final_500" / "statistical_report.txt"
    try:
        return report_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        st.error(
            "Statistical report not found: results_final_500/statistical_report.txt. "
            "Please run the statistical analysis first."
        )
        return ""
    except Exception as e:
        st.error(f"Error loading statistical report: {e}")
        return ""


def get_classifier_path() -> Path:
    """Return the path to the trained query-complexity classifier."""
    return get_project_root() / "models" / "classifier.joblib"


def get_figures_dir() -> Path:
    """Return the path to the pre-generated figures directory."""
    return get_project_root() / "results_final_500" / "figures"
