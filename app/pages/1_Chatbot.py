import os
import warnings
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")


def _api_url() -> str:
    try:
        if "API_URL" in st.secrets:
            return st.secrets["API_URL"]
    except Exception:
        pass
    return os.environ.get("API_URL", "http://localhost:8000")


API_URL = _api_url()

st.set_page_config(page_title="AI Research Paper Assistant", page_icon=None)
st.title("AI Research Paper Assistant")

# label -> value expected by the API's strategy registries (api/main.py)
INGESTION_OPTIONS = {
    "Layout-aware (PDF -> Markdown, keeps tables/headers)": "layout_aware",
    "Naive (plain text per page)": "naive",
}
CHUNKING_OPTIONS = {
    "Semantic (splits at topic boundaries)": "semantic",
    "Sentence (fixed token budget, sentence-safe)": "sentence",
    "Token (fixed token windows)": "token",
    "Sentence window (1 sentence/node + neighbor context)": "sentence_window",
    "Hierarchical (parent/child, small-to-big)": "hierarchical",
    "Markdown (splits at # headers)": "markdown",
}

with st.sidebar:
    st.subheader("Pipeline strategy")
    st.caption(
        "This calls a live FastAPI backend. Switching a strategy triggers a "
        "one-time ingest + embed + index on that backend the first time it's "
        "used; repeat queries with the same combo are fast."
    )
    ingestion_label = st.selectbox("Ingestion", list(INGESTION_OPTIONS))
    chunking_label = st.selectbox("Chunking", list(CHUNKING_OPTIONS))
    ingestion = INGESTION_OPTIONS[ingestion_label]
    chunking = CHUNKING_OPTIONS[chunking_label]

TOP_K = 1

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if question := st.chat_input("Ask a question about the indexed papers"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Querying the pipeline (first use of a strategy combo is slower)..."):
            try:
                resp = requests.post(
                    f"{API_URL}/query",
                    json={
                        "question": question,
                        "ingestion": ingestion,
                        "chunking": chunking,
                        "top_k": TOP_K,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                chunks = resp.json()["chunks"]
            except requests.exceptions.RequestException as e:
                response = f"Couldn't reach the API at `{API_URL}`: {e}"
                st.error(response)
            else:
                # Notebook-faithful: no LLM synthesis, just the single best raw match.
                best = chunks[0]
                response = f"**dist={best['score']:.3f}**  {best['text'][:400]}"
                st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
