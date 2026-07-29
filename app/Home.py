import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(page_title="RAG Pipeline", page_icon=None)

st.title("RAG Pipeline")
st.write(
    "A step-by-step Retrieval-Augmented Generation pipeline: ingestion, chunking, "
    "embedding, vector storage, and retrieval, each built and verified as its own "
    "standalone piece before being wired together here."
)
st.write("Open **Chatbot** in the sidebar to ask questions over the indexed papers.")
