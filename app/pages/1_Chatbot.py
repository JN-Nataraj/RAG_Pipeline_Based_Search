import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
warnings.filterwarnings("ignore")

import streamlit as st
from dotenv import load_dotenv
from llama_index.embeddings.openai import OpenAIEmbedding

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / ".env")

from src.embedding import embed_openai
from src.chunking import chunk_by_semantic
from src.retrieval import retrieve_chroma
from src.pipeline import build_or_load_knowledge_base

st.set_page_config(page_title="AI Research Paper Assistant", page_icon=None)
st.title("AI Research Paper Assistant")

TOP_K = 1


@st.cache_resource(show_spinner="Loading knowledge base (first run embeds and indexes the papers)...")
def get_collection():
    embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    return build_or_load_knowledge_base(
        pdf_dir=ROOT / "data" / "research_papers",
        persist_dir=ROOT / "data" / "chroma_store",
        chunk_fn=lambda docs: chunk_by_semantic(
            docs, embed_model=embed_model, breakpoint_percentile_threshold=80
        ),
    )


collection = get_collection()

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
        chunks = retrieve_chroma(question, collection, embed_fn=embed_openai, k=TOP_K)
        # Notebook-faithful: no LLM synthesis, just the single best raw match.
        best = chunks[0]
        response = f"**dist={best['score']:.3f}**  {best['text'][:400]}"
        st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
