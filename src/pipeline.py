from pathlib import Path
from typing import Callable

from chromadb.api.models.Collection import Collection
from llama_index.core.schema import BaseNode, Document

from src.ingestion import load_pdfs_layout_aware
from src.chunking import chunk_by_sentence
from src.embedding import embed_openai
from src.vector_store import chroma_build, chroma_reopen


def build_or_load_knowledge_base(
    pdf_dir: Path,
    persist_dir: Path,
    collection_name: str = "knowledge_base",
    chunk_fn: Callable[[list[Document]], list[BaseNode]] = chunk_by_sentence,
    ingest_fn: Callable[[list[Path]], list[Document]] = load_pdfs_layout_aware,
) -> Collection:
    """
    Get a queryable Chroma collection for `pdf_dir`, building it once and
    reusing it on every later call.

    What it does: composes blocks 1-4 exactly as already built and verified —
    PDF loading, chunking, OpenAI embedding, Chroma storage — with no new
    pipeline logic of its own. If `persist_dir` already has this collection
    (from a previous run), it just reopens it; otherwise it ingests every PDF
    in `pdf_dir` from scratch.

    `chunk_fn` defaults to `chunk_by_sentence` but accepts any of the six
    strategies from src.chunking, since they all share the same
    `chunk(docs) -> list[BaseNode]` signature — swap it at the call site
    without touching this function. `ingest_fn` likewise defaults to
    `load_pdfs_layout_aware` but accepts `load_pdfs_naive`, since both share
    `load_pdfs(paths) -> list[Document]`.

    This function has no Streamlit import and returns a plain Chroma
    Collection, so it's reusable by anything else built on this pipeline
    later, not just the chatbot.
    """
    try:
        return chroma_reopen(str(persist_dir), collection_name)
    except Exception:
        pass

    pdf_paths = sorted(Path(pdf_dir).glob("*.pdf"))
    docs = ingest_fn(pdf_paths)
    nodes = chunk_fn(docs)
    texts = [n.get_content() for n in nodes]
    metadatas = [dict(n.metadata) for n in nodes]
    vectors = embed_openai(texts)
    return chroma_build(
        texts,
        vectors,
        metadatas=metadatas,
        collection_name=collection_name,
        persist_dir=str(persist_dir),
    )
