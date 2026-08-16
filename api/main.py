"""
FastAPI wrapper around the blocks already built and verified in src/.

This is deployment plumbing, not a new pipeline block: it exposes the same
ingestion -> chunking -> embedding -> vector store -> retrieval pipeline that
app/pages/1_Chatbot.py already calls in-process, over HTTP instead, so the
Streamlit UI and the pipeline can be deployed and scaled as separate
services. Embedding (OpenAI text-embedding-3-small) and vector store
(Chroma) stay fixed; ingestion and chunking are selectable per request so
the UI can offer them as a lab knob.
"""

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from llama_index.embeddings.openai import OpenAIEmbedding
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from src.chunking import (
    chunk_by_markdown,
    chunk_by_semantic,
    chunk_by_sentence,
    chunk_by_sentence_window,
    chunk_by_token,
    chunk_hierarchical,
    get_leaves,
)
from src.embedding import embed_openai
from src.ingestion import load_pdfs_layout_aware, load_pdfs_naive
from src.pipeline import build_or_load_knowledge_base
from src.retrieval import retrieve_chroma

PDF_DIR = ROOT / "data" / "research_papers"
STORE_DIR = ROOT / "data" / "chroma_store"

_embed_model = OpenAIEmbedding(model="text-embedding-3-small")

INGESTION_STRATEGIES = {
    "naive": load_pdfs_naive,
    "layout_aware": load_pdfs_layout_aware,
}


def _chunk_hierarchical(docs):
    return get_leaves(chunk_hierarchical(docs))


def _chunk_semantic(docs):
    return chunk_by_semantic(
        docs, embed_model=_embed_model, breakpoint_percentile_threshold=80
    )


CHUNKING_STRATEGIES = {
    "token": chunk_by_token,
    "sentence": chunk_by_sentence,
    "semantic": _chunk_semantic,
    "sentence_window": chunk_by_sentence_window,
    "hierarchical": _chunk_hierarchical,
    "markdown": chunk_by_markdown,
}

app = FastAPI(title="RAG Pipeline API")

# One Chroma collection per (ingestion, chunking) combo, built lazily on
# first request and reopened from disk on every request after that -
# including across worker restarts, since each combo has its own persist_dir.
_collections: dict[tuple[str, str], object] = {}


def _get_collection(ingestion: str, chunking: str):
    key = (ingestion, chunking)
    if key in _collections:
        return _collections[key]

    collection = build_or_load_knowledge_base(
        pdf_dir=PDF_DIR,
        persist_dir=STORE_DIR / f"{ingestion}__{chunking}",
        chunk_fn=CHUNKING_STRATEGIES[chunking],
        ingest_fn=INGESTION_STRATEGIES[ingestion],
    )
    _collections[key] = collection
    return collection


class QueryRequest(BaseModel):
    question: str
    ingestion: str = "layout_aware"
    chunking: str = "semantic"
    top_k: int = 1


class RetrievedChunk(BaseModel):
    text: str
    score: float
    metadata: dict


class QueryResponse(BaseModel):
    ingestion: str
    chunking: str
    chunks: list[RetrievedChunk]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ingestion_strategies": list(INGESTION_STRATEGIES),
        "chunking_strategies": list(CHUNKING_STRATEGIES),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.ingestion not in INGESTION_STRATEGIES:
        raise HTTPException(
            400,
            f"unknown ingestion strategy '{req.ingestion}', "
            f"choose one of {list(INGESTION_STRATEGIES)}",
        )
    if req.chunking not in CHUNKING_STRATEGIES:
        raise HTTPException(
            400,
            f"unknown chunking strategy '{req.chunking}', "
            f"choose one of {list(CHUNKING_STRATEGIES)}",
        )

    collection = _get_collection(req.ingestion, req.chunking)
    results = retrieve_chroma(
        req.question, collection, embed_fn=embed_openai, k=req.top_k
    )
    return QueryResponse(
        ingestion=req.ingestion,
        chunking=req.chunking,
        chunks=[
            RetrievedChunk(text=r["text"], score=r["score"], metadata=r["metadata"])
            for r in results
        ],
    )
