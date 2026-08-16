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

INGESTION_STRATEGIES = {
    "naive": load_pdfs_naive,
    "layout_aware": load_pdfs_layout_aware,
}


def _chunk_hierarchical(docs):
    return get_leaves(chunk_hierarchical(docs))


def _chunk_semantic(docs, api_key: str):
    # Semantic chunking embeds every sentence in the corpus to find topic
    # boundaries - far more OpenAI calls than any other strategy's final
    # per-chunk embedding. Built fresh per request with the caller's own
    # key rather than a shared module-level model, so this cost never lands
    # on the hosted service's key.
    embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=api_key)
    return chunk_by_semantic(
        docs, embed_model=embed_model, breakpoint_percentile_threshold=80
    )


CHUNKING_STRATEGIES = {
    "token": chunk_by_token,
    "sentence": chunk_by_sentence,
    "sentence_window": chunk_by_sentence_window,
    "hierarchical": _chunk_hierarchical,
    "markdown": chunk_by_markdown,
}
# Handled separately from CHUNKING_STRATEGIES because it needs a per-request
# api_key argument, unlike every other strategy's chunk(docs) signature.
CHUNKING_STRATEGIES_NEEDING_KEY = {"semantic"}
ALL_CHUNKING_STRATEGIES = set(CHUNKING_STRATEGIES) | CHUNKING_STRATEGIES_NEEDING_KEY

app = FastAPI(title="RAG Pipeline API")

# One Chroma collection per (ingestion, chunking) combo, built lazily on
# first request and reopened from disk on every request after that -
# including across worker restarts, since each combo has its own persist_dir.
_collections: dict[tuple[str, str], object] = {}


def _get_collection(ingestion: str, chunking: str, openai_api_key: str | None = None):
    key = (ingestion, chunking)
    if key in _collections:
        return _collections[key]

    if chunking in CHUNKING_STRATEGIES_NEEDING_KEY:
        chunk_fn = lambda docs: _chunk_semantic(docs, api_key=openai_api_key)
    else:
        chunk_fn = CHUNKING_STRATEGIES[chunking]

    collection = build_or_load_knowledge_base(
        pdf_dir=PDF_DIR,
        persist_dir=STORE_DIR / f"{ingestion}__{chunking}",
        chunk_fn=chunk_fn,
        ingest_fn=INGESTION_STRATEGIES[ingestion],
    )
    _collections[key] = collection
    return collection


class QueryRequest(BaseModel):
    question: str
    ingestion: str = "layout_aware"
    chunking: str = "sentence"
    top_k: int = 1
    openai_api_key: str | None = None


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
        "chunking_strategies": sorted(ALL_CHUNKING_STRATEGIES),
        "chunking_strategies_needing_openai_api_key": sorted(
            CHUNKING_STRATEGIES_NEEDING_KEY
        ),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.ingestion not in INGESTION_STRATEGIES:
        raise HTTPException(
            400,
            f"unknown ingestion strategy '{req.ingestion}', "
            f"choose one of {list(INGESTION_STRATEGIES)}",
        )
    if req.chunking not in ALL_CHUNKING_STRATEGIES:
        raise HTTPException(
            400,
            f"unknown chunking strategy '{req.chunking}', "
            f"choose one of {sorted(ALL_CHUNKING_STRATEGIES)}",
        )
    if req.chunking in CHUNKING_STRATEGIES_NEEDING_KEY and not req.openai_api_key:
        raise HTTPException(
            400,
            f"'{req.chunking}' chunking embeds every sentence in the corpus "
            "to find topic boundaries - pass your own OpenAI key as "
            "'openai_api_key' in the request to use it, so this cost never "
            "lands on the hosted service's key.",
        )

    collection = _get_collection(req.ingestion, req.chunking, req.openai_api_key)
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
