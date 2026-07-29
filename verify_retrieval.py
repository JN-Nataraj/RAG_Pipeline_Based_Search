"""
Sanity check for Block 5 (Retrieval).

Run from the project root:
    python verify_retrieval.py

Requires OPENAI_API_KEY in a .env file. PINECONE_API_KEY is optional — without
it, the Pinecone section is skipped, same as blocks 3 and 4.

Proves the block's actual job: given a natural-language query, return the
top-k most relevant chunks — as text, not raw vectors — from each backend,
in the same normalized shape regardless of which store answered.
"""

import sys
import warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from src.embedding import embed_openai
from src.vector_store import build_flat, chroma_build, pinecone_build, pinecone_wait_until_ready, pinecone_delete_index
from src.retrieval import retrieve_faiss, retrieve_chroma, retrieve_pinecone

texts = [
    "Refunds are processed within 5 business days.",
    "To cancel your subscription, visit account settings.",
    "Standard shipping takes 3 to 5 business days.",
    "Expedited shipping is available in the West region.",
    "Employees get a $45 monthly home-internet stipend.",
    "Remote workers must be online during core hours.",
]
metas = [
    {"topic": "billing", "year": 2024},
    {"topic": "billing", "year": 2023},
    {"topic": "logistics", "year": 2024},
    {"topic": "logistics", "year": 2024},
    {"topic": "hr", "year": 2024},
    {"topic": "hr", "year": 2023},
]
vecs = embed_openai(texts)
query = "How do I get my money back?"


def show(label: str, results: list[dict]) -> None:
    print(f"\n{label}")
    for r in results:
        print(f"  score={r['score']:.3f}  {r['text']}")


# ─────────────────────────────────────────────────────────────
# 1. FAISS
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("1. FAISS retriever")
print("=" * 60)
index = build_flat(vecs)
show(f"query: {query!r}", retrieve_faiss(query, index, texts, embed_fn=embed_openai, k=2))

# ─────────────────────────────────────────────────────────────
# 2. Chroma
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. Chroma retriever (with metadata filter)")
print("=" * 60)
collection = chroma_build(texts, vecs, metadatas=metas, collection_name="knowledge_base")
show(f"query: {query!r}", retrieve_chroma(query, collection, embed_fn=embed_openai, k=2))
filtered_query = "what do remote employees get?"
show(
    f"query: {filtered_query!r}  (filtered: topic=hr AND year=2024)",
    retrieve_chroma(
        filtered_query, collection, embed_fn=embed_openai, k=2,
        where={"$and": [{"topic": "hr"}, {"year": 2024}]},
    ),
)

# ─────────────────────────────────────────────────────────────
# 3. Pinecone (skips cleanly without an API key)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. Pinecone retriever")
print("=" * 60)
if not os.getenv("PINECONE_API_KEY"):
    print("PINECONE_API_KEY not set → skipping live Pinecone calls.")
else:
    index = pinecone_build(texts, vecs, metadatas=metas, index_name="rag-demo-verify", namespace="faq")
    pinecone_wait_until_ready(index, namespace="faq", expected_count=len(texts))
    show(f"query: {query!r}", retrieve_pinecone(query, index, embed_fn=embed_openai, k=2, namespace="faq"))
    pinecone_delete_index("rag-demo-verify")
    print("\nPinecone index deleted (no hosted resource left behind).")

print("\n✓ Retrieval block verified.")
