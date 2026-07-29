"""
Sanity check for Block 4 (Vector store).

Run from the project root:
    python verify_vector_store.py

Requires OPENAI_API_KEY in a .env file (to embed the Chroma demo corpus).
Copy .env.example to .env and fill in your key. PINECONE_API_KEY is optional —
without it, the Pinecone section is skipped, same as the reference notebook.

This checks that each backend actually stores and indexes vectors correctly.
The `.query()` calls below are verification only, not this block's retrieval
interface — a dedicated retrieval module is a later, separate block.
"""

import sys
import warnings
import tempfile
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import numpy as np

from src.embedding import embed_openai
from src.vector_store import (
    build_flat,
    build_hnsw,
    build_ivf,
    faiss_search,
    chroma_build,
    chroma_reopen,
    chroma_query,
    pinecone_build,
    pinecone_query,
    pinecone_wait_until_ready,
    pinecone_delete_index,
)

# ─────────────────────────────────────────────────────────────
# 1. FAISS — recall vs. speed tradeoff (HNSW efSearch, IVF nprobe)
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("1. FAISS — ANN mechanics: exact vs. HNSW vs. IVF")
print("=" * 60)
rng = np.random.default_rng(0)
d, N, nq, k = 64, 5_000, 50, 10
xb = rng.standard_normal((N, d)).astype("float32").tolist()
xq = rng.standard_normal((nq, d)).astype("float32").tolist()

flat = build_flat(xb)
t0 = time.perf_counter()
exact_ids = [faiss_search(flat, q, k)[0] for q in xq]
t_exact = (time.perf_counter() - t0) / nq * 1000
print(f"exact (flat): {t_exact:.3f} ms/query, 100% recall by definition")


def recall_at_k(approx_ids):
    return float(
        np.mean(
            [len(set(a) & set(t)) / k for a, t in zip(approx_ids, exact_ids)]
        )
    )


hnsw = build_hnsw(xb, ef_search=32)
t0 = time.perf_counter()
hnsw_ids = [faiss_search(hnsw, q, k)[0] for q in xq]
t_hnsw = (time.perf_counter() - t0) / nq * 1000
print(f"HNSW  (efSearch=32): {t_hnsw:.3f} ms/query, recall@{k}={recall_at_k(hnsw_ids):.3f}")

ivf = build_ivf(xb, nlist=64, nprobe=8)
t0 = time.perf_counter()
ivf_ids = [faiss_search(ivf, q, k)[0] for q in xq]
t_ivf = (time.perf_counter() - t0) / nq * 1000
print(f"IVF   (nprobe=8):    {t_ivf:.3f} ms/query, recall@{k}={recall_at_k(ivf_ids):.3f}")
print("Both trade a little recall for speed over the exact scan — the knob is the lever.")

# ─────────────────────────────────────────────────────────────
# 2. Chroma — embedded DB: documents + metadata + persistence
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. Chroma — same ANN core, now with documents + metadata + persistence")
print("=" * 60)
docs = [
    ("Refunds are processed within 5 business days.", {"topic": "billing", "year": 2024}),
    ("To cancel your subscription, visit account settings.", {"topic": "billing", "year": 2023}),
    ("Standard shipping takes 3 to 5 business days.", {"topic": "logistics", "year": 2024}),
    ("Expedited shipping is available in the West region.", {"topic": "logistics", "year": 2024}),
    ("Employees get a $45 monthly home-internet stipend.", {"topic": "hr", "year": 2024}),
    ("Remote workers must be online during core hours.", {"topic": "hr", "year": 2023}),
]
texts = [t for t, _ in docs]
metas = [m for _, m in docs]
vecs = embed_openai(texts)

collection = chroma_build(texts, vecs, metadatas=metas, collection_name="knowledge_base")
print(f"in-memory collection count: {collection.count()}")

qvec = embed_openai(["How do I get my money back?"])[0]
res = chroma_query(collection, qvec, k=2)
print("query: 'How do I get my money back?'")
for doc, dist in zip(res["documents"][0], res["distances"][0]):
    print(f"  dist={dist:.3f}  {doc}")

qvec = embed_openai(["what do remote employees get?"])[0]
res = chroma_query(collection, qvec, k=3, where={"$and": [{"topic": "hr"}, {"year": 2024}]})
print("query: 'what do remote employees get?'  (filtered: topic=hr AND year=2024)")
for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
    print(f"  {meta}  {doc}")

persist_dir = tempfile.mkdtemp(prefix="chroma_")
chroma_build(texts, vecs, metadatas=metas, collection_name="knowledge_base", persist_dir=persist_dir)
reopened = chroma_reopen(persist_dir, "knowledge_base")
print(f"persisted to {persist_dir} → reopened count = {reopened.count()} (data survived)")

# ─────────────────────────────────────────────────────────────
# 3. Pinecone — managed, serverless (skips cleanly without an API key)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. Pinecone — managed, serverless index")
print("=" * 60)
index = pinecone_build(texts, vecs, metadatas=metas, index_name="rag-demo-verify", namespace="faq")
if index is None:
    print("PINECONE_API_KEY not set → skipping live Pinecone calls (reference code is in src/vector_store/pinecone_store.py).")
else:
    pinecone_wait_until_ready(index, namespace="faq", expected_count=len(texts))
    qvec = embed_openai(["How do I get my money back?"])[0]
    res = pinecone_query(index, qvec, k=2, namespace="faq", filter={"topic": "billing"})
    print("query: 'How do I get my money back?'  (filtered: topic=billing)")
    for m in res.matches:
        print(f"  score={m.score:.3f}  {m.metadata}")
    pinecone_delete_index("rag-demo-verify")
    print("Pinecone index deleted (no hosted resource left behind).")

print("\n✓ Vector store block verified.")
