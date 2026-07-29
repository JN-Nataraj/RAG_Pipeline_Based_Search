"""
Sanity check for Block 2 (Chunking).

Run from the project root:
    python verify_chunking.py

Requires OPENAI_API_KEY in a .env file (only for semantic chunking).
Copy .env.example to .env and fill in your key.

Uses Block 1's layout-aware loader as input, then runs all six chunking
strategies and compares their output on the Transformer paper.
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import tiktoken
from llama_index.embeddings.openai import OpenAIEmbedding

from src.ingestion import load_pdfs_layout_aware
from src.chunking import (
    chunk_by_token,
    chunk_by_sentence,
    chunk_by_semantic,
    chunk_by_sentence_window,
    chunk_hierarchical,
    get_leaves,
    chunk_by_markdown,
)

_enc = tiktoken.get_encoding("cl100k_base")


def ntok(s: str) -> int:
    return len(_enc.encode(s))


def stats(nodes) -> str:
    toks = [ntok(n.get_content()) for n in nodes] or [0]
    return f"{len(nodes)} nodes | tokens min={min(toks)} avg={sum(toks)//len(toks)} max={max(toks)}"


def preview(node, width: int = 150) -> str:
    text = " ".join(node.get_content().split())
    return text[:width] + ("…" if len(text) > width else "")


DATA = Path(__file__).parent / "data" / "research_papers"
TRANSFORMER_PDF = DATA / "1706.03762v7.pdf"

print("Loading Transformer paper via layout-aware loader…")
docs = load_pdfs_layout_aware([TRANSFORMER_PDF])
print(f"  → {len(docs)} document(s), {ntok(docs[0].text):,} tokens total\n")

# ─────────────────────────────────────────────────────────────
# Strategy 1 — Token splitter
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("STRATEGY 1: Token splitter  (chunk_size=256, overlap=20)")
print("=" * 60)
nodes = chunk_by_token(docs, chunk_size=256, chunk_overlap=20)
print(stats(nodes))
for i, n in enumerate(nodes[:2]):
    print(f"  [node {i}] {preview(n)}")

# ─────────────────────────────────────────────────────────────
# Strategy 2 — Sentence splitter
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STRATEGY 2: Sentence splitter  (chunk_size=100, overlap=20)")
print("=" * 60)
nodes = chunk_by_sentence(docs, chunk_size=100, chunk_overlap=20)
print(stats(nodes))
for i, n in enumerate(nodes[:2]):
    print(f"  [node {i}] {preview(n)}")

# ─────────────────────────────────────────────────────────────
# Strategy 3 — Semantic splitter
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STRATEGY 3: Semantic splitter  (calls OpenAI — may take a moment)")
print("=" * 60)
embed_model = OpenAIEmbedding(model="text-embedding-3-small")
nodes = chunk_by_semantic(docs, embed_model=embed_model)
print(stats(nodes))
for i, n in enumerate(nodes[:2]):
    print(f"  [node {i}] {preview(n)}")

# ─────────────────────────────────────────────────────────────
# Strategy 4 — Sentence window
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STRATEGY 4: Sentence window  (window_size=2)")
print("=" * 60)
nodes = chunk_by_sentence_window(docs, window_size=2)
print(stats(nodes))
n0 = nodes[0]
print(f"  matched sentence : {n0.metadata.get('original_text', '')[:120]}")
print(f"  window (±2 sent) : {n0.metadata.get('window', '')[:200]}")

# ─────────────────────────────────────────────────────────────
# Strategy 5 — Hierarchical
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STRATEGY 5: Hierarchical  (parent=512 tokens, child=256 tokens)")
print("=" * 60)
all_nodes = chunk_hierarchical(docs, chunk_sizes=[512, 256])
leaves = get_leaves(all_nodes)
parents = [n for n in all_nodes if n not in leaves]
print(f"  Total nodes : {len(all_nodes)}  (parents={len(parents)}, leaves={len(leaves)})")
leaf_toks = [ntok(n.get_content()) for n in leaves]
print(f"  Leaf tokens : min={min(leaf_toks)} avg={sum(leaf_toks)//len(leaf_toks)} max={max(leaf_toks)}")
print(f"  [leaf 0] {preview(leaves[0])}")

# ─────────────────────────────────────────────────────────────
# Strategy 6a — Markdown parser
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STRATEGY 6a: Markdown parser  (splits on # / ## / ###)")
print("=" * 60)
nodes = chunk_by_markdown(docs)
print(stats(nodes))
for i, n in enumerate(nodes[:3]):
    first_line = n.get_content().split("\n")[0][:80]
    print(f"  [node {i}] header → {first_line}")

print("\n✓ Chunking block verified.")
