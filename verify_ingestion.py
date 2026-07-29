"""
Sanity check for Block 1 (Ingestion).

Run from the project root:
    python verify_ingestion.py

No API key required. Exercises both loaders and shows the structural difference
between naive (flat text, one Document per page) and layout-aware (Markdown,
one Document per PDF) on the three research papers in data/research_papers/.
"""

import warnings
warnings.filterwarnings("ignore")

from collections import defaultdict
from pathlib import Path

import tiktoken

from src.ingestion import load_pdfs_naive, load_pdfs_layout_aware

_enc = tiktoken.get_encoding("cl100k_base")


def ntok(s: str) -> int:
    return len(_enc.encode(s))


DATA = Path(__file__).parent / "data" / "research_papers"
PDF_PATHS = sorted(DATA.glob("*.pdf"))

if not PDF_PATHS:
    raise FileNotFoundError(f"No PDFs found in {DATA}")

print(f"Found {len(PDF_PATHS)} PDFs: {[p.name for p in PDF_PATHS]}\n")

# ─────────────────────────────────────────────────────────────
# Section 1 — Naive loader
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("NAIVE LOADER  (SimpleDirectoryReader — one Document per page)")
print("=" * 60)

naive_docs = load_pdfs_naive(PDF_PATHS)

per_file: dict[str, list] = defaultdict(list)
for d in naive_docs:
    per_file[d.metadata.get("file_name", "unknown")].append(d)

all_tok = [ntok(d.text) for d in naive_docs]
print(f"\nTotal documents: {len(naive_docs)}")
for fname, docs in per_file.items():
    print(f"  {fname}  →  {len(docs)} pages")

print(f"\nToken stats (cl100k_base):  "
      f"min={min(all_tok)}  avg={sum(all_tok)//len(all_tok)}  "
      f"max={max(all_tok)}  total={sum(all_tok)}")

first = naive_docs[0]
preview = " ".join(first.text.split())[:300]
print(f"\nPreview — {first.metadata.get('file_name')} page {first.metadata.get('page_label', '?')}:")
print(f"  {preview}{'…' if len(first.text) > 300 else ''}")

# ─────────────────────────────────────────────────────────────
# Section 2 — Layout-aware loader
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("LAYOUT-AWARE LOADER  (pymupdf4llm — one Document per PDF)")
print("=" * 60)

layout_docs = load_pdfs_layout_aware(PDF_PATHS)

layout_tok = [ntok(d.text) for d in layout_docs]
print(f"\nTotal documents: {len(layout_docs)}")
for d, tok in zip(layout_docs, layout_tok):
    print(f"  {d.metadata['file_name']}  →  1 doc  |  {tok:,} tokens")

print(f"\nToken stats (cl100k_base):  "
      f"min={min(layout_tok)}  avg={sum(layout_tok)//len(layout_tok)}  "
      f"max={max(layout_tok)}  total={sum(layout_tok)}")

first_l = layout_docs[0]
preview_l = first_l.text[:300]
print(f"\nPreview — {first_l.metadata['file_name']} (first 300 chars, raw Markdown):")
print(f"  {preview_l}{'…' if len(first_l.text) > 300 else ''}")

# ─────────────────────────────────────────────────────────────
# Section 3 — Structural comparison (Transformer paper)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STRUCTURAL COMPARISON  (1706.03762v7.pdf — Transformer paper)")
print("=" * 60)

transformer_name = "1706.03762v7.pdf"

naive_transformer_text = " ".join(
    d.text for d in naive_docs
    if d.metadata.get("file_name") == transformer_name
)
layout_transformer_doc = next(
    (d for d in layout_docs if d.metadata["file_name"] == transformer_name), None
)

def find_table_region(text: str, keyword: str = "Table", context: int = 400) -> str:
    idx = text.find(keyword)
    if idx == -1:
        return "(keyword not found)"
    start = max(0, idx - 50)
    return text[start: start + context]

print("\n--- NAIVE (flat text near first 'Table') ---")
print(find_table_region(naive_transformer_text))

if layout_transformer_doc:
    print("\n--- LAYOUT-AWARE (Markdown near first 'Table') ---")
    print(find_table_region(layout_transformer_doc.text))

# ─────────────────────────────────────────────────────────────
# Section 4 — Metadata inspection
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("METADATA INSPECTION")
print("=" * 60)
print(f"\nNaive   doc[0].metadata:  {naive_docs[0].metadata}")
print(f"Layout  doc[0].metadata:  {layout_docs[0].metadata}")

print("\n✓ Ingestion block verified.")
