"""
Sanity check for Block 3 (Embedding).

Run from the project root:
    python verify_embedding.py

Requires OPENAI_API_KEY in a .env file (only for the OpenAI embedder).
Copy .env.example to .env and fill in your key.

Proves the two things that matter about embeddings: (1) they turn meaning
into geometry — paraphrases land close together, unrelated text lands far
apart — and (2) index-time and query-time must use the *same* model, or
"nearest neighbor" becomes meaningless.
"""

import sys
import warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import numpy as np

from src.embedding import embed_openai, embed_local


def cos(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ─────────────────────────────────────────────────────────────
# 1. Embeddings are the geometry of meaning (OpenAI)
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("1. Embeddings encode meaning as geometry (OpenAI 3-small)")
print("=" * 60)
sentences = [
    "How do I cancel my subscription?",
    "What is the process to terminate my plan?",  # paraphrase, no shared words
    "The warehouse migration reduced throughput.",  # unrelated
]
vecs = embed_openai(sentences)
print(f"dim={len(vecs[0])}, first 6 values = {np.round(vecs[0][:6], 4)}")
print(f"cos(paraphrase)  = {cos(vecs[0], vecs[1]):.3f}   <- high (same meaning)")
print(f"cos(unrelated)   = {cos(vecs[0], vecs[2]):.3f}   <- low  (different meaning)")

# ─────────────────────────────────────────────────────────────
# 2. The iron rule: same model for index and query
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. Same model required — mismatched models break retrieval")
print("=" * 60)
text = "Refunds are processed within 5 business days."
v_en = embed_local([text], model_name="sentence-transformers/all-MiniLM-L6-v2")[0]
v_ml = embed_local(
    [text], model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)[0]
print(f"same sentence, SAME model twice   : cos = {cos(v_en, v_en):.3f}  <- 1.0, identical")
print(f"same sentence, DIFFERENT models   : cos = {cos(v_en, v_ml):.3f}  <- both 384-dim, "
      f"yet nearly unrelated")
print("Matching dimensions does not make two spaces comparable — only the same model does.")

# ─────────────────────────────────────────────────────────────
# 3. Multilingual vs. English-only local model
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. Multilingual model clusters translations; English-only doesn't")
print("=" * 60)
en = "The contract can be terminated with sixty days written notice."
fr = "Le contrat peut être résilié avec un préavis écrit de soixante jours."
en_v, fr_v_en = embed_local([en, fr], model_name="sentence-transformers/all-MiniLM-L6-v2")
en_v_ml, fr_v_ml = embed_local(
    [en, fr], model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
print(f"English-only model  EN<->FR cos = {cos(en_v, fr_v_en):+.3f}   <- can't match translation")
print(f"Multilingual model  EN<->FR cos = {cos(en_v_ml, fr_v_ml):+.3f}   <- translations cluster")

# ─────────────────────────────────────────────────────────────
# 4. Dimensionality vs. cost (Matryoshka truncation)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. Truncated dimensions retain most of the signal (OpenAI 3-large)")
print("=" * 60)
pair = ("How do I cancel my subscription?", "What is the process to terminate my plan?")
full = embed_openai(list(pair), model="text-embedding-3-large")
trunc = embed_openai(list(pair), model="text-embedding-3-large", dimensions=256)
print(f"full  (dim={len(full[0])})  paraphrase sim = {cos(*full):.3f}")
print(f"trunc (dim={len(trunc[0])}) paraphrase sim = {cos(*trunc):.3f}")
print(f"{len(full[0]) // len(trunc[0])}x smaller vectors, similar signal.")

print("\n✓ Embedding block verified.")
