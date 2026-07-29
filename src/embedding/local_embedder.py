_model_cache = {}


def embed(
    texts: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> list[list[float]]:
    """
    Embed text using a local, self-hosted sentence-transformers model.

    What it does: downloads the model once (cached under ~/.cache), then runs
    it on-device — no network call, no per-token cost. `all-MiniLM-L6-v2` is
    English-only (384 dims); swap to
    `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` for
    cross-lingual matching (e.g. an English query retrieving a French chunk).

    Tradeoff: free and private (nothing leaves the machine), but you own the
    compute and the model quality ceiling. These small models also have a
    short context window (256 tokens for all-MiniLM-L6-v2) — text beyond that
    is silently truncated and never reaches the vector, so long chunks lose
    their tail. For real production use, prefer a stronger local model such
    as BGE-M3 or Qwen3-Embedding via this same interface.

    Differs from the OpenAI embedder: that one has a much larger context
    window (8191 tokens) and costs money per call; this one is free but
    bounded by local model size and context length.

    Each model produces its own vector space — a query embedded with one
    model cannot be meaningfully compared against a corpus embedded with a
    different model, even if the dimensions happen to match.
    """
    if model_name not in _model_cache:
        from sentence_transformers import SentenceTransformer

        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name].encode(texts).tolist()
