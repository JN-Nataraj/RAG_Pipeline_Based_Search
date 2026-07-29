import faiss

from src.vector_store import faiss_search


def retrieve(
    query: str,
    index: faiss.Index,
    texts: list[str],
    embed_fn,
    k: int = 3,
) -> list[dict]:
    """
    Retrieve the k chunks most relevant to `query` from a raw FAISS index.

    What it does: embeds `query` with `embed_fn`, searches the index via
    faiss_store.search(), then maps the returned row ids back to `texts` —
    the same list, in the same order, that was passed to build_flat/
    build_hnsw/build_ivf when the index was built. FAISS stores no text or
    metadata itself, so this list is the only thing that makes its ids mean
    anything; pass the wrong list (or a reordered one) and results silently
    point at the wrong chunks with no error.

    `embed_fn` must be the exact function used to embed `texts` in the first
    place — block 3's iron rule: different embedding models produce
    incomparable vector spaces, even at matching dimensions.

    Tradeoff: no metadata filtering (see chroma_retriever for that) and no
    persistence layer — the caller owns keeping `index` and `texts` in sync,
    including across a process restart. In exchange, this is the fastest,
    lightest-weight retriever here: no database, no network.

    Returns the same `{"text", "score", "metadata", "id"}` shape as the other
    retrievers, with `metadata=None` since FAISS has none to offer.
    """
    query_vector = embed_fn([query])[0]
    ids, distances = faiss_search(index, query_vector, k=k)
    return [
        {"text": texts[i], "score": d, "metadata": None, "id": i}
        for i, d in zip(ids, distances)
    ]
