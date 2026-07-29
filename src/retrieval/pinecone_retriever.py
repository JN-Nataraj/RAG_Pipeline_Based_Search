from src.vector_store import pinecone_query


def retrieve(
    query: str,
    index,
    embed_fn,
    k: int = 3,
    namespace: str = "default",
    filter: dict | None = None,
) -> list[dict]:
    """
    Retrieve the k chunks most relevant to `query` from a Pinecone index.

    What it does: embeds `query` with `embed_fn`, queries the hosted index
    via pinecone_store.query(), and normalizes the response into the same
    `{"text", "score", "metadata", "id"}` shape the other retrievers return.
    Text comes out of `metadata["text"]` — pinecone_store.build() stores it
    there automatically, since Pinecone (unlike Chroma) has no native
    document field of its own.

    `embed_fn` must be the exact function used to embed the corpus this
    index was built from — block 3's iron rule applies here too, with an
    extra wrinkle: Pinecone requires the query vector's dimension to exactly
    match the index's configured `dimension`, so a mismatched embedder fails
    immediately with a dimension error rather than silently returning junk.

    Tradeoff: `filter` gives metadata filtering like Chroma's `where`, plus
    `namespace` isolation (useful for multi-tenant separation), but every
    call is a network round-trip to a hosted, billed service — unlike
    faiss_retriever/chroma_retriever, which run in-process for free.
    """
    query_vector = embed_fn([query])[0]
    res = pinecone_query(index, query_vector, k=k, namespace=namespace, filter=filter)
    return [
        {"text": m.metadata.get("text", ""), "score": m.score, "metadata": m.metadata, "id": m.id}
        for m in res.matches
    ]
