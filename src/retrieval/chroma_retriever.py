from chromadb.api.models.Collection import Collection

from src.vector_store import chroma_query


def retrieve(
    query: str,
    collection: Collection,
    embed_fn,
    k: int = 3,
    where: dict | None = None,
) -> list[dict]:
    """
    Retrieve the k chunks most relevant to `query` from a Chroma collection.

    What it does: embeds `query` with `embed_fn`, hands the vector to
    Chroma's HNSW index via chroma_store.query(), and normalizes Chroma's
    parallel-list response into a flat list of
    `{"text", "score", "metadata", "id"}` dicts — the shape every retriever
    in this module returns, regardless of backend.

    `embed_fn` must be the exact function used to embed the corpus this
    collection was built from (e.g. `src.embedding.embed_openai`) — this is
    block 3's iron rule: index-time and query-time embeddings must come from
    the same model, or "nearest neighbor" stops meaning anything.

    Tradeoff: `where` gives free metadata filtering (e.g. restrict to one
    topic or year) as part of the same call, something faiss_retriever can't
    do without filtering the results yourself afterward.

    Differs from faiss_retriever: Chroma stores text/metadata alongside the
    vector, so no separate texts list needs to be carried by the caller.
    Differs from pinecone_retriever: everything here runs locally/in-process,
    no network call or hosted cost.
    """
    query_vector = embed_fn([query])[0]
    res = chroma_query(collection, query_vector, k=k, where=where)
    return [
        {"text": text, "score": score, "metadata": meta, "id": id_}
        for text, score, meta, id_ in zip(
            res["documents"][0], res["distances"][0], res["metadatas"][0], res["ids"][0]
        )
    ]
