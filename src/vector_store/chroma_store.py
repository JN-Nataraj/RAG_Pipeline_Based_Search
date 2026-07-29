import chromadb
from chromadb.api.models.Collection import Collection


def build(
    texts: list[str],
    vectors: list[list[float]],
    metadatas: list[dict] | None = None,
    ids: list[str] | None = None,
    collection_name: str = "knowledge_base",
    persist_dir: str | None = None,
) -> Collection:
    """
    Build a Chroma collection — the same HNSW ANN core as faiss_store.build_hnsw,
    wrapped in an embedded database with documents, metadata, and persistence.

    What it does: stores each vector alongside its source text and metadata in
    one collection, indexed internally with HNSW. Pass `persist_dir` to write
    to disk (survives process restart); omit it for an in-memory collection
    that disappears when the process exits.

    Tradeoff: zero infrastructure to run (no server), plus metadata filtering
    and persistence that raw FAISS doesn't give you — the trade is that it's
    still a single-process embedded database, not built for concurrent access
    from many machines at production scale.

    Differs from faiss_store: FAISS returns a bare index over vectors only —
    you track ids/texts/metadata yourself. Chroma stores all three together
    and gives you `where` filters (e.g. `{"topic": "billing"}`) at query time.

    Differs from pinecone_store: same embedded-DB ergonomics, but self-hosted
    (in-process or on-disk) with no hosted cost or network dependency, versus
    Pinecone's managed, serverless, pay-for-what-you-use infrastructure.

    `vectors` must come from the same embedding model at both build and query
    time — Chroma does not embed anything for you here; it only indexes
    whatever vectors you supply.
    """
    ids = ids or [f"doc-{i}" for i in range(len(texts))]
    client = (
        chromadb.PersistentClient(path=persist_dir)
        if persist_dir
        else chromadb.Client()
    )
    collection = client.get_or_create_collection(
        collection_name, metadata={"hnsw:space": "cosine"}
    )
    collection.add(embeddings=vectors, documents=texts, metadatas=metadatas, ids=ids)
    return collection


def reopen(persist_dir: str, collection_name: str = "knowledge_base") -> Collection:
    """
    Reconnect to a Chroma collection previously written with `persist_dir` set.

    Proves persistence actually works: a fresh client pointed at the same
    directory sees the same data without re-adding anything.
    """
    return chromadb.PersistentClient(path=persist_dir).get_collection(collection_name)


def query(
    collection: Collection,
    query_vector: list[float],
    k: int = 3,
    where: dict | None = None,
):
    """
    Query a Chroma collection for its k nearest documents to `query_vector`.

    This is here only to sanity-check that build()/reopen() actually indexed
    data correctly — it is not the block's retrieval interface. A dedicated
    retrieval module (query embedding, ranking, filtering strategy) is a
    later, separate block.
    """
    return collection.query(query_embeddings=[query_vector], n_results=k, where=where)
