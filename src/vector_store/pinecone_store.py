import os
import time


def build(
    texts: list[str],
    vectors: list[list[float]],
    metadatas: list[dict] | None = None,
    ids: list[str] | None = None,
    index_name: str = "rag-demo",
    namespace: str = "default",
    dimension: int = 1536,
):
    """
    Create a Pinecone serverless index and upsert vectors into it.

    What it does: Pinecone owns the infrastructure entirely — no library to
    tune, no process to run locally. `create_index` provisions a hosted,
    serverless index; `upsert` writes (id, vector, metadata) tuples into a
    `namespace` (an isolated partition within the index, useful for
    per-tenant or per-project separation).

    Tradeoff: zero ops and scales to production traffic without any
    capacity planning, but it's a real hosted resource — it costs money and
    ties the pipeline to a specific vendor's API, unlike FAISS (free,
    in-process) or Chroma (free, self-hosted).

    Differs from faiss_store/chroma_store: those run wherever your code runs;
    this reaches out over the network to a managed service. Returns `None` if
    `PINECONE_API_KEY` isn't set, so callers can skip live calls in
    environments without a key — mirrors the reference notebook's own gate.

    Serverless indexes are eventually consistent: a vector upserted now may
    not be immediately visible to a query. Callers that need to query right
    after building should poll `describe_index_stats()` until the count
    reflects what was upserted, as the verify script does.
    """
    if not os.getenv("PINECONE_API_KEY"):
        return None

    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    index = pc.Index(index_name)

    ids = ids or [f"doc-{i}" for i in range(len(texts))]
    metadatas = metadatas or [{} for _ in texts]
    # Pinecone has no native "document" field like Chroma — the only way to get
    # chunk text back at query time is to carry it in metadata ourselves.
    metadatas = [{**meta, "text": text} for meta, text in zip(metadatas, texts)]
    index.upsert(
        vectors=list(zip(ids, vectors, metadatas)),
        namespace=namespace,
    )
    return index


def wait_until_ready(index, namespace: str, expected_count: int, timeout_s: int = 30) -> bool:
    """
    Poll a just-upserted Pinecone index until its vectors are queryable.

    Serverless upserts are eventually consistent, so a query issued
    immediately after `build()` can return stale (empty) results. This polls
    `describe_index_stats()` until the namespace's vector count catches up.
    """
    for _ in range(timeout_s):
        stats = index.describe_index_stats().namespaces.get(namespace)
        if stats and stats.vector_count >= expected_count:
            return True
        time.sleep(1)
    return False


def query(index, query_vector: list[float], k: int = 3, namespace: str = "default", filter: dict | None = None):
    """
    Query a Pinecone index for its k nearest vectors to `query_vector`.

    Here only to sanity-check that build() actually indexed data on the
    hosted service — not the block's retrieval interface (see chroma_store.query).
    """
    return index.query(
        vector=query_vector, top_k=k, include_metadata=True, filter=filter, namespace=namespace
    )


def delete_index(index_name: str) -> None:
    """
    Delete a Pinecone index, tearing down the hosted resource it created.

    Always clean up after a demo/verify run — an un-deleted serverless index
    keeps costing money and counts against account index limits.
    """
    if not os.getenv("PINECONE_API_KEY"):
        return
    from pinecone import Pinecone

    Pinecone(api_key=os.environ["PINECONE_API_KEY"]).delete_index(index_name)
