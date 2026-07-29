import numpy as np
import faiss


def _as_matrix(vectors: list[list[float]]) -> np.ndarray:
    return np.asarray(vectors, dtype="float32")


def build_flat(vectors: list[list[float]]) -> faiss.Index:
    """
    Build an exact (brute-force) FAISS index.

    What it does: compares a query against every stored vector — no
    approximation, no index structure to tune. This is the ground truth every
    ANN index below is measured against.

    Tradeoff: 100% recall by definition, but search time scales linearly with
    the number of vectors. Fine at thousands of vectors, too slow at millions.

    Differs from HNSW/IVF below: those trade a little recall for much faster
    search at scale by approximating instead of scanning everything.
    """
    xb = _as_matrix(vectors)
    index = faiss.IndexFlatL2(xb.shape[1])
    index.add(xb)
    return index


def build_hnsw(
    vectors: list[list[float]],
    M: int = 32,
    ef_construction: int = 200,
    ef_search: int = 64,
) -> faiss.Index:
    """
    Build an HNSW (Hierarchical Navigable Small World) ANN index.

    What it does: builds a layered proximity graph at index time (`M` =
    neighbors per node, `ef_construction` = build-time thoroughness), then
    greedily walks the graph toward the query at search time. `ef_search`
    controls how widely that walk explores — higher = more recall, slower.

    Tradeoff: strong recall-per-millisecond on most real corpora, which is
    why most vector databases (including Chroma) use HNSW as their default
    ANN core. The index itself uses more memory than IVF for the same corpus,
    since every vector carries graph edges.

    Differs from IVF below: HNSW searches a graph; IVF searches a small
    number of clusters. HNSW usually wins on recall/speed, IVF is cheaper to
    build and update incrementally.
    """
    xb = _as_matrix(vectors)
    index = faiss.IndexHNSWFlat(xb.shape[1], M)
    index.hnsw.efConstruction = ef_construction
    index.add(xb)
    index.hnsw.efSearch = ef_search
    return index


def build_ivf(
    vectors: list[list[float]],
    nlist: int = 256,
    nprobe: int = 16,
) -> faiss.Index:
    """
    Build an IVF (Inverted File) ANN index.

    What it does: partitions vectors into `nlist` clusters (Voronoi cells) via
    a `train()` step, then at search time only scans the `nprobe` clusters
    closest to the query instead of the whole dataset. Higher `nprobe` = more
    clusters checked = more recall, slower.

    Tradeoff: needs enough training vectors to learn good cluster centroids,
    and recall degrades sharply if `nprobe` is set too low relative to
    `nlist` (a query can miss its true nearest neighbor entirely if it falls
    in a cluster that wasn't probed). Cheaper to build and update than HNSW.

    Differs from HNSW above: coarser approximation (whole clusters skipped
    vs. graph-guided search), generally needs a higher `nprobe`/`efSearch`
    ratio to match HNSW's recall at the same corpus size.
    """
    xb = _as_matrix(vectors)
    quantizer = faiss.IndexFlatL2(xb.shape[1])
    index = faiss.IndexIVFFlat(quantizer, xb.shape[1], nlist)
    index.train(xb)
    index.add(xb)
    index.nprobe = nprobe
    return index


def search(index: faiss.Index, query_vector: list[float], k: int = 10):
    """
    Search a FAISS index for the k nearest vectors.

    Returns (ids, distances) — ids are row positions into whatever vector
    list was passed to build_*(), since raw FAISS stores no text or metadata.
    Mapping an id back to a chunk is the caller's responsibility, unlike
    Chroma/Pinecone which store the document alongside its vector.
    """
    q = _as_matrix([query_vector])
    distances, ids = index.search(q, k)
    return ids[0].tolist(), distances[0].tolist()
