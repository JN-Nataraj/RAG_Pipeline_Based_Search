from langchain_openai import OpenAIEmbeddings


def embed(
    texts: list[str],
    model: str = "text-embedding-3-small",
    dimensions: int | None = None,
) -> list[list[float]]:
    """
    Embed text using OpenAI's managed API.

    What it does: sends texts to OpenAI and gets back dense vectors — 1536 dims
    for `text-embedding-3-small`, 3072 for `text-embedding-3-large`. Passing
    `dimensions` truncates a `-3-large` vector (Matryoshka-style) to a smaller
    size, trading a little quality for less storage/RAM in the vector DB.

    Tradeoff: no local compute or model download, an 8191-token context window
    (long documents aren't silently truncated), and strong multilingual
    behavior out of the box. The cost is a per-call API dependency: it's not
    free, requires network access and OPENAI_API_KEY, and adds latency.

    Differs from the local embedder (sentence-transformers): that one runs
    on-device for free with no network call, but has a much smaller context
    window (truncates long text) and needs the right model picked explicitly
    for multilingual coverage.

    The embeddings returned here only make sense compared against other
    embeddings from this *same* model — mixing models (even at equal
    dimensions) breaks retrieval, since each model's vector space means
    something different.
    """
    client = OpenAIEmbeddings(model=model, dimensions=dimensions)
    return client.embed_documents(texts)
