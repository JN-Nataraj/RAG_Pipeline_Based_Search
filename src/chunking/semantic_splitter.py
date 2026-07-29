from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.schema import BaseNode, Document


def chunk(
    docs: list[Document],
    embed_model: BaseEmbedding,
    buffer_size: int = 1,
    breakpoint_percentile_threshold: int = 95,
) -> list[BaseNode]:
    """
    Split documents at semantic meaning boundaries using embedding similarity.

    What it does: embeds every sentence (in groups of `buffer_size` for context),
    computes cosine similarity between adjacent sentence groups, and places a
    split wherever similarity drops below the `breakpoint_percentile_threshold`
    percentile — i.e., where the topic meaningfully shifts. Higher threshold =
    fewer, larger chunks; lower threshold = more, smaller chunks.

    Tradeoff: produces the most semantically coherent chunks of any strategy —
    each chunk covers one idea. The cost is real: it calls the embedding model
    once per sentence at parse time, making ingestion slow and non-free. The
    chunk count and sizes are variable and hard to predict in advance.

    Requires `embed_model` to be passed in explicitly — the caller decides which
    embedding model to use. This keeps the chunker decoupled from any specific
    model and allows the same chunker to be reused with a local (sentence-
    transformers) or cloud (OpenAI) model.

    Differs from SentenceSplitter (strategy 2): that one splits at sentence
    boundaries regardless of topic; this one splits at topic boundaries
    regardless of sentence count.
    """
    parser = SemanticSplitterNodeParser(
        embed_model=embed_model,
        buffer_size=buffer_size,
        breakpoint_percentile_threshold=breakpoint_percentile_threshold,
    )
    return parser.get_nodes_from_documents(docs)
