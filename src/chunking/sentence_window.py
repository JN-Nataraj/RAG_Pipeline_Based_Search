from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.schema import BaseNode, Document


def chunk(
    docs: list[Document],
    window_size: int = 2,
    window_metadata_key: str = "window",
    original_text_metadata_key: str = "original_text",
) -> list[BaseNode]:
    """
    Split documents into individual sentences, each carrying a window of
    surrounding sentences in its metadata.

    What it does: each node contains exactly one sentence as its text (what the
    embedder sees and what gets matched during retrieval), but its metadata also
    stores `window_size` sentences on either side under `window_metadata_key`.
    At generation time, the LLM reads the wider window, not just the matched
    sentence — getting context without polluting the embedding.

    Tradeoff: retrieval precision is high (single-sentence granularity means a
    very specific piece of text is matched) while generation quality stays high
    (the LLM receives enough context). The downside is more nodes to store and
    index than any other strategy, and the window is a fixed token radius rather
    than a semantic one — two sentences on different topics can still appear in
    the same window.

    The `window` and `original_text` metadata keys are what the retrieval block
    (Block 5) will use when expanding results before passing them to the LLM.
    This chunker just produces the nodes — the expansion happens at retrieval.

    Differs from SentenceSplitter (strategy 2): that one produces multi-sentence
    chunks; this one indexes single sentences but stores context in metadata.
    """
    parser = SentenceWindowNodeParser.from_defaults(
        window_size=window_size,
        window_metadata_key=window_metadata_key,
        original_text_metadata_key=original_text_metadata_key,
    )
    return parser.get_nodes_from_documents(docs)
