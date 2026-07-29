from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document


def chunk(
    docs: list[Document],
    chunk_size: int = 100,
    chunk_overlap: int = 20,
) -> list[BaseNode]:
    """
    Split documents into chunks that respect sentence boundaries.

    What it does: accumulates sentences until adding the next one would exceed
    `chunk_size` tokens, then starts a new chunk. The overlap repeats the last
    `chunk_overlap` tokens across the boundary so context isn't severed.

    Tradeoff: every chunk starts and ends on a complete sentence, so the text
    fed to the embedder is coherent. This makes it the standard default for
    most RAG pipelines — better than TokenTextSplitter for retrieval quality,
    cheaper than SemanticSplitter (no embedding calls needed).

    The downside: sentence boundaries are structural but not semantic. Two
    adjacent sentences about different topics land in the same chunk if they
    fit inside `chunk_size`; a long paragraph on one topic may be split at an
    arbitrary sentence mid-argument.

    Differs from TokenTextSplitter (strategy 1): that one cuts at a token count
    regardless of sentence boundaries. Differs from SemanticSplitter (strategy 3):
    that one splits wherever meaning shifts, using embedding similarity — smarter
    but requires an embedding model at parse time.
    """
    parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return parser.get_nodes_from_documents(docs)
