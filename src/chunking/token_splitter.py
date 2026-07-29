from llama_index.core.node_parser import TokenTextSplitter
from llama_index.core.schema import BaseNode, Document


def chunk(
    docs: list[Document],
    chunk_size: int = 80,
    chunk_overlap: int = 10,
) -> list[BaseNode]:
    """
    Split documents into fixed-size token chunks.

    What it does: counts tokens (via the model's tokenizer) and cuts the text
    every `chunk_size` tokens, with `chunk_overlap` tokens of repetition at each
    boundary so a sentence split across two chunks is partially present in both.

    Tradeoff: deterministic and fast — no embeddings, no sentence detection.
    The cut falls wherever the token count lands, not at a sentence or paragraph
    boundary. A mid-sentence split produces a chunk that starts in the middle of
    a thought, which degrades retrieval precision. Good as a baseline to compare
    against smarter strategies.

    Differs from SentenceSplitter (strategy 2): that one waits for a sentence
    boundary before cutting, so chunks always start and end on complete sentences.
    TokenTextSplitter cuts blind.
    """
    parser = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return parser.get_nodes_from_documents(docs)
