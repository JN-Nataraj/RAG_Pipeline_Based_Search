from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import BaseNode, Document


def chunk(docs: list[Document]) -> list[BaseNode]:
    """
    Split Markdown documents at header boundaries (#, ##, ###).

    What it does: reads Markdown structure and creates one node per section,
    where sections are delimited by headers. A document with 10 headers
    produces 10 nodes, each containing the header and all body text below it
    until the next header of equal or higher level.

    This pairs naturally with the layout-aware PDF loader (Block 1's
    `layout_aware_loader`), which converts PDFs to Markdown — preserving
    section headers from the original document structure. Combined, these two
    give you chunks that align with actual document sections (Introduction,
    Methods, Results) rather than arbitrary token windows.

    Tradeoff: chunk sizes are completely determined by the document's own
    structure. A short section produces a tiny node; a long section produces
    a huge one. Works beautifully on well-structured documents; produces
    uneven chunks on documents with few or irregular headers.

    Differs from token/sentence splitters: those ignore document structure
    entirely. This one uses it as the only signal.
    """
    parser = MarkdownNodeParser()
    return parser.get_nodes_from_documents(docs)
