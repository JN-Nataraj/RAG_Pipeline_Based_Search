from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.schema import BaseNode, Document


def chunk(
    docs: list[Document],
    chunk_sizes: list[int] = [512, 256],
) -> list[BaseNode]:
    """
    Split documents into a two-level hierarchy of parent and child nodes.

    What it does: with `chunk_sizes=[400, 100]`, the text is split twice — first
    into 400-token parent chunks, then each parent is split again into 100-token
    child (leaf) nodes. The child nodes are what get embedded and indexed; if
    enough children from the same parent are retrieved, the retriever (Block 5)
    merges them back up to the parent, returning more context.

    This is the "small-to-big" pattern: embed small for precision, return big
    for context.

    Tradeoff: best of both worlds on paper — precise matching + rich context.
    In practice it requires more infrastructure: both parent and child nodes must
    be stored (use `get_leaves()` below for indexing, but keep all_nodes for the
    docstore). The AutoMergingRetriever in Block 5 handles the merge logic.

    Differs from SentenceWindowNodeParser (strategy 4): that one stores neighbors
    in metadata; this one stores parents as separate nodes in the docstore and
    merges dynamically at retrieval.
    """
    parser = HierarchicalNodeParser.from_defaults(chunk_sizes=chunk_sizes)
    return parser.get_nodes_from_documents(docs)


def get_leaves(nodes: list[BaseNode]) -> list[BaseNode]:
    """
    Extract only the leaf (child) nodes from a hierarchical node list.

    Use the leaf nodes for embedding and indexing. Keep the full `nodes` list
    in the docstore so Block 5 can merge leaves back up to their parents.
    """
    return get_leaf_nodes(nodes)
