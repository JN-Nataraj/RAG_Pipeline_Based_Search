from .openai_embedder import embed as embed_openai
from .local_embedder import embed as embed_local

__all__ = [
    "embed_openai",
    "embed_local",
]
