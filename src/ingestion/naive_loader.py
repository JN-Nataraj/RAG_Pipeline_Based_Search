from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document


def load_pdfs(paths: list[Path]) -> list[Document]:
    """
    Load PDFs using SimpleDirectoryReader (LlamaIndex's built-in PDFReader).

    Each page becomes a separate Document. A 12-page PDF returns 12 Documents.
    Metadata (file_name, file_path, page_label) is set automatically.

    Tradeoff: fast with no extra dependencies, but table structure is lost —
    rows and columns are flattened into a sequence of values with no delimiters.
    Acceptable for prose-heavy text, degrades for PDFs where tables carry meaning.
    """
    return SimpleDirectoryReader(
        input_files=[str(p) for p in paths]
    ).load_data()
