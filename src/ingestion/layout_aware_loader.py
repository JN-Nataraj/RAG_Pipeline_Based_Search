from pathlib import Path

import pymupdf4llm
from llama_index.core.schema import Document


def load_pdfs(paths: list[Path]) -> list[Document]:
    """
    Load PDFs using pymupdf4llm, which uses PyMuPDF's layout analysis to
    reconstruct visual structure as Markdown.

    Returns one Document per PDF (not per page). Tables become |col|col| grids,
    bold text survives, multi-column layouts are linearized correctly.

    Tradeoff: slower than naive, and one Document per PDF means downstream
    chunking must work with longer texts — but this is beneficial since chunking
    can now respect document structure rather than arbitrary page boundaries.
    Does NOT do OCR; relies on embedded text in the PDF.
    """
    docs = []
    for path in paths:
        path = Path(path)
        md_text = pymupdf4llm.to_markdown(str(path))
        docs.append(Document(
            text=md_text,
            metadata={
                "file_name": path.name,
                "file_path": str(path),
                "via": "pymupdf4llm",
            },
        ))
    return docs
