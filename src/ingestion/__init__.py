from .naive_loader import load_pdfs as load_pdfs_naive
from .layout_aware_loader import load_pdfs as load_pdfs_layout_aware

__all__ = ["load_pdfs_naive", "load_pdfs_layout_aware"]
