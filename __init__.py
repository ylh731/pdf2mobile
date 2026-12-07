"""
pdf2mobile - Universal automated PDF-to-mobile/tablet large-font converter.
Supports native vector PDFs, scanned/OCR-layered PDFs, English & Chinese,
single-column, two-column, and alternating sidenote layouts with smart color preservation.
"""

__version__ = "1.0.0"

from .profiler import BookProfile, profile_pdf

__all__ = ["BookProfile", "profile_pdf", "__version__"]
