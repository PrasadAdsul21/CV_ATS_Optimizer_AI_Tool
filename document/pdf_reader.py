"""
document/pdf_reader.py
PDF text extraction using PyMuPDF (fitz).
Preserves reading order across columns; warns on scanned/image-only PDFs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from utils.logger import get_logger
from utils.text_cleaner import clean_text

logger = get_logger(__name__)


@dataclass
class PDFExtractionResult:
    file_path: Path
    page_count: int
    raw_text: str                    # full concatenated text
    pages: list[str] = field(default_factory=list)   # per-page text
    is_scanned: bool = False         # True if no text layer detected
    warnings: list[str] = field(default_factory=list)


def extract_pdf(file_path: str | Path) -> PDFExtractionResult:
    """
    Extract text from a PDF file using PyMuPDF.

    Args:
        file_path: Path to the PDF file.

    Returns:
        PDFExtractionResult with text content and metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a valid PDF.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF is not installed. Run: pip install PyMuPDF"
        ) from exc

    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    logger.info("Extracting PDF: %s", path)
    warnings: list[str] = []

    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ValueError(f"Could not open PDF '{path}': {exc}") from exc

    pages: list[str] = []
    total_chars = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        # Use "text" for single-column; "blocks" sort gives better multi-column order
        text = page.get_text("text", sort=True)  # sort=True: reading-order sort
        cleaned = clean_text(text)
        pages.append(cleaned)
        total_chars += len(cleaned)

    doc.close()

    is_scanned = total_chars < 50 and len(pages) > 0
    if is_scanned:
        warnings.append(
            "This PDF appears to be scanned (image-only). "
            "Text extraction may be incomplete. "
            "Consider providing a text-based PDF or DOCX version."
        )
        logger.warning("Scanned PDF detected: %s", path)

    full_text = "\n\n".join(p for p in pages if p.strip())

    logger.info(
        "PDF extracted: %d pages, %d chars, scanned=%s",
        len(pages), len(full_text), is_scanned
    )

    return PDFExtractionResult(
        file_path=path,
        page_count=len(pages),
        raw_text=full_text,
        pages=pages,
        is_scanned=is_scanned,
        warnings=warnings,
    )
