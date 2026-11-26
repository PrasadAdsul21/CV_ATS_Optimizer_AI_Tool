"""
document/docx_reader.py
DOCX text extraction using python-docx.
Preserves paragraph structure and extracts table content.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from utils.logger import get_logger
from utils.text_cleaner import clean_text

logger = get_logger(__name__)


@dataclass
class DOCXExtractionResult:
    file_path: Path
    raw_text: str
    paragraphs: list[str] = field(default_factory=list)
    table_text: list[str] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def extract_docx(file_path: str | Path) -> DOCXExtractionResult:
    """
    Extract text from a DOCX file using python-docx.

    Args:
        file_path: Path to the DOCX file.

    Returns:
        DOCXExtractionResult with structured text content.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a valid DOCX.
    """
    try:
        from docx import Document
        from docx.oxml.ns import qn
    except ImportError as exc:
        raise ImportError(
            "python-docx is not installed. Run: pip install python-docx"
        ) from exc

    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"DOCX file not found: {path}")
    if path.suffix.lower() not in (".docx", ".doc"):
        raise ValueError(f"Expected a .docx file, got: {path.suffix}")

    logger.info("Extracting DOCX: %s", path)
    warnings: list[str] = []

    try:
        doc = Document(str(path))
    except Exception as exc:
        raise ValueError(f"Could not open DOCX '{path}': {exc}") from exc

    paragraphs: list[str] = []
    headings: list[str] = []

    for para in doc.paragraphs:
        text = clean_text(para.text)
        if not text:
            continue
        paragraphs.append(text)
        style_name = para.style.name.lower() if para.style else ""
        if "heading" in style_name:
            headings.append(text)

    # Extract table content (ATS-hostile but we still read it for analysis)
    table_texts: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            row_cells = [clean_text(cell.text) for cell in row.cells if cell.text.strip()]
            if row_cells:
                table_texts.append(" | ".join(row_cells))

    if table_texts:
        warnings.append(
            "This DOCX contains tables. While we extract the content, "
            "note that many ATS systems cannot parse table-based CV layouts correctly."
        )

    full_text_parts = paragraphs + table_texts
    full_text = "\n".join(full_text_parts)

    logger.info(
        "DOCX extracted: %d paragraphs, %d table rows, %d headings",
        len(paragraphs), len(table_texts), len(headings)
    )

    return DOCXExtractionResult(
        file_path=path,
        raw_text=full_text,
        paragraphs=paragraphs,
        table_text=table_texts,
        headings=headings,
        warnings=warnings,
    )
