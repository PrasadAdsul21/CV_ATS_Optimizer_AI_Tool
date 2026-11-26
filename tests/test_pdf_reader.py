"""tests/test_pdf_reader.py — Tests for document/pdf_reader.py"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest


class TestExtractPDF:
    def test_missing_file_raises(self, tmp_path):
        from document.pdf_reader import extract_pdf
        with pytest.raises(FileNotFoundError):
            extract_pdf(tmp_path / "missing.pdf")

    def test_wrong_extension_raises(self, tmp_path):
        from document.pdf_reader import extract_pdf
        p = tmp_path / "file.txt"
        p.write_text("hello")
        with pytest.raises(ValueError, match=".pdf"):
            extract_pdf(p)

    def test_successful_extraction(self, tmp_path):
        """Mock fitz.open to test extraction logic without a real PDF."""
        try:
            import fitz
        except ImportError:
            pytest.skip("PyMuPDF not installed")

        # Create a minimal real PDF using reportlab if available, else skip
        try:
            from reportlab.pdfgen import canvas
            pdf_path = tmp_path / "test.pdf"
            c = canvas.Canvas(str(pdf_path))
            # Write enough text so it exceeds the scanned-PDF threshold
            long_text = "John Doe Senior Software Engineer Python AWS Docker Kubernetes " * 3
            c.drawString(72, 720, long_text)
            c.save()

            from document.pdf_reader import extract_pdf
            result = extract_pdf(pdf_path)
            assert result.page_count >= 1
            assert len(result.raw_text) > 0
            assert result.is_scanned is False
        except ImportError:
            pytest.skip("reportlab not installed")

    def test_scanned_pdf_warning(self, tmp_path):
        """Simulate a scanned PDF (no text layer)."""
        try:
            import fitz
        except ImportError:
            pytest.skip("PyMuPDF not installed")

        mock_page = MagicMock()
        mock_page.get_text.return_value = ""  # no text
        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=2)
        mock_doc.__iter__ = MagicMock(return_value=iter([mock_page, mock_page]))
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)

        pdf_path = tmp_path / "scanned.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch("fitz.open", return_value=mock_doc):
            from document.pdf_reader import extract_pdf
            result = extract_pdf(pdf_path)

        assert result.is_scanned is True
        assert len(result.warnings) > 0
