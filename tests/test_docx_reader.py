"""tests/test_docx_reader.py — Tests for document/docx_reader.py"""
from __future__ import annotations

import pytest


class TestExtractDOCX:
    def test_missing_file_raises(self, tmp_path):
        from document.docx_reader import extract_docx
        with pytest.raises(FileNotFoundError):
            extract_docx(tmp_path / "missing.docx")

    def test_wrong_extension_raises(self, tmp_path):
        from document.docx_reader import extract_docx
        p = tmp_path / "file.txt"
        p.write_text("hello")
        with pytest.raises(ValueError, match=".docx"):
            extract_docx(p)

    def test_successful_extraction(self, tmp_path, sample_cv_text):
        try:
            from docx import Document
        except ImportError:
            pytest.skip("python-docx not installed")

        doc = Document()
        for line in sample_cv_text.strip().split("\n"):
            if line.strip():
                doc.add_paragraph(line.strip())

        docx_path = tmp_path / "cv.docx"
        doc.save(str(docx_path))

        from document.docx_reader import extract_docx
        result = extract_docx(docx_path)

        assert len(result.raw_text) > 0
        assert "john.doe@example.com" in result.raw_text
        assert "Python" in result.raw_text

    def test_table_warning(self, tmp_path):
        try:
            from docx import Document
        except ImportError:
            pytest.skip("python-docx not installed")

        doc = Document()
        doc.add_paragraph("John Doe")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Python"
        table.cell(0, 1).text = "5 years"
        table.cell(1, 0).text = "AWS"
        table.cell(1, 1).text = "3 years"

        docx_path = tmp_path / "table_cv.docx"
        doc.save(str(docx_path))

        from document.docx_reader import extract_docx
        result = extract_docx(docx_path)

        assert any("table" in w.lower() for w in result.warnings)
        assert "Python" in result.raw_text
