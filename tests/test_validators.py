"""tests/test_validators.py — Tests for utils/validators.py"""
from __future__ import annotations

from pathlib import Path

import pytest

from utils.validators import (
    validate_file_path,
    validate_non_empty_string,
    validate_against_schema,
    assert_valid,
)


class TestValidateFilePath:
    def test_valid_pdf(self, tmp_path):
        p = tmp_path / "cv.pdf"
        p.write_bytes(b"%PDF")
        result = validate_file_path(p, (".pdf", ".docx"))
        assert result == p.resolve()

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            validate_file_path(tmp_path / "missing.pdf", (".pdf",))

    def test_wrong_extension_raises(self, tmp_path):
        p = tmp_path / "file.txt"
        p.write_text("hello")
        with pytest.raises(ValueError, match="Unsupported file type"):
            validate_file_path(p, (".pdf", ".docx"))

    def test_directory_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not a file"):
            validate_file_path(tmp_path, (".pdf",))


class TestValidateNonEmptyString:
    def test_valid_string(self):
        assert validate_non_empty_string("  hello  ", "field") == "hello"

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            validate_non_empty_string("   ", "field")

    def test_non_string_raises(self):
        with pytest.raises(ValueError):
            validate_non_empty_string(None, "field")


class TestSchemaValidation:
    def test_valid_ats_score(self):
        data = {
            "overall_score": 72.5,
            "disclaimer": "Internal estimate only.",
            "categories": {
                "keyword_coverage": {
                    "score": 80.0, "weight": 0.30, "weighted": 24.0,
                    "explanation": "Good keyword match."
                },
                "skills_match": {
                    "score": 70.0, "weight": 0.25, "weighted": 17.5,
                    "explanation": "Most skills matched."
                },
                "role_title_alignment": {
                    "score": 60.0, "weight": 0.15, "weighted": 9.0,
                    "explanation": "Partial title match."
                },
                "experience_alignment": {
                    "score": 75.0, "weight": 0.15, "weighted": 11.25,
                    "explanation": "Experience aligns."
                },
                "structural_completeness": {
                    "score": 90.0, "weight": 0.10, "weighted": 9.0,
                    "explanation": "All sections present."
                },
                "formatting_signals": {
                    "score": 95.0, "weight": 0.05, "weighted": 4.75,
                    "explanation": "No tables detected."
                }
            },
            "scored_at": "2026-11-25T19:00:00"
        }
        errors = validate_against_schema(data, "ats_score")
        assert errors == []

    def test_invalid_score_range(self):
        data = {
            "overall_score": 150,  # > 100
            "disclaimer": "test",
            "categories": {}
        }
        errors = validate_against_schema(data, "ats_score")
        assert any("150" in e or "maximum" in e for e in errors)
