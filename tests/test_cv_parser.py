"""tests/test_cv_parser.py — Tests for core/cv_parser.py"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from core.cv_parser import (
    detect_sections,
    _extract_contact,
    _extract_skills_heuristic,
    CVProfile,
)


class TestDetectSections:
    def test_detects_experience(self, sample_cv_text):
        sections = detect_sections(sample_cv_text)
        assert "experience" in sections

    def test_detects_skills(self, sample_cv_text):
        assert "skills" in detect_sections(sample_cv_text)

    def test_detects_education(self, sample_cv_text):
        assert "education" in detect_sections(sample_cv_text)

    def test_detects_summary(self, sample_cv_text):
        assert "summary" in detect_sections(sample_cv_text)

    def test_no_sections_in_empty(self):
        assert detect_sections("") == []

    def test_case_insensitive(self):
        assert "skills" in detect_sections("SKILLS\nPython, Java")


class TestExtractContact:
    def test_email(self, sample_cv_text):
        contact = _extract_contact(sample_cv_text)
        assert contact["email"] == "john.doe@example.com"

    def test_linkedin(self, sample_cv_text):
        contact = _extract_contact(sample_cv_text)
        assert "linkedin.com/in/johndoe" in contact["linkedin"]

    def test_no_contact(self):
        contact = _extract_contact("No contact info here.")
        assert contact["email"] == ""
        assert contact["phone"] == ""
        assert contact["linkedin"] == ""


class TestExtractSkillsHeuristic:
    def test_finds_python(self, sample_cv_text):
        skills = _extract_skills_heuristic(sample_cv_text)
        assert any("Python" in s for s in skills)

    def test_finds_docker(self, sample_cv_text):
        skills = _extract_skills_heuristic(sample_cv_text)
        assert any("Docker" in s for s in skills)

    def test_returns_sorted_list(self, sample_cv_text):
        skills = _extract_skills_heuristic(sample_cv_text)
        assert skills == sorted(skills, key=str.lower)

    def test_empty_text(self):
        assert _extract_skills_heuristic("") == []


class TestParseCVIntegration:
    def test_parse_pdf(self, tmp_path, sample_cv_text):
        """Integration test: mock PDF reader and verify CVProfile returned."""
        pdf_path = tmp_path / "cv.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        mock_result = MagicMock()
        mock_result.raw_text = sample_cv_text
        mock_result.warnings = []

        with patch("core.cv_parser.extract_pdf", return_value=mock_result):
            from core.cv_parser import parse_cv
            profile = parse_cv(pdf_path)

        assert isinstance(profile, CVProfile)
        assert "experience" in profile.detected_sections
        assert profile.email == "john.doe@example.com"
        assert len(profile.skills) > 0
        assert profile.llm_structured is False

    def test_parse_docx(self, tmp_path, sample_cv_text):
        """Integration test: mock DOCX reader and verify CVProfile returned."""
        try:
            from docx import Document
            doc = Document()
            doc.add_paragraph("Test CV")
            docx_path = tmp_path / "cv.docx"
            doc.save(str(docx_path))
        except ImportError:
            pytest.skip("python-docx not installed")

        mock_result = MagicMock()
        mock_result.raw_text = sample_cv_text
        mock_result.warnings = []

        with patch("core.cv_parser.extract_docx", return_value=mock_result):
            from core.cv_parser import parse_cv
            profile = parse_cv(docx_path)

        assert isinstance(profile, CVProfile)
        assert len(profile.skills) > 0

    def test_unsupported_format_raises(self, tmp_path):
        from core.cv_parser import parse_cv
        p = tmp_path / "cv.txt"
        p.write_text("plain text")
        with pytest.raises(ValueError, match="Unsupported"):
            parse_cv(p)

    def test_structure_cv_with_llm(self, tmp_path, sample_cv_text):
        from core.cv_parser import parse_cv, structure_cv_with_llm

        pdf_path = tmp_path / "cv.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")
        mock_result = MagicMock()
        mock_result.raw_text = sample_cv_text
        mock_result.warnings = []

        mock_llm = MagicMock()
        mock_llm.chat_json.return_value = {
            "full_name": "John Doe",
            "email": "john.doe@example.com",
            "phone": "+44 7700 900000",
            "linkedin": "linkedin.com/in/johndoe",
            "summary": "Experienced software engineer with 8 years in Python.",
            "experience": [
                {
                    "title": "Senior Software Engineer",
                    "company": "Acme Corp",
                    "duration": "2019 - 2024",
                    "bullets": ["Led migration to microservices"],
                }
            ],
            "skills": ["Python", "Kubernetes", "Apache Kafka"],
            "education": [{"degree": "BSc Computer Science", "institution": "University of London", "year": "2016"}],
            "certifications": ["AWS Certified Solutions Architect - Associate (2022)"],
            "projects": [{"name": "Data Pipeline", "description": "ETL pipeline processing 10M records daily"}],
            "achievements": ["Reduced deployment time by 40%"],
        }

        with patch("core.cv_parser.extract_pdf", return_value=mock_result):
            base = parse_cv(pdf_path)
        structured = structure_cv_with_llm(base, llm_client=mock_llm)

        assert structured.llm_structured is True
        assert structured.full_name == "John Doe"
        assert len(structured.experience) == 1
        assert "Apache Kafka" in structured.skills
        assert "Docker" in structured.skills  # preserved from heuristic merge
