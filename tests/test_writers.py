"""tests/test_writers.py — Tests for document/docx_writer.py and document/pdf_writer.py"""
from __future__ import annotations

from core.cv_optimizer import OptimizedCV
from document.docx_reader import extract_docx
from document.docx_writer import write_docx
from document.pdf_reader import extract_pdf
from document.pdf_writer import write_pdf


def _sample_optimized_cv() -> OptimizedCV:
    return OptimizedCV(
        source_file="john_doe_cv.pdf",
        full_name="John Doe",
        email="john.doe@example.com",
        phone="+44 7700 900000",
        linkedin="linkedin.com/in/johndoe",
        summary="Senior Python Engineer with 8 years of experience building scalable REST APIs and microservices.",
        experience=[
            {
                "title": "Senior Software Engineer",
                "company": "Acme Corp",
                "duration": "2019 - 2024",
                "bullets": [
                    "Led migration to microservices using Python, FastAPI, and Kubernetes.",
                    "Automated CI/CD pipelines with GitHub Actions, cutting deploy time by 40%.",
                ],
            }
        ],
        skills=["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes", "AWS"],
        projects=[{"name": "ETL Pipeline", "description": "Processed 10M records/day with Python."}],
        education=[{"degree": "BSc Computer Science", "institution": "University of London", "year": "2016"}],
        certifications=["AWS Certified Solutions Architect"],
        achievements=["Engineering Excellence Award 2023"],
    )


def test_write_docx_creates_readable_ats_friendly_file(tmp_path):
    cv = _sample_optimized_cv()
    out = write_docx(cv, output_path=tmp_path / "opt.docx")
    assert out.exists()

    parsed = extract_docx(out)
    assert "John Doe" in parsed.raw_text
    assert "FastAPI" in parsed.raw_text
    # No ATS-hostile tables used in generated DOCX
    assert parsed.table_text == []


def test_write_pdf_creates_readable_pdf(tmp_path):
    cv = _sample_optimized_cv()
    out = write_pdf(cv, output_path=tmp_path / "opt.pdf")
    assert out.exists()

    parsed = extract_pdf(out)
    assert parsed.page_count >= 1
    assert "John Doe" in parsed.raw_text
    assert "Kubernetes" in parsed.raw_text
    assert parsed.is_scanned is False
