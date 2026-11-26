"""tests/test_e2e_pipeline.py — End-to-end pipeline integration test."""
from __future__ import annotations

import hashlib
from unittest.mock import MagicMock

import numpy as np
from docx import Document

from config.settings import load_settings
from core.ats_scorer import score_cv
from core.company_researcher import analyze_company
from core.cv_optimizer import optimize_cv
from core.cv_parser import parse_cv
from core.gap_analyzer import analyze_gaps
from core.jd_extractor import analyze_jd
from core.skill_matcher import match_jd_to_cv
from document.docx_writer import write_docx
from document.pdf_writer import write_pdf
from reports import generate_json_report, generate_markdown_report
from utils.file_utils import read_json


class _E2EFakeEmbedder:
    def encode(self, sentences: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        vecs = []
        for s in sentences:
            sl = s.lower()
            if "python" in sl or "engineer" in sl:
                vecs.append([1.0, 0.0, 0.0])
            elif "kubernetes" in sl or "docker" in sl:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.array(vecs, dtype=float)


def test_full_end_to_end_pipeline(tmp_path, monkeypatch, sample_cv_text, sample_jd_text):
    monkeypatch.setenv("HF_TOKEN", "hf_test_e2e_token")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    settings = load_settings()

    # 1. Create an original DOCX CV and record its SHA-256 hash
    orig_cv_path = tmp_path / "original_cv.docx"
    doc = Document()
    for line in sample_cv_text.strip().splitlines():
        if line.strip():
            doc.add_paragraph(line.strip())
    doc.save(str(orig_cv_path))
    orig_hash = hashlib.sha256(orig_cv_path.read_bytes()).hexdigest()

    # 2. Mock HFClient responses for Company, JD, CV Structuring, and Optimization
    mock_llm = MagicMock()
    mock_llm.chat_json.side_effect = [
        # Company
        {
            "company_name": "FinScale Ltd",
            "website": "https://finscale.example.com",
            "domain": "FinTech",
            "size_estimate": "Scale-up",
            "products_services": ["Real-time Ledger"],
            "tech_environment": ["Python", "FastAPI", "PostgreSQL", "Kubernetes"],
            "culture_signals": ["Ownership"],
            "insights": "FinTech scale-up running Python microservices on Kubernetes.",
            "sources": ["https://finscale.example.com"],
        },
        # JD
        {
            "job_title": "Senior Python Engineer",
            "alt_titles": ["Backend Python Engineer"],
            "seniority_level": "Senior",
            "required_skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"],
            "preferred_skills": ["Kafka", "Terraform"],
            "responsibilities": ["Design scalable backend services"],
            "experience_years": 5,
            "education_required": "Not specified",
            "keywords": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes", "CI/CD", "REST"],
        },
        # CV Structuring
        {
            "full_name": "John Doe",
            "email": "john.doe@example.com",
            "phone": "+44 7700 900000",
            "linkedin": "linkedin.com/in/johndoe",
            "summary": "Experienced software engineer with 8 years in Python and cloud infrastructure.",
            "experience": [
                {
                    "title": "Senior Software Engineer",
                    "company": "Acme Corp",
                    "duration": "2019 - 2024",
                    "bullets": ["Led migration to microservices using Python and Kubernetes"],
                }
            ],
            "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes", "CI/CD"],
            "education": [{"degree": "BSc Computer Science", "institution": "University of London", "year": "2016"}],
            "certifications": ["AWS Certified Solutions Architect - Associate (2022)"],
            "projects": [{"name": "Data Pipeline", "description": "Built ETL pipeline with Apache Kafka and Python."}],
            "achievements": ["Reduced deployment time by 40%"],
        },
        # Optimization
        {
            "summary": "Senior Python Engineer with 8 years building REST APIs, FastAPI microservices, PostgreSQL, and Kubernetes platforms.",
            "experience": [
                {
                    "title": "Senior Software Engineer",
                    "company": "Acme Corp",
                    "duration": "2019 - 2024",
                    "bullets": [
                        "Led migration to Python and FastAPI REST microservices on Kubernetes and Docker.",
                        "Automated CI/CD pipelines, reducing deployment time by 40%.",
                    ],
                }
            ],
            "skills": ["Python", "FastAPI", "REST", "PostgreSQL", "Docker", "Kubernetes", "Terraform", "Kafka", "CI/CD"],
            "projects": [{"name": "Data Pipeline", "description": "Built ETL pipeline processing 10M records/day with Kafka and Python."}],
            "optimization_notes": ["Highlighted FastAPI, REST, Docker, and Kafka evidence in summary and bullets."],
        },
    ]

    embedder = _E2EFakeEmbedder()

    # 3. Execute full pipeline
    company, company_path, _ = analyze_company("FinScale Ltd", llm_client=mock_llm, settings=settings)
    jd, jd_path = analyze_jd(sample_jd_text, llm_client=mock_llm, settings=settings)
    cv = parse_cv(orig_cv_path, use_llm=True, llm_client=mock_llm)

    match_orig = match_jd_to_cv(jd, cv, embedder=embedder)
    score_orig = score_cv(jd, cv, match_orig, settings=settings)
    gap = analyze_gaps(jd, match_orig, score_orig)

    optimized = optimize_cv(cv, jd, gap, company=company, llm_client=mock_llm)
    opt_profile = optimized.to_cv_profile()
    match_opt = match_jd_to_cv(jd, opt_profile, embedder=embedder)
    score_opt = score_cv(jd, opt_profile, match_opt, settings=settings)

    docx_out = write_docx(optimized, settings=settings)
    pdf_out = write_pdf(optimized, settings=settings)

    json_rpt = generate_json_report(
        jd, cv, match_orig, score_orig, gap,
        company=company, optimized_score=score_opt,
        optimization_notes=optimized.optimization_notes, settings=settings,
    )
    md_rpt = generate_markdown_report(
        jd, cv, match_orig, score_orig, gap,
        company=company, optimized_score=score_opt,
        optimization_notes=optimized.optimization_notes, settings=settings,
    )

    # 4. Assertions
    assert company_path.exists()
    assert jd_path.exists()
    assert docx_out.exists()
    assert pdf_out.exists()
    assert json_rpt.exists()
    assert md_rpt.exists()
    assert score_opt.overall_score >= score_orig.overall_score

    rpt_data = read_json(json_rpt)
    assert rpt_data["ats_scores"]["improvement"] is not None

    # Original CV file must remain 100% untouched
    assert hashlib.sha256(orig_cv_path.read_bytes()).hexdigest() == orig_hash
