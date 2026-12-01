"""tests/test_jd_extractor.py — Tests for core/jd_extractor.py"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from config.settings import load_settings
from core.jd_extractor import JDProfile, analyze_jd, compute_keyword_frequencies


def test_compute_keyword_frequencies(sample_jd_text):
    freqs = compute_keyword_frequencies(
        sample_jd_text, ["Python", "Docker", "Kubernetes", "Rust"]
    )
    assert freqs["Python"] >= 2
    assert freqs["Docker"] == 1
    assert freqs["Rust"] == 0


def test_analyze_jd_extracts_and_saves(tmp_path, monkeypatch, sample_jd_text):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    settings = load_settings()

    mock_llm = MagicMock()
    mock_llm.chat_json.return_value = {
        "job_title": "Senior Python Engineer",
        "alt_titles": ["Backend Python Developer", "Staff Python Engineer"],
        "seniority_level": "Senior",
        "required_skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"],
        "preferred_skills": ["Kafka", "Terraform", "GraphQL"],
        "responsibilities": ["Design scalable backend services", "Mentor junior engineers"],
        "experience_years": 5,
        "education_required": "Not specified",
        "keywords": ["Python", "Django", "FastAPI", "PostgreSQL", "Redis", "CI/CD"],
    }

    profile, saved_path = analyze_jd(
        sample_jd_text, llm_client=mock_llm, settings=settings, save=True
    )

    assert isinstance(profile, JDProfile)
    assert profile.job_title == "Senior Python Engineer"
    assert profile.experience_years == 5
    assert "Kafka" in profile.keywords
    assert profile.keyword_frequencies["Python"] >= 2
    assert saved_path is not None and saved_path.exists()


def test_analyze_jd_empty_raises():
    with pytest.raises(ValueError, match="jd_text"):
        analyze_jd("   ")


def test_analyze_jd_passes_company_context(tmp_path, monkeypatch, sample_jd_text):
    from core.company_researcher import CompanyProfile

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    settings = load_settings()

    mock_llm = MagicMock()
    mock_llm.chat_json.return_value = {
        "job_title": "Senior Python Engineer",
        "required_skills": ["Python"],
        "keywords": ["Python"],
    }
    company = CompanyProfile(
        company_name="FinScale",
        domain="FinTech",
        tech_environment=["Python", "Kubernetes"],
    )

    analyze_jd(sample_jd_text, company=company, llm_client=mock_llm, settings=settings, save=False)
    prompt_sent = mock_llm.chat_json.call_args.kwargs["prompt"]
    assert "FinScale" in prompt_sent
    assert "FinTech" in prompt_sent
