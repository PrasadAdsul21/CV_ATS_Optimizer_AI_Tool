"""tests/test_cv_optimizer.py — Tests for core/cv_optimizer.py"""
from __future__ import annotations

from unittest.mock import MagicMock

from core.ats_scorer import ATSScore, DISCLAIMER, score_cv
from core.cv_optimizer import OptimizedCV, optimize_cv
from core.cv_parser import CVProfile
from core.gap_analyzer import GapReport
from core.jd_extractor import JDProfile
from core.skill_matcher import match_jd_to_cv


def test_optimize_cv_preserves_facts_and_improves_profile():
    cv = CVProfile(
        source_file="cv.pdf",
        raw_text="Python developer at Acme Corp.",
        full_name="Jane Doe",
        email="jane@example.com",
        summary="Software developer.",
        experience=[
            {
                "title": "Python Developer",
                "company": "Acme Corp",
                "duration": "2020-2024",
                "bullets": ["Built APIs in Python"],
            }
        ],
        skills=["Python"],
        education=[{"degree": "BSc CS", "institution": "Uni", "year": "2019"}],
        certifications=["AWS Cloud Practitioner"],
        detected_sections=["summary", "experience", "skills", "education"],
    )
    jd = JDProfile(
        job_title="Senior Python Engineer",
        required_skills=["Python", "REST"],
        keywords=["Python", "REST", "APIs"],
    )
    gap = GapReport(recommendations=["Highlight REST API work."])

    mock_llm = MagicMock()
    mock_llm.chat_json.return_value = {
        "summary": "Python Engineer experienced in building scalable REST APIs.",
        "experience": [
            {
                "title": "Python Developer",
                "company": "Acme Corp",
                "duration": "2020-2024",
                "bullets": ["Designed and built scalable REST APIs in Python"],
            }
        ],
        "skills": ["Python", "REST APIs"],
        "projects": [],
        "optimization_notes": ["Added REST terminology grounded in existing API work."],
    }

    opt = optimize_cv(cv, jd, gap, llm_client=mock_llm)
    assert isinstance(opt, OptimizedCV)
    assert opt.full_name == "Jane Doe"
    assert opt.education == cv.education
    assert opt.certifications == cv.certifications
    assert "REST APIs" in opt.skills
    assert len(opt.optimization_notes) == 1

    # Can convert back to CVProfile for deterministic re-scoring
    opt_profile = opt.to_cv_profile()
    assert opt_profile.llm_structured is True
    assert "REST" in opt_profile.raw_text


def test_optimize_cv_includes_confirmed_additions():
    cv = CVProfile(
        source_file="cv.pdf",
        raw_text="Python developer.",
        full_name="Jane Doe",
        skills=["Python"],
    )
    jd = JDProfile(
        job_title="Senior Python Engineer",
        required_skills=["Python", "Docker", "Kubernetes"],
        keywords=["Python", "Docker", "Kubernetes"],
    )
    gap = GapReport(critical_gaps=[{"skill": "Docker"}, {"skill": "Kubernetes"}])

    mock_llm = MagicMock()
    mock_llm.chat_json.return_value = {
        "summary": "Senior Python Engineer skilled in Python, Docker, and Kubernetes.",
        "experience": [],
        "skills": ["Python", "Docker"],  # intentionally omit Kubernetes to verify deterministic merge
        "projects": [],
        "optimization_notes": ["Aligned summary to Senior Python Engineer."],
    }

    opt = optimize_cv(
        cv, jd, gap, confirmed_additions=["Docker", "Kubernetes"], llm_client=mock_llm
    )
    assert "Docker" in opt.skills
    assert "Kubernetes" in opt.skills
    assert any("Kubernetes" in n for n in opt.optimization_notes)
