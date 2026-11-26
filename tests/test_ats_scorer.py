"""tests/test_ats_scorer.py — Tests for core/ats_scorer.py"""
from __future__ import annotations

from core.ats_scorer import DISCLAIMER, score_cv
from core.cv_parser import CVProfile
from core.jd_extractor import JDProfile
from core.skill_matcher import MatchResult


def test_score_cv_returns_valid_breakdown():
    jd = JDProfile(
        job_title="Senior Python Engineer",
        required_skills=["Python", "SQL"],
        preferred_skills=["Docker"],
        experience_years=5,
        keywords=["Python", "SQL", "Docker", "REST"],
    )
    cv = CVProfile(
        source_file="cv.pdf",
        raw_text="Senior Python Engineer with 6 years experience in Python, SQL, REST.",
        summary="Experienced engineer",
        experience=[{"title": "Senior Python Engineer", "company": "Acme", "duration": "2019-2024", "bullets": ["Built REST APIs in Python and SQL"]}],
        skills=["Python", "SQL", "REST"],
        education=[{"degree": "BSc", "institution": "Uni", "year": "2016"}],
        detected_sections=["summary", "experience", "skills", "education"],
        warnings=[],
    )
    match = MatchResult(
        exact_matches=["Python", "SQL"],
        missing_required_skills=[],
        missing_preferred_skills=["Docker"],
        matched_keywords=["Python", "SQL", "REST"],
        missing_keywords=["Docker"],
        role_title_similarity=1.0,
        role_title_mismatch=False,
        jd_experience_years=5,
        cv_experience_years=6,
        experience_gap_years=0,
    )

    score = score_cv(jd, cv, match)
    assert 0 <= score.overall_score <= 100
    assert score.disclaimer == DISCLAIMER
    assert set(score.categories.keys()) == {
        "keyword_coverage",
        "skills_match",
        "role_title_alignment",
        "experience_alignment",
        "structural_completeness",
        "formatting_signals",
    }
    assert score.categories["formatting_signals"]["score"] == 100.0
