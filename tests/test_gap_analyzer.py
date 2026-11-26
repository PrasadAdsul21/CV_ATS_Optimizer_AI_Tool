"""tests/test_gap_analyzer.py — Tests for core/gap_analyzer.py"""
from __future__ import annotations

from core.ats_scorer import ATSScore, DISCLAIMER
from core.gap_analyzer import analyze_gaps
from core.jd_extractor import JDProfile
from core.skill_matcher import MatchResult, SemanticMatch


def test_analyze_gaps_prioritizes_critical_and_quick_wins():
    jd = JDProfile(
        job_title="Staff Python Engineer",
        required_skills=["Python", "Kubernetes"],
        preferred_skills=["Terraform"],
        experience_years=7,
        keywords=["Python", "Kubernetes", "Terraform"],
        keyword_frequencies={"Kubernetes": 4, "Python": 3, "Terraform": 1},
    )
    match = MatchResult(
        exact_matches=["Python"],
        semantic_matches=[SemanticMatch(jd_skill="Docker", cv_evidence="containers", similarity=0.85)],
        missing_required_skills=["Kubernetes"],
        missing_preferred_skills=["Terraform"],
        weakly_demonstrated_skills=["Python"],
        missing_keywords=["Kubernetes", "Terraform"],
        role_title_similarity=0.45,
        role_title_mismatch=True,
        jd_experience_years=7,
        cv_experience_years=5,
        experience_gap_years=2,
    )
    ats = ATSScore(
        overall_score=55.0,
        disclaimer=DISCLAIMER,
        categories={"formatting_signals": {"score": 100.0, "weight": 0.05, "weighted": 5.0, "explanation": "Clean"}},
    )

    gap = analyze_gaps(jd, match, ats)
    assert gap.critical_gaps[0]["skill"] == "Kubernetes"
    assert gap.moderate_gaps[0]["skill"] == "Terraform"
    assert len(gap.quick_wins) == 2
    assert len(gap.experience_gaps) == 2
    assert len(gap.recommendations) >= 2
