"""tests/test_reporters.py — Tests for reports/json_reporter.py and markdown_reporter.py"""
from __future__ import annotations

from core.ats_scorer import score_cv
from core.company_researcher import CompanyProfile
from core.cv_parser import CVProfile
from core.gap_analyzer import analyze_gaps
from core.jd_extractor import JDProfile
from core.skill_matcher import MatchResult
from reports import generate_json_report, generate_markdown_report
from utils.file_utils import read_json


def test_generate_json_and_markdown_reports(tmp_path):
    jd = JDProfile(job_title="Python Engineer", required_skills=["Python"], keywords=["Python", "SQL"])
    cv = CVProfile(
        source_file="cv.pdf",
        raw_text="Python Engineer",
        full_name="Jane Doe",
        skills=["Python"],
        detected_sections=["experience", "skills"],
    )
    match = MatchResult(
        exact_matches=["Python"],
        matched_keywords=["Python"],
        missing_keywords=["SQL"],
        role_title_similarity=1.0,
    )
    orig_score = score_cv(jd, cv, match)
    gap = analyze_gaps(jd, match, orig_score)
    company = CompanyProfile(company_name="Acme", domain="FinTech", insights="API-first firm.")

    json_path = generate_json_report(
        jd=jd, cv=cv, match=match, original_score=orig_score, gap_report=gap,
        company=company, output_path=tmp_path / "report.json",
    )
    md_path = generate_markdown_report(
        jd=jd, cv=cv, match=match, original_score=orig_score, gap_report=gap,
        company=company, output_path=tmp_path / "report.md",
    )

    assert json_path.exists()
    data = read_json(json_path)
    assert data["company_insights"]["company_name"] == "Acme"
    assert data["ats_scores"]["original"]["overall_score"] == orig_score.overall_score

    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "AI Resume Intelligence & ATS Analysis Report" in md_text
    assert "Acme" in md_text
    assert "internal estimates only" in md_text.lower()
