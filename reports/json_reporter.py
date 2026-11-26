"""
reports/json_reporter.py
Generates structured JSON analysis reports combining company insights,
JD analysis, CV comparison, gap analysis, and ATS score breakdowns.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from core.ats_scorer import ATSScore, DISCLAIMER
from core.company_researcher import CompanyProfile
from core.cv_parser import CVProfile
from core.gap_analyzer import GapReport
from core.jd_extractor import JDProfile
from core.skill_matcher import MatchResult
from utils.file_utils import timestamped_path, write_json
from utils.logger import get_logger

logger = get_logger(__name__)


def build_report_payload(
    jd: JDProfile,
    cv: CVProfile,
    match: MatchResult,
    original_score: ATSScore,
    gap_report: GapReport,
    company: Optional[CompanyProfile] = None,
    optimized_score: Optional[ATSScore] = None,
    optimization_notes: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Assemble the complete analysis report dictionary."""
    score_improvement = (
        round(optimized_score.overall_score - original_score.overall_score, 2)
        if optimized_score
        else None
    )

    return {
        "generated_at": datetime.now().isoformat(),
        "disclaimer": DISCLAIMER,
        "company_insights": company.to_dict() if company else None,
        "jd_analysis": jd.to_dict(),
        "cv_summary": {
            "source_file": cv.source_file,
            "full_name": cv.full_name,
            "detected_sections": cv.detected_sections,
            "skills_count": len(cv.skills),
            "skills": cv.skills,
            "warnings": cv.warnings,
        },
        "jd_to_cv_comparison": match.to_dict(),
        "gap_analysis": gap_report.to_dict(),
        "ats_scores": {
            "original": original_score.to_dict(),
            "optimized": optimized_score.to_dict() if optimized_score else None,
            "improvement": score_improvement,
        },
        "optimization_notes": optimization_notes or [],
    }


def generate_json_report(
    jd: JDProfile,
    cv: CVProfile,
    match: MatchResult,
    original_score: ATSScore,
    gap_report: GapReport,
    company: Optional[CompanyProfile] = None,
    optimized_score: Optional[ATSScore] = None,
    optimization_notes: Optional[list[str]] = None,
    output_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Path:
    """Write the analysis report to a timestamped JSON file."""
    cfg = settings or get_settings()
    path = output_path or timestamped_path(cfg.reports_dir, "ats_report", ".json")
    payload = build_report_payload(
        jd=jd,
        cv=cv,
        match=match,
        original_score=original_score,
        gap_report=gap_report,
        company=company,
        optimized_score=optimized_score,
        optimization_notes=optimization_notes,
    )
    write_json(path, payload)
    logger.info("Generated JSON report: %s", path)
    return path
