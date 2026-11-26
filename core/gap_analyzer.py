"""
core/gap_analyzer.py
Combines JDProfile, MatchResult, and ATSScore into a prioritized GapReport.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from core.ats_scorer import ATSScore
from core.jd_extractor import JDProfile
from core.skill_matcher import MatchResult
from utils.validators import assert_valid


@dataclass
class GapReport:
    critical_gaps: list[dict[str, Any]] = field(default_factory=list)
    moderate_gaps: list[dict[str, Any]] = field(default_factory=list)
    quick_wins: list[dict[str, Any]] = field(default_factory=list)
    experience_gaps: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_gaps(
    jd: JDProfile,
    match: MatchResult,
    ats_score: ATSScore,
) -> GapReport:
    """Produce a prioritized, actionable GapReport."""
    critical_gaps: list[dict[str, Any]] = []
    for skill in match.missing_required_skills:
        freq = jd.keyword_frequencies.get(skill, 1)
        critical_gaps.append(
            {
                "skill": skill,
                "reason": "Required by JD but not evidenced in CV.",
                "jd_frequency": int(freq),
            }
        )
    critical_gaps.sort(key=lambda x: x["jd_frequency"], reverse=True)

    moderate_gaps: list[dict[str, Any]] = [
        {
            "skill": skill,
            "reason": "Preferred/nice-to-have skill in JD not evidenced in CV.",
        }
        for skill in match.missing_preferred_skills
    ]

    quick_wins: list[dict[str, Any]] = []
    for skill in match.weakly_demonstrated_skills:
        quick_wins.append(
            {
                "skill": skill,
                "suggestion": (
                    f"'{skill}' appears in your CV but lacks strong context in experience bullets. "
                    "Add a concrete project/role bullet demonstrating how you used it."
                ),
            }
        )
    for sm in match.semantic_matches:
        quick_wins.append(
            {
                "skill": sm.jd_skill,
                "suggestion": (
                    f"Matched semantically to '{sm.cv_evidence}' (sim={sm.similarity:.2f}). "
                    f"Consider using the exact JD term '{sm.jd_skill}' if accurate."
                ),
            }
        )

    experience_gaps: list[str] = []
    if match.experience_gap_years > 0:
        experience_gaps.append(
            f"JD asks for {match.jd_experience_years}+ years; CV indicates ~{match.cv_experience_years} years "
            f"(gap of {match.experience_gap_years} year(s))."
        )
    if match.role_title_mismatch:
        experience_gaps.append(
            f"Role title alignment is low ({match.role_title_similarity:.2f}) for '{jd.job_title}'. "
            "Highlight transferable responsibilities in your summary."
        )

    recommendations: list[str] = []
    if critical_gaps:
        top_missing = ", ".join(g["skill"] for g in critical_gaps[:5])
        recommendations.append(
            f"Address missing required skills only if you have genuine experience with them: {top_missing}."
        )
    if match.missing_keywords:
        top_kw = ", ".join(match.missing_keywords[:6])
        recommendations.append(
            f"Incorporate relevant missing JD keywords where truthful: {top_kw}."
        )
    if quick_wins:
        recommendations.append(
            "Strengthen weakly demonstrated skills by adding measurable impact bullets in your experience section."
        )
    if ats_score.categories.get("formatting_signals", {}).get("score", 100) < 100:
        recommendations.append(
            "Avoid tables or multi-column/scanned layouts so ATS parsers can read all text cleanly."
        )
    if not recommendations:
        recommendations.append("Strong baseline alignment. Proceed to CV optimization for phrasing polish.")

    report = GapReport(
        critical_gaps=critical_gaps,
        moderate_gaps=moderate_gaps,
        quick_wins=quick_wins,
        experience_gaps=experience_gaps,
        recommendations=recommendations,
    )
    assert_valid(report.to_dict(), "gap_analysis")
    return report
