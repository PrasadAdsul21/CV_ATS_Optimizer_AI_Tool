"""
reports/markdown_reporter.py
Generates human-readable Markdown analysis reports.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from config.settings import Settings, get_settings
from core.ats_scorer import ATSScore, DISCLAIMER
from core.company_researcher import CompanyProfile
from core.cv_parser import CVProfile
from core.gap_analyzer import GapReport
from core.jd_extractor import JDProfile
from core.skill_matcher import MatchResult
from utils.file_utils import timestamped_path, write_text
from utils.logger import get_logger

logger = get_logger(__name__)


def render_markdown_report(
    jd: JDProfile,
    cv: CVProfile,
    match: MatchResult,
    original_score: ATSScore,
    gap_report: GapReport,
    company: Optional[CompanyProfile] = None,
    optimized_score: Optional[ATSScore] = None,
    optimization_notes: Optional[list[str]] = None,
) -> str:
    """Render a full Markdown report string."""
    lines: list[str] = [
        "# AI Resume Intelligence & ATS Analysis Report",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"> **Disclaimer:** {DISCLAIMER}",
        "",
    ]

    # 1. Score Summary
    lines.append("## 1. ATS Compatibility Score Summary (Internal Estimate)")
    lines.append(f"- **Original CV Score:** `{original_score.overall_score:.1f} / 100`")
    if optimized_score:
        delta = round(optimized_score.overall_score - original_score.overall_score, 2)
        sign = "+" if delta >= 0 else ""
        lines.append(f"- **Optimized CV Score:** `{optimized_score.overall_score:.1f} / 100` (`{sign}{delta:.1f}`)")
    lines.append("")
    lines.append("| Category | Weight | Original Score | Explanation |")
    lines.append("|---|---|---|---|")
    for name, cat in original_score.categories.items():
        label = name.replace("_", " ").title()
        lines.append(f"| {label} | {int(cat['weight'] * 100)}% | {cat['score']:.1f} | {cat['explanation']} |")
    lines.append("")

    # 2. Company Insights
    if company:
        lines.extend([
            "## 2. Company Intelligence",
            f"- **Company:** {company.company_name}",
            f"- **Domain:** {company.domain}",
            f"- **Website:** {company.website or 'N/A'}",
            f"- **Products / Services:** {', '.join(company.products_services) or 'N/A'}",
            f"- **Tech Environment:** {', '.join(company.tech_environment) or 'N/A'}",
            f"- **Insights:** {company.insights}",
            f"- **Sources:** {', '.join(company.sources) or 'N/A'}",
            "",
        ])

    # 3. JD Analysis
    lines.extend([
        "## 3. Job Description Analysis",
        f"- **Target Role:** {jd.job_title}",
        f"- **Alternative Titles:** {', '.join(jd.alt_titles) or 'None'}",
        f"- **Experience Required:** {jd.experience_years if jd.experience_years is not None else 'Not specified'} years",
        f"- **Mandatory Skills:** {', '.join(jd.required_skills) or 'None'}",
        f"- **Preferred Skills:** {', '.join(jd.preferred_skills) or 'None'}",
        "",
    ])

    # 4. CV-to-JD Comparison
    lines.extend([
        "## 4. JD-to-CV Comparison",
        f"- **Exact Skill Matches ({len(match.exact_matches)}):** {', '.join(match.exact_matches) or 'None'}",
        f"- **Semantic Skill Matches ({len(match.semantic_matches)}):** "
        + (", ".join(f"{m.jd_skill} (~{m.similarity:.2f})" for m in match.semantic_matches) or "None"),
        f"- **Missing Required Skills ({len(match.missing_required_skills)}):** {', '.join(match.missing_required_skills) or 'None'}",
        f"- **Missing Preferred Skills ({len(match.missing_preferred_skills)}):** {', '.join(match.missing_preferred_skills) or 'None'}",
        f"- **Weakly Demonstrated Skills:** {', '.join(match.weakly_demonstrated_skills) or 'None'}",
        f"- **Missing Keywords:** {', '.join(match.missing_keywords[:15]) or 'None'}",
        f"- **Role Title Alignment:** {match.role_title_similarity:.2f} (Mismatch: {'Yes' if match.role_title_mismatch else 'No'})",
        "",
    ])

    # 5. Gap Analysis & Recommendations
    lines.append("## 5. Gap Analysis & Recommendations")
    if gap_report.critical_gaps:
        lines.append("### Critical Gaps")
        for g in gap_report.critical_gaps:
            lines.append(f"- **{g['skill']}** — {g['reason']} (JD mentions: {g.get('jd_frequency', 1)})")
    if gap_report.quick_wins:
        lines.append("### Quick Wins")
        for qw in gap_report.quick_wins:
            lines.append(f"- **{qw['skill']}** — {qw['suggestion']}")
    if gap_report.experience_gaps:
        lines.append("### Experience & Title Gaps")
        for eg in gap_report.experience_gaps:
            lines.append(f"- {eg}")
    lines.append("### Recommendations")
    for rec in gap_report.recommendations:
        lines.append(f"- {rec}")
    lines.append("")

    if optimization_notes:
        lines.append("## 6. Optimization Notes")
        for note in optimization_notes:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def generate_markdown_report(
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
    """Write the analysis report to a timestamped Markdown file."""
    cfg = settings or get_settings()
    path = output_path or timestamped_path(cfg.reports_dir, "ats_report", ".md")
    md = render_markdown_report(
        jd=jd,
        cv=cv,
        match=match,
        original_score=original_score,
        gap_report=gap_report,
        company=company,
        optimized_score=optimized_score,
        optimization_notes=optimization_notes,
    )
    write_text(path, md)
    logger.info("Generated Markdown report: %s", path)
    return path
