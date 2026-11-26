"""
core/ats_scorer.py
Deterministic, configurable, and explainable ATS scoring engine.
Internal estimates only — never represented as guaranteed proprietary ATS scores.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from core.cv_parser import CVProfile
from core.jd_extractor import JDProfile
from core.skill_matcher import MatchResult
from utils.file_utils import read_json
from utils.logger import get_logger
from utils.validators import assert_valid

logger = get_logger(__name__)

DISCLAIMER = (
    "These are internal estimates only and do not represent the scoring "
    "of any proprietary ATS system (Workday, Greenhouse, Taleo, Lever, etc.)."
)


@dataclass
class CategoryScore:
    score: float
    weight: float
    weighted: float
    explanation: str


@dataclass
class ATSScore:
    overall_score: float
    disclaimer: str
    categories: dict[str, dict[str, Any]] = field(default_factory=dict)
    scored_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_ats_weights(weights_path: Optional[Path] = None, settings: Optional[Settings] = None) -> dict[str, float]:
    """Load configurable category weights from config/ats_weights.json."""
    cfg = settings or get_settings()
    path = weights_path or (cfg.project_root / "config" / "ats_weights.json")
    data = read_json(path)
    categories = data.get("categories", {})
    return {name: float(info["weight"]) for name, info in categories.items()}


def _cat(score: float, weight: float, explanation: str) -> dict[str, Any]:
    clamped = round(max(0.0, min(100.0, score)), 2)
    return {
        "score": clamped,
        "weight": round(weight, 4),
        "weighted": round(clamped * weight, 2),
        "explanation": explanation,
    }


def score_cv(
    jd: JDProfile,
    cv: CVProfile,
    match: MatchResult,
    weights_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> ATSScore:
    """
    Compute a deterministic, category-wise ATS compatibility estimate (0-100).
    """
    weights = load_ats_weights(weights_path=weights_path, settings=settings)

    # 1. Keyword Coverage
    total_kw = len(jd.keywords)
    if total_kw > 0:
        kw_score = (len(match.matched_keywords) / total_kw) * 100.0
        kw_exp = f"Matched {len(match.matched_keywords)}/{total_kw} JD keywords."
    else:
        kw_score = 100.0
        kw_exp = "No explicit JD keywords extracted."

    # 2. Skills Match (required weighted 2x vs preferred)
    req_total = len(jd.required_skills)
    pref_total = len(jd.preferred_skills)
    req_matched = req_total - len(match.missing_required_skills)
    pref_matched = pref_total - len(match.missing_preferred_skills)
    denom = (req_total * 2) + pref_total
    if denom > 0:
        skills_score = (((req_matched * 2) + pref_matched) / denom) * 100.0
        skills_exp = (
            f"Required: {req_matched}/{req_total}, Preferred: {pref_matched}/{pref_total} "
            f"(including {len(match.semantic_matches)} semantic matches)."
        )
    else:
        skills_score = 100.0
        skills_exp = "No explicit skills specified in JD."

    # 3. Role Title Alignment
    title_score = round(match.role_title_similarity * 100.0, 2)
    title_exp = (
        f"Title similarity {match.role_title_similarity:.2f} "
        f"against JD role '{jd.job_title}'."
    )

    # 4. Experience Alignment
    if match.jd_experience_years is None:
        exp_score = 85.0 if cv.experience else 60.0
        exp_desc = "JD did not specify minimum years of experience."
    elif match.cv_experience_years is None:
        exp_score = 50.0
        exp_desc = f"JD requires {match.jd_experience_years}+ years; CV years not explicitly stated."
    elif match.cv_experience_years >= match.jd_experience_years:
        exp_score = 100.0
        exp_desc = (
            f"CV indicates ~{match.cv_experience_years} years "
            f"(meets {match.jd_experience_years}+ years requirement)."
        )
    else:
        ratio = match.cv_experience_years / max(1, match.jd_experience_years)
        exp_score = max(20.0, ratio * 100.0)
        exp_desc = (
            f"CV indicates ~{match.cv_experience_years} years vs "
            f"{match.jd_experience_years}+ years requested."
        )

    # 5. Structural Completeness
    expected_sections = ("summary", "experience", "skills", "education")
    present = [s for s in expected_sections if s in cv.detected_sections or getattr(cv, s, None)]
    struct_score = (len(present) / len(expected_sections)) * 100.0
    struct_exp = f"Present sections: {', '.join(present) or 'none'}."

    # 6. Formatting Signals
    fmt_score = 100.0
    penalties: list[str] = []
    for w in cv.warnings:
        wl = w.lower()
        if "table" in wl:
            fmt_score -= 25.0
            penalties.append("tables detected")
        if "scanned" in wl:
            fmt_score -= 60.0
            penalties.append("scanned image-only PDF")
    fmt_score = max(0.0, fmt_score)
    fmt_exp = (
        "Clean ATS-friendly structure."
        if not penalties
        else f"Formatting warnings: {', '.join(penalties)}."
    )

    categories = {
        "keyword_coverage": _cat(kw_score, weights.get("keyword_coverage", 0.30), kw_exp),
        "skills_match": _cat(skills_score, weights.get("skills_match", 0.25), skills_exp),
        "role_title_alignment": _cat(title_score, weights.get("role_title_alignment", 0.15), title_exp),
        "experience_alignment": _cat(exp_score, weights.get("experience_alignment", 0.15), exp_desc),
        "structural_completeness": _cat(struct_score, weights.get("structural_completeness", 0.10), struct_exp),
        "formatting_signals": _cat(fmt_score, weights.get("formatting_signals", 0.05), fmt_exp),
    }

    overall = round(sum(c["weighted"] for c in categories.values()), 2)
    result = ATSScore(
        overall_score=min(100.0, max(0.0, overall)),
        disclaimer=DISCLAIMER,
        categories=categories,
    )
    assert_valid(result.to_dict(), "ats_score")
    return result
