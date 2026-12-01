"""
core/jd_extractor.py
Extracts structured requirements and ATS keywords from a Job Description
using HFClient + deterministic keyword frequency scanning.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config.settings import Settings, get_settings
from llm.hf_client import HFClient
from llm.prompts.jd_analysis import SYSTEM_PROMPT, build_jd_analysis_prompt
from utils.file_utils import write_json, write_text
from utils.logger import get_logger
from utils.text_cleaner import clean_text, extract_years_of_experience
from utils.token_optimizer import text_to_compact_markdown
from utils.validators import assert_valid, validate_non_empty_string

logger = get_logger(__name__)


@dataclass
class JDProfile:
    """Structured Job Description profile."""
    job_title: str
    alt_titles: list[str] = field(default_factory=list)
    seniority_level: str = "Not specified"
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    responsibilities: list[str] = field(default_factory=list)
    experience_years: Optional[int] = None
    education_required: str = "Not specified"
    keywords: list[str] = field(default_factory=list)
    keyword_frequencies: dict[str, int] = field(default_factory=dict)
    raw_jd_text: str = ""
    analyzed_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_keyword_frequencies(jd_text: str, keywords: list[str]) -> dict[str, int]:
    """Deterministically count case-insensitive occurrences of each keyword in JD text."""
    freqs: dict[str, int] = {}
    for kw in keywords:
        term = kw.strip()
        if not term:
            continue
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        count = len(re.findall(pattern, jd_text, re.IGNORECASE))
        freqs[term] = max(count, 1) if term.lower() in jd_text.lower() else 0
    return freqs


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def analyze_jd(
    jd_text: str,
    company: Optional[Any] = None,
    llm_client: Optional[HFClient] = None,
    settings: Optional[Settings] = None,
    save: bool = True,
) -> tuple[JDProfile, Optional[Path]]:
    """
    Extract structured requirements and ATS keywords from raw JD text,
    optionally enriched with a CompanyProfile.

    Returns:
        (JDProfile, saved_json_path_or_None)
    """
    cleaned_jd = clean_text(validate_non_empty_string(jd_text, "jd_text"))
    cfg = settings or get_settings()
    client = llm_client or HFClient(settings=cfg)

    # Convert pasted JD into compact Markdown before sending to LLM
    jd_markdown = text_to_compact_markdown(cleaned_jd, title="Job Description", max_chars=5500)
    company_data = company.to_dict() if hasattr(company, "to_dict") else company
    prompt = build_jd_analysis_prompt(jd_markdown, company_data=company_data)
    data = client.chat_json(
        prompt=prompt,
        system_message=SYSTEM_PROMPT,
        schema_name="jd_analysis",
    )

    required_skills = _dedupe_preserve_order(list(data.get("required_skills") or []))
    preferred_skills = _dedupe_preserve_order(list(data.get("preferred_skills") or []))
    keywords = _dedupe_preserve_order(
        list(data.get("keywords") or []) + required_skills + preferred_skills
    )

    exp_years = data.get("experience_years")
    if exp_years is None:
        exp_years = extract_years_of_experience(cleaned_jd)

    keyword_freqs = compute_keyword_frequencies(cleaned_jd, keywords)

    profile = JDProfile(
        job_title=(data.get("job_title") or "Target Role").strip(),
        alt_titles=_dedupe_preserve_order(list(data.get("alt_titles") or [])),
        seniority_level=data.get("seniority_level") or "Not specified",
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        responsibilities=list(data.get("responsibilities") or []),
        experience_years=exp_years,
        education_required=data.get("education_required") or "Not specified",
        keywords=keywords,
        keyword_frequencies=keyword_freqs,
        raw_jd_text=cleaned_jd,
    )

    assert_valid(profile.to_dict(), "jd_analysis")

    saved_path: Optional[Path] = None
    if save:
        slug = re.sub(r"[^a-z0-9]+", "_", profile.job_title.lower()).strip("_") or "jd"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = cfg.jd_dir / f"{slug}_{ts}.json"
        md_path = cfg.jd_dir / f"{slug}_{ts}.md"
        write_text(md_path, jd_markdown)
        write_json(saved_path, profile.to_dict())
        logger.info("Saved JD profile to %s (and Markdown to %s)", saved_path, md_path)

    return profile, saved_path
