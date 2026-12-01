"""
llm/prompts/jd_analysis.py
Prompt templates for Job Description extraction (compact Markdown inputs).
"""
from __future__ import annotations

from typing import Any, Optional

from utils.token_optimizer import compact_text_for_llm, dict_to_compact_markdown


SYSTEM_PROMPT = (
    "You are an expert technical recruiter and ATS specialist. "
    "Extract structured requirements from the Job Description faithfully. "
    "When company context is provided, use it to align domain terminology and alternative role titles. "
    "Do NOT invent requirements that are not in the text. "
    "Respond ONLY with valid JSON."
)


def build_jd_analysis_prompt(
    jd_text: str,
    company_data: Optional[dict[str, Any]] = None,
) -> str:
    """Build a token-efficient prompt for structured JD extraction."""
    company_block = ""
    if company_data:
        summary = {
            "company_name": company_data.get("company_name", ""),
            "domain": company_data.get("domain", ""),
            "products_services": company_data.get("products_services", []),
            "tech_environment": company_data.get("tech_environment", []),
            "insights": company_data.get("insights", ""),
        }
        company_block = "\n\n" + dict_to_compact_markdown(summary, title="Company Context", max_chars=1200)

    compact_jd = compact_text_for_llm(jd_text, max_chars=5500)

    return f"""Extract structured information from the Job Description below and return a JSON object matching this schema:

{{
  "job_title": "string (primary role title)",
  "alt_titles": ["2-4 equivalent or alternative industry job titles"],
  "seniority_level": "string (Junior | Mid-level | Senior | Lead | Staff | Principal | Not specified)",
  "required_skills": ["mandatory technical and domain skills"],
  "preferred_skills": ["nice-to-have / preferred skills"],
  "responsibilities": ["key job responsibilities"],
  "experience_years": integer or null,
  "education_required": "string (degree requirement or 'Not specified')",
  "keywords": ["important ATS keywords, tools, frameworks, methodologies, certifications"]
}}

### Job Description
{compact_jd}{company_block}

Return ONLY the JSON object."""
