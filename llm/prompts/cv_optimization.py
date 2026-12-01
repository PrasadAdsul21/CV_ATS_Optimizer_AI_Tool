"""
llm/prompts/cv_optimization.py
Prompt templates for grounded, ATS-friendly CV rewriting using compact Markdown
inputs to minimize token consumption.
"""
from __future__ import annotations

from typing import Any, Optional

from utils.token_optimizer import dict_to_compact_markdown


SYSTEM_PROMPT = (
    "You are an expert executive resume writer and ATS optimization specialist. "
    "GROUNDING RULE: Keep all employers, employment dates, degrees, and certifications factual. "
    "Aggressively reframe existing responsibilities, achievements, and adjacent experience "
    "to match the target company's domain and the Job Description's exact terminology. "
    "If the user explicitly confirmed additional skills/keywords to include, incorporate them cleanly "
    "into the summary and skills section. Never invent fake employers or dates. "
    "Respond ONLY with valid JSON."
)


def build_cv_optimization_prompt(
    cv_data: dict[str, Any],
    jd_data: dict[str, Any],
    gap_data: dict[str, Any],
    company_data: Optional[dict[str, Any]] = None,
    confirmed_additions: Optional[list[str]] = None,
) -> str:
    """Build a token-efficient Markdown prompt to generate an ATS-optimized CV."""
    cv_md = dict_to_compact_markdown(cv_data, title="Original CV", max_chars=3800)
    jd_md = dict_to_compact_markdown(jd_data, title="Target Job Description", max_chars=1800)
    gap_md = dict_to_compact_markdown(gap_data, title="Gap Analysis", max_chars=1200)
    company_md = (
        dict_to_compact_markdown(company_data, title="Company Context", max_chars=1000)
        if company_data
        else "### Company Context\nNot provided"
    )
    additions_section = (
        ", ".join(confirmed_additions)
        if confirmed_additions
        else "None (reframe existing CV evidence only)"
    )

    return f"""Optimize the candidate's CV for the target Job Description and Company Context to maximize ATS compatibility.

Rules:
1. Open the Professional Summary with target role alignment ('{jd_data.get("job_title", "")}') and weave in company domain/tech keywords naturally.
2. Reframe experience bullets using strong action verbs and exact JD keywords wherever existing work or semantic/adjacent experience supports it.
3. Organize the skills list so all matched JD skills AND any User-Confirmed Additions appear using exact JD naming.
4. Keep all original companies, dates, education, and certifications truthful — do NOT fabricate employers or dates.

{cv_md}

{jd_md}

{gap_md}

{company_md}

### User-Confirmed Additional Skills/Keywords
{additions_section}

Return ONLY a JSON object with this structure:
{{
  "summary": "string (optimized, keyword-rich professional summary aligned to target role & company)",
  "experience": [
    {{
      "title": "string (original role title, or closely aligned standard equivalent)",
      "company": "string (exact original company)",
      "duration": "string (exact original duration)",
      "bullets": ["reframed, ATS-aligned bullet points"]
    }}
  ],
  "skills": ["prioritized, ATS-friendly list of verified + user-confirmed skills"],
  "projects": [
    {{
      "name": "string",
      "description": "string (optimized description using JD/company terminology)"
    }}
  ],
  "optimization_notes": ["concise improvements made"]
}}"""
