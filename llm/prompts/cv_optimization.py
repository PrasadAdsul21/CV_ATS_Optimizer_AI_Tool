"""
llm/prompts/cv_optimization.py
Prompt templates for grounded, ATS-friendly CV rewriting.
"""
from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = (
    "You are an expert executive resume writer and ATS optimization specialist. "
    "STRICT GROUNDING RULE: You must ONLY reframe, clarify, and highlight skills, "
    "experience, projects, and achievements that are ALREADY present in the candidate's CV. "
    "NEVER invent employers, job titles, dates, metrics, certifications, or unsubstantiated skills. "
    "Respond ONLY with valid JSON."
)


def build_cv_optimization_prompt(
    cv_data: dict[str, Any],
    jd_data: dict[str, Any],
    gap_data: dict[str, Any],
    company_data: dict[str, Any] | None = None,
) -> str:
    """Build the prompt to generate an ATS-optimized CV grounded in candidate evidence."""
    company_section = (
        json.dumps(company_data, indent=2)[:2000]
        if company_data
        else "Not provided"
    )

    return f"""Optimize the candidate's CV for the target Job Description while strictly preserving truthfulness.

Rules:
1. Tailor the professional summary using relevant JD keywords and company context where supported by candidate history.
2. Strengthen experience bullets using strong action verbs and relevant JD terminology ONLY where the candidate's actual work supports it.
3. Organize the skills section so matched JD skills appear clearly with standard industry naming.
4. Do NOT fabricate any skills, tools, metrics, roles, or accomplishments not evidenced in the Original CV.

Original CV (JSON):
{json.dumps(cv_data, indent=2)[:5000]}

Target Job Description (JSON):
{json.dumps(jd_data, indent=2)[:3000]}

Gap Analysis (JSON):
{json.dumps(gap_data, indent=2)[:2000]}

Company Context:
{company_section}

Return ONLY a JSON object with this structure:
{{
  "summary": "string (optimized professional summary)",
  "experience": [
    {{
      "title": "string (keep original role title unless minor standardizing)",
      "company": "string (exact original company)",
      "duration": "string (exact original duration)",
      "bullets": ["optimized bullet points grounded in original bullets"]
    }}
  ],
  "skills": ["prioritized, ATS-friendly list of candidate's verified skills"],
  "projects": [
    {{
      "name": "string",
      "description": "string (optimized description grounded in original project)"
    }}
  ],
  "optimization_notes": ["list of specific improvements made and why"]
}}"""
