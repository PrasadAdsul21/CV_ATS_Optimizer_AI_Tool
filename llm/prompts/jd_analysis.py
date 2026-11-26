"""
llm/prompts/jd_analysis.py
Prompt templates for Job Description extraction.
"""
from __future__ import annotations


SYSTEM_PROMPT = (
    "You are an expert technical recruiter and ATS specialist. "
    "Extract structured requirements from the Job Description faithfully. "
    "Do NOT invent requirements that are not in the text. "
    "Respond ONLY with valid JSON."
)


def build_jd_analysis_prompt(jd_text: str) -> str:
    """Build the prompt for structured JD extraction."""
    return f"""Extract structured information from the Job Description below and return a JSON object matching this exact schema:

{{
  "job_title": "string (primary role title)",
  "alt_titles": ["list of 2-4 equivalent or alternative industry job titles"],
  "seniority_level": "string (e.g. 'Junior', 'Mid-level', 'Senior', 'Lead', 'Staff', 'Principal', or 'Not specified')",
  "required_skills": ["list of mandatory technical and domain skills"],
  "preferred_skills": ["list of nice-to-have / preferred skills"],
  "responsibilities": ["list of key job responsibilities"],
  "experience_years": integer or null (minimum years of experience required, if stated),
  "education_required": "string (degree/education requirement or 'Not specified')",
  "keywords": ["list of important ATS keywords, tools, frameworks, methodologies, and certifications"]
}}

Job Description:
{jd_text[:8000]}

Return ONLY the JSON object."""
