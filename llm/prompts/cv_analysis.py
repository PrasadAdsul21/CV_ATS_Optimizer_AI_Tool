"""
llm/prompts/cv_analysis.py
Prompt templates for structured CV extraction (token-efficient text input).
"""
from __future__ import annotations

from utils.token_optimizer import compact_text_for_llm


SYSTEM_PROMPT = (
    "You are an expert resume parser. "
    "Extract only factual information explicitly present in the candidate's CV. "
    "NEVER fabricate, infer, or exaggerate skills, dates, titles, or achievements. "
    "Respond ONLY with valid JSON."
)


def build_cv_analysis_prompt(cv_text: str) -> str:
    """Build a token-efficient prompt to structure raw CV text into CVData fields."""
    compact_cv = compact_text_for_llm(cv_text, max_chars=7000)
    return f"""Parse the CV text below into a JSON object matching this structure:

{{
  "full_name": "string",
  "email": "string",
  "phone": "string",
  "linkedin": "string",
  "summary": "string",
  "experience": [
    {{
      "title": "string",
      "company": "string",
      "duration": "string",
      "bullets": ["achievement/responsibility bullets"]
    }}
  ],
  "skills": ["technical and professional skills explicitly listed or demonstrated"],
  "education": [
    {{
      "degree": "string",
      "institution": "string",
      "year": "string"
    }}
  ],
  "certifications": ["certifications"],
  "projects": [
    {{
      "name": "string",
      "description": "string"
    }}
  ],
  "achievements": ["notable awards, honors, or quantified achievements"]
}}

### CV Text
{compact_cv}

Return ONLY the JSON object."""
