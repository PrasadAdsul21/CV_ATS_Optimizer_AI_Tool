"""
llm/prompts/cv_analysis.py
Prompt templates for structured CV extraction.
"""
from __future__ import annotations


SYSTEM_PROMPT = (
    "You are an expert resume parser. "
    "Extract only factual information explicitly present in the candidate's CV. "
    "NEVER fabricate, infer, or exaggerate skills, dates, titles, or achievements. "
    "Respond ONLY with valid JSON."
)


def build_cv_analysis_prompt(cv_text: str) -> str:
    """Build the prompt to structure raw CV text into CVData schema fields."""
    return f"""Parse the CV text below into a JSON object matching this exact structure:

{{
  "full_name": "string",
  "email": "string",
  "phone": "string",
  "linkedin": "string",
  "summary": "string (candidate's summary/profile section, or empty string)",
  "experience": [
    {{
      "title": "string",
      "company": "string",
      "duration": "string",
      "bullets": ["list of achievement/responsibility bullet points"]
    }}
  ],
  "skills": ["list of technical and professional skills explicitly listed or demonstrated"],
  "education": [
    {{
      "degree": "string",
      "institution": "string",
      "year": "string"
    }}
  ],
  "certifications": ["list of certifications"],
  "projects": [
    {{
      "name": "string",
      "description": "string"
    }}
  ],
  "achievements": ["list of notable awards, honors, or quantified achievements"]
}}

CV Text:
{cv_text[:10000]}

Return ONLY the JSON object."""
