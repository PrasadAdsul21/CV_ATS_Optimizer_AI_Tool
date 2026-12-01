"""
llm/prompts/company_research.py
Prompt templates for company background analysis (compact Markdown inputs).
"""
from __future__ import annotations

from utils.token_optimizer import compact_text_for_llm


SYSTEM_PROMPT = (
    "You are a senior technology & market research analyst. "
    "Analyze the provided company information accurately. "
    "Do NOT invent facts or URLs. If information is uncertain, state it conservatively. "
    "Respond ONLY with valid JSON."
)


def build_company_research_prompt(
    company_name: str,
    website: str = "",
    website_text: str = "",
    additional_context: str = "",
) -> str:
    """Build a token-efficient Markdown prompt for structured company extraction."""
    sections: list[str] = [f"**Company Name:** {company_name}"]
    if website:
        sections.append(f"**Official Website:** {website}")
    if website_text:
        sections.append(f"### Website Content\n{compact_text_for_llm(website_text, max_chars=4000)}")
    if additional_context:
        sections.append(f"### Additional Context\n{compact_text_for_llm(additional_context, max_chars=1500)}")

    context_block = "\n\n".join(sections)

    return f"""Analyze the company below and return a JSON object matching this schema:

{{
  "company_name": "string",
  "website": "string (URL or empty string)",
  "domain": "string (primary industry / business domain)",
  "size_estimate": "string (Startup | Mid-size | Enterprise | Unknown)",
  "products_services": ["core products or services"],
  "tech_environment": ["known or inferred technologies, platforms, tools"],
  "culture_signals": ["engineering/workplace values"],
  "insights": "string (2-4 sentence summary for a job applicant)",
  "sources": ["source URLs or references"]
}}

{context_block}

Return ONLY the JSON object."""
