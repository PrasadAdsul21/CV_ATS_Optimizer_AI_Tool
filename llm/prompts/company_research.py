"""
llm/prompts/company_research.py
Prompt templates for company background analysis.
"""
from __future__ import annotations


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
    """Build the prompt for structured company intelligence extraction."""
    sections: list[str] = [f"Company Name: {company_name}"]
    if website:
        sections.append(f"Official Website: {website}")
    if website_text:
        sections.append(f"Website Content Excerpt:\n{website_text[:6000]}")
    if additional_context:
        sections.append(f"Additional Context:\n{additional_context[:2000]}")

    context_block = "\n\n".join(sections)

    return f"""Analyze the following company and return a JSON object matching this exact schema:

{{
  "company_name": "string",
  "website": "string (URL or empty string)",
  "domain": "string (primary industry / business domain)",
  "size_estimate": "string (e.g. 'Startup', 'Mid-size', 'Enterprise', or 'Unknown')",
  "products_services": ["list of core products or services"],
  "tech_environment": ["list of known or inferred technologies, platforms, tools"],
  "culture_signals": ["list of engineering/workplace values or priorities"],
  "insights": "string (concise 2-4 sentence summary relevant to a job applicant)",
  "sources": ["list of source URLs or references used"]
}}

Company Information:
{context_block}

Return ONLY the JSON object."""
