"""tests/test_prompts.py — Unit tests for llm/prompts/*."""
from __future__ import annotations

from llm.prompts import (
    build_company_research_prompt,
    build_cv_analysis_prompt,
    build_cv_optimization_prompt,
    build_jd_analysis_prompt,
)


def test_company_research_prompt_includes_inputs():
    prompt = build_company_research_prompt(
        company_name="Acme FinTech",
        website="https://acme.example.com",
        website_text="We build payment APIs.",
    )
    assert "Acme FinTech" in prompt
    assert "https://acme.example.com" in prompt
    assert "We build payment APIs." in prompt
    assert "products_services" in prompt


def test_jd_analysis_prompt_includes_jd(sample_jd_text):
    prompt = build_jd_analysis_prompt(sample_jd_text)
    assert "Senior Python Engineer" in prompt
    assert "required_skills" in prompt
    assert "keywords" in prompt


def test_cv_analysis_prompt_includes_cv(sample_cv_text):
    prompt = build_cv_analysis_prompt(sample_cv_text)
    assert "john.doe@example.com" in prompt
    assert "experience" in prompt
    assert "certifications" in prompt


def test_cv_optimization_prompt_enforces_grounding():
    prompt = build_cv_optimization_prompt(
        cv_data={"summary": "Python dev", "skills": ["Python"]},
        jd_data={"job_title": "Backend Engineer", "required_skills": ["Python", "SQL"]},
        gap_data={"critical_gaps": [{"skill": "SQL"}]},
        company_data={"company_name": "Acme"},
    )
    assert "do not fabricate" in prompt.lower()
    assert "Backend Engineer" in prompt
    assert "Acme" in prompt
