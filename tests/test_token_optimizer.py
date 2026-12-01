"""tests/test_token_optimizer.py — Tests for utils/token_optimizer.py"""
from __future__ import annotations

import json

from utils.token_optimizer import (
    compact_text_for_llm,
    dict_to_compact_markdown,
    text_to_compact_markdown,
)


def test_compact_text_removes_duplicate_boilerplate_and_blank_lines():
    raw = (
        "Page 1 Header Boilerplate Line\n\n\n"
        "Senior Python Developer\n"
        "   Built   REST   APIs   \n"
        "Page 1 Header Boilerplate Line\n"
    )
    compacted = compact_text_for_llm(raw)
    assert compacted.count("Page 1 Header Boilerplate Line") == 1
    assert "Built REST APIs" in compacted
    assert "\n\n" not in compacted


def test_dict_to_compact_markdown_is_shorter_than_indented_json():
    payload = {
        "full_name": "Jane Doe",
        "summary": "Experienced Python & Kubernetes engineer.",
        "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"],
        "experience": [
            {
                "title": "Senior Engineer",
                "company": "Acme Corp",
                "duration": "2020-2024",
                "bullets": ["Built microservices", "Automated CI/CD"],
            }
        ],
        "empty_field": "",
        "empty_list": [],
    }
    md = dict_to_compact_markdown(payload, title="Original CV")
    pretty_json = json.dumps(payload, indent=2)

    assert len(md) < len(pretty_json)
    assert "### Original CV" in md
    assert "Empty Field" not in md
    assert "Python, FastAPI, PostgreSQL" in md


def test_text_to_compact_markdown_creates_headings():
    raw = "EXPERIENCE\nSenior Developer\nRequired Skills:\n- Python"
    md = text_to_compact_markdown(raw, title="Job Description")
    assert md.startswith("# Job Description")
    assert "## EXPERIENCE" in md
    assert "## Required Skills" in md
