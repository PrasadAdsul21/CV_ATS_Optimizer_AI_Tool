"""tests/test_company_researcher.py — Tests for core/company_researcher.py"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from config.settings import load_settings
from core.company_researcher import CompanyProfile, analyze_company, fetch_website_text


def test_analyze_company_with_mock_llm_and_website(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    settings = load_settings()

    mock_llm = MagicMock()
    mock_llm.chat_json.return_value = {
        "company_name": "Acme Payments",
        "website": "https://acme.example.com",
        "domain": "FinTech / Payments",
        "size_estimate": "Mid-size",
        "products_services": ["Payment Gateway", "Fraud API"],
        "tech_environment": ["Python", "Kubernetes", "PostgreSQL"],
        "culture_signals": ["High ownership", "API-first"],
        "insights": "FinTech company building high-throughput payment APIs.",
        "sources": ["https://acme.example.com"],
    }

    with patch(
        "core.company_researcher.fetch_website_text",
        return_value=("Acme builds payment APIs on Python and Kubernetes.", []),
    ):
        profile, saved_path, warnings = analyze_company(
            company_name="Acme Payments",
            website="https://acme.example.com",
            llm_client=mock_llm,
            settings=settings,
            save=True,
        )

    assert isinstance(profile, CompanyProfile)
    assert profile.domain == "FinTech / Payments"
    assert "Python" in profile.tech_environment
    assert saved_path is not None and saved_path.exists()
    assert warnings == []


def test_analyze_company_blank_name_raises():
    with pytest.raises(ValueError, match="company_name"):
        analyze_company("   ")


def test_fetch_website_text_handles_network_failure():
    with patch("core.company_researcher.httpx.Client", side_effect=RuntimeError("Offline")):
        text, warnings = fetch_website_text("https://offline.invalid")
    assert text == ""
    assert len(warnings) == 1
