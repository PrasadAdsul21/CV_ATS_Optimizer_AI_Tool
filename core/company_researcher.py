"""
core/company_researcher.py
Analyzes a company's official website, products, services, business domain,
and technology environment using HFClient, with source references.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional

import httpx

from config.settings import Settings, get_settings
from llm.hf_client import HFClient
from llm.prompts.company_research import (
    SYSTEM_PROMPT,
    build_company_research_prompt,
)
from utils.file_utils import write_json, write_text
from utils.logger import get_logger
from utils.text_cleaner import clean_text
from utils.token_optimizer import text_to_compact_markdown
from utils.validators import assert_valid, validate_non_empty_string

logger = get_logger(__name__)


class _HTMLTextExtractor(HTMLParser):
    """Lightweight HTML-to-text parser that skips script/style tags."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return clean_text(" ".join(self._parts))


def fetch_website_text(url: str, timeout: float = 15.0) -> tuple[str, list[str]]:
    """
    Fetch visible text from a company website URL.
    Returns (extracted_text, warnings). Fails gracefully on network errors.
    """
    warnings: list[str] = []
    normalized = url.strip()
    if not normalized:
        return "", warnings
    if not normalized.startswith(("http://", "https://")):
        normalized = f"https://{normalized}"

    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; CVATSOptimizer/1.0)"}
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(normalized, headers=headers)
            resp.raise_for_status()
            parser = _HTMLTextExtractor()
            parser.feed(resp.text)
            text = parser.get_text()
            if not text:
                warnings.append(f"No readable text extracted from {normalized}.")
            return text[:8000], warnings
    except Exception as exc:
        logger.warning("Could not fetch website '%s': %s", normalized, exc)
        warnings.append(f"Could not fetch website '{normalized}': {exc}")
        return "", warnings


@dataclass
class CompanyProfile:
    """Structured company intelligence profile."""
    company_name: str
    website: str = ""
    domain: str = ""
    size_estimate: str = "Unknown"
    products_services: list[str] = field(default_factory=list)
    tech_environment: list[str] = field(default_factory=list)
    culture_signals: list[str] = field(default_factory=list)
    insights: str = ""
    sources: list[str] = field(default_factory=list)
    analyzed_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "company"


def analyze_company(
    company_name: str,
    website: str = "",
    additional_context: str = "",
    llm_client: Optional[HFClient] = None,
    settings: Optional[Settings] = None,
    save: bool = True,
) -> tuple[CompanyProfile, Optional[Path], list[str]]:
    """
    Analyze a company's background, products, domain, and tech environment.

    Returns:
        (CompanyProfile, saved_json_path_or_None, warnings)
    """
    name = validate_non_empty_string(company_name, "company_name")
    cfg = settings or get_settings()
    client = llm_client or HFClient(settings=cfg)

    website_text, warnings = fetch_website_text(website) if website.strip() else ("", [])

    prompt = build_company_research_prompt(
        company_name=name,
        website=website.strip(),
        website_text=website_text,
        additional_context=additional_context.strip(),
    )

    data = client.chat_json(
        prompt=prompt,
        system_message=SYSTEM_PROMPT,
        schema_name="company_research",
    )

    sources = list(data.get("sources") or [])
    if website.strip() and website.strip() not in sources:
        sources.insert(0, website.strip())
    if not sources:
        sources.append("LLM domain analysis (no external URL provided/fetched)")

    profile = CompanyProfile(
        company_name=data.get("company_name") or name,
        website=data.get("website") or website.strip(),
        domain=data.get("domain") or "Not specified",
        size_estimate=data.get("size_estimate") or "Unknown",
        products_services=list(data.get("products_services") or []),
        tech_environment=list(data.get("tech_environment") or []),
        culture_signals=list(data.get("culture_signals") or []),
        insights=data.get("insights") or "",
        sources=sources,
    )

    assert_valid(profile.to_dict(), "company_research")

    saved_path: Optional[Path] = None
    if save:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = cfg.company_dir / f"{_slugify(name)}_{ts}.json"
        md_path = cfg.company_dir / f"{_slugify(name)}_{ts}.md"
        if website_text or additional_context:
            md_content = text_to_compact_markdown(
                f"{website_text}\n{additional_context}".strip(),
                title=name,
                max_chars=5000,
            )
            write_text(md_path, md_content)
        write_json(saved_path, profile.to_dict())
        logger.info("Saved company profile to %s", saved_path)

    return profile, saved_path, warnings
