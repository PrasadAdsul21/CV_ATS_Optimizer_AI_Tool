"""
utils/text_cleaner.py
Normalisation helpers: whitespace, unicode, encoding artefacts.
All functions are pure (no side effects, no I/O).
"""
from __future__ import annotations

import re
import unicodedata


# Characters that look like hyphens/dashes but aren't ASCII hyphens
_DASH_CHARS = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"
_BULLET_CHARS = "\u2022\u2023\u25e6\u2043\u2219\u00b7\u25aa\u25ab\u25cf\u25cb"


def normalize_unicode(text: str) -> str:
    """NFKC-normalize and strip zero-width characters."""
    text = unicodedata.normalize("NFKC", text)
    # Remove zero-width chars
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/tabs; strip leading/trailing whitespace per line."""
    lines = text.splitlines()
    cleaned = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]
    # Remove runs of 3+ blank lines → max 2
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned))
    return result.strip()


def normalize_dashes(text: str) -> str:
    """Replace typographic dashes with ASCII hyphen."""
    for ch in _DASH_CHARS:
        text = text.replace(ch, "-")
    return text


def normalize_bullets(text: str) -> str:
    """Replace fancy bullets with ASCII dash-space."""
    for ch in _BULLET_CHARS:
        text = text.replace(ch, "- ")
    return text


def clean_text(text: str) -> str:
    """Apply all normalisations in sequence."""
    text = normalize_unicode(text)
    text = normalize_dashes(text)
    text = normalize_bullets(text)
    text = normalize_whitespace(text)
    return text


def to_lowercase_tokens(text: str) -> list[str]:
    """Split text into lowercase alphabetical tokens (words only)."""
    return re.findall(r"[a-z]+", text.lower())


def extract_years_of_experience(text: str) -> int | None:
    """
    Heuristic: find the largest 'N year(s)' or 'N+ years' mention in text.
    Returns None if no match found.
    """
    pattern = r"(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?"
    matches = re.findall(pattern, text, re.IGNORECASE)
    if not matches:
        return None
    return max(int(m) for m in matches)
