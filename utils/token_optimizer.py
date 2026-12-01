"""
utils/token_optimizer.py
Token-reduction helpers for LLM inputs:
- Converts structured dicts/JSON into compact, AI-friendly Markdown (eliminating
  JSON braces, quotes, and indentation overhead).
- Compresses raw text by deduplicating consecutive blank/identical lines and
  truncating cleanly at line boundaries.
"""
from __future__ import annotations

from typing import Any


def compact_text_for_llm(text: str, max_chars: int = 6000) -> str:
    """
    Remove redundant blank/duplicate lines and truncate cleanly at a line
    boundary so fewer tokens are sent to the LLM.
    """
    if not text:
        return ""

    seen_recent: set[str] = set()
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        key = line.lower()
        # Drop exact duplicate lines (common in PDF headers/footers)
        if len(key) > 20 and key in seen_recent:
            continue
        seen_recent.add(key)
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    if len(result) <= max_chars:
        return result

    cutoff = result.rfind("\n", 0, max_chars)
    if cutoff == -1:
        cutoff = max_chars
    return result[:cutoff].rstrip()


def text_to_compact_markdown(text: str, title: str = "", max_chars: int = 6000) -> str:
    """
    Convert pasted/extracted plain text into clean, token-efficient Markdown
    (headings for short section labels, bullets for list items, deduplicated lines).
    """
    compacted = compact_text_for_llm(text, max_chars=max_chars)
    if not compacted:
        return ""

    md_lines: list[str] = []
    if title:
        md_lines.append(f"# {title}")

    for line in compacted.splitlines():
        stripped = line.strip()
        # Promote short all-caps or colon-ending lines to Markdown subheadings
        if (stripped.isupper() and 3 <= len(stripped) <= 50) or (
            stripped.endswith(":") and len(stripped) <= 45 and not stripped.startswith("-")
        ):
            md_lines.append(f"## {stripped.rstrip(':')}")
        else:
            md_lines.append(stripped)

    return "\n".join(md_lines)


def _format_value(value: Any, indent: int = 0) -> list[str]:
    prefix = "  " * indent
    lines: list[str] = []

    if value is None or value == "" or value == [] or value == {}:
        return lines

    if isinstance(value, dict):
        for k, v in value.items():
            if v is None or v == "" or v == [] or v == {}:
                continue
            label = str(k).replace("_", " ").title()
            if isinstance(v, (str, int, float, bool)):
                lines.append(f"{prefix}- **{label}:** {v}")
            elif isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v):
                joined = ", ".join(str(x).strip() for x in v if str(x).strip())
                if joined:
                    lines.append(f"{prefix}- **{label}:** {joined}")
            else:
                lines.append(f"{prefix}- **{label}:**")
                lines.extend(_format_value(v, indent + 1))
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (str, int, float, bool)):
                s = str(item).strip()
                if s:
                    lines.append(f"{prefix}- {s}")
            elif isinstance(item, dict):
                # Render compact single-line summary for flat dicts when possible
                parts = [
                    f"{k}={v}"
                    for k, v in item.items()
                    if isinstance(v, (str, int, float, bool)) and str(v).strip()
                ]
                nested = {k: v for k, v in item.items() if isinstance(v, (list, dict)) and v}
                if parts:
                    lines.append(f"{prefix}- {' | '.join(parts)}")
                if nested:
                    lines.extend(_format_value(nested, indent + 1))
            else:
                lines.extend(_format_value(item, indent))
    else:
        lines.append(f"{prefix}{value}")

    return lines


def dict_to_compact_markdown(
    data: dict[str, Any],
    title: str = "",
    max_chars: int = 4000,
) -> str:
    """
    Convert a structured dictionary into compact Markdown to reduce LLM token usage
    compared to pretty-printed JSON.
    """
    if not data:
        return ""

    lines: list[str] = []
    if title:
        lines.append(f"### {title}")

    for k, v in data.items():
        if v is None or v == "" or v == [] or v == {}:
            continue
        heading = str(k).replace("_", " ").title()
        if isinstance(v, (str, int, float, bool)):
            lines.append(f"**{heading}:** {v}")
        elif isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v):
            joined = ", ".join(str(x).strip() for x in v if str(x).strip())
            if joined:
                lines.append(f"**{heading}:** {joined}")
        else:
            lines.append(f"**{heading}:**")
            lines.extend(_format_value(v, indent=0))

    md = "\n".join(lines)
    if len(md) <= max_chars:
        return md

    cutoff = md.rfind("\n", 0, max_chars)
    if cutoff == -1:
        cutoff = max_chars
    return md[:cutoff].rstrip()
