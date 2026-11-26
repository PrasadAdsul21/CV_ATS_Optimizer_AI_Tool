"""tests/test_text_cleaner.py — Tests for utils/text_cleaner.py"""
from __future__ import annotations

from utils.text_cleaner import (
    clean_text,
    normalize_unicode,
    normalize_whitespace,
    normalize_dashes,
    normalize_bullets,
    to_lowercase_tokens,
    extract_years_of_experience,
)


class TestNormalizeDashes:
    def test_em_dash_replaced(self):
        assert normalize_dashes("2019\u20132024") == "2019-2024"

    def test_en_dash_replaced(self):
        assert normalize_dashes("5\u20137 years") == "5-7 years"

    def test_ascii_hyphen_unchanged(self):
        assert normalize_dashes("2019-2024") == "2019-2024"


class TestNormalizeBullets:
    def test_bullet_replaced(self):
        result = normalize_bullets("\u2022 Led team")
        assert result.startswith("- ")

    def test_multiple_bullets(self):
        text = "\u2022 Item 1\n\u25cf Item 2"
        result = normalize_bullets(text)
        assert "- " in result


class TestNormalizeWhitespace:
    def test_multiple_spaces_collapsed(self):
        assert normalize_whitespace("hello   world") == "hello world"

    def test_excessive_blank_lines_reduced(self):
        text = "line1\n\n\n\n\nline2"
        result = normalize_whitespace(text)
        assert "\n\n\n" not in result

    def test_trailing_whitespace_stripped(self):
        assert normalize_whitespace("hello   \n") == "hello"


class TestCleanText:
    def test_full_pipeline(self):
        text = "\u2022 Led team\u2013wide initiative   \n\n\n"
        result = clean_text(text)
        assert "- " in result
        assert "-" in result
        assert "\n\n\n" not in result


class TestToLowercaseTokens:
    def test_basic(self):
        assert to_lowercase_tokens("Hello World") == ["hello", "world"]

    def test_strips_numbers_and_punctuation(self):
        tokens = to_lowercase_tokens("Python 3.11+ CI/CD")
        assert "python" in tokens
        assert "cd" in tokens


class TestExtractYearsOfExperience:
    def test_simple(self):
        assert extract_years_of_experience("5 years of experience in Python") == 5

    def test_plus_notation(self):
        assert extract_years_of_experience("5+ years experience") == 5

    def test_takes_max(self):
        assert extract_years_of_experience("3 years Python, 8 years total experience") == 8

    def test_no_match(self):
        assert extract_years_of_experience("No experience mentioned here.") is None
