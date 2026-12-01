"""tests/test_hf_client.py — Unit tests for llm/hf_client.py (mocked OpenAI/HF API)."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError

from config.settings import load_settings
from llm.hf_client import (
    HFClient,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    extract_json_from_text,
)


def _make_completion(text: str) -> SimpleNamespace:
    """Create a minimal OpenAI ChatCompletion-like object."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _make_httpx_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://router.huggingface.co/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


@pytest.fixture
def valid_settings(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_real_looking_test_token")
    monkeypatch.setenv("HF_MAX_RETRIES", "3")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "")
    monkeypatch.setenv("LLM_FALLBACK_BASE", "")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    return load_settings()


class TestExtractJsonFromText:
    def test_plain_json(self):
        assert extract_json_from_text('{"a": 1, "b": "x"}') == {"a": 1, "b": "x"}

    def test_markdown_fenced_json(self):
        raw = 'Here is the result:\n```json\n{"job_title": "Engineer"}\n```'
        assert extract_json_from_text(raw) == {"job_title": "Engineer"}

    def test_prose_around_json(self):
        raw = 'Sure! {"skills": ["Python", "Docker"]} Hope that helps.'
        assert extract_json_from_text(raw) == {"skills": ["Python", "Docker"]}

    def test_empty_raises(self):
        with pytest.raises(json.JSONDecodeError):
            extract_json_from_text("   ")

    def test_invalid_raises(self):
        with pytest.raises(json.JSONDecodeError):
            extract_json_from_text("No json here at all")


class TestHFClientChat:
    def test_rejects_placeholder_token(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_your_token_here")
        settings = load_settings()
        client = HFClient(settings=settings, client=MagicMock())
        with pytest.raises(LLMAuthError, match="HF_TOKEN is not configured"):
            client.chat("hello")

    def test_chat_success(self, valid_settings):
        mock_api = MagicMock()
        mock_api.chat.completions.create.return_value = _make_completion("  OK  ")

        client = HFClient(settings=valid_settings, client=mock_api)
        result = client.chat("Say OK")
        assert result == "OK"
        mock_api.chat.completions.create.assert_called_once()

    def test_chat_custom_model_override(self, valid_settings):
        mock_api = MagicMock()
        mock_api.chat.completions.create.return_value = _make_completion("hello")

        client = HFClient(settings=valid_settings, model_id="Qwen/Qwen2.5-14B-Instruct", client=mock_api)
        client.chat("hi")
        call_kwargs = mock_api.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "Qwen/Qwen2.5-14B-Instruct"

    def test_empty_response_raises(self, valid_settings):
        mock_api = MagicMock()
        mock_api.chat.completions.create.return_value = _make_completion("   ")

        client = HFClient(settings=valid_settings, client=mock_api)
        with pytest.raises(LLMResponseError, match="empty response"):
            client.chat("hi")

    def test_auth_error_does_not_retry(self, valid_settings):
        mock_api = MagicMock()
        mock_api.chat.completions.create.side_effect = AuthenticationError(
            "Invalid token", response=_make_httpx_response(401), body=None
        )

        client = HFClient(settings=valid_settings, client=mock_api)
        with pytest.raises(LLMAuthError):
            client.chat("hi")
        assert mock_api.chat.completions.create.call_count == 1

    def test_rate_limit_retries_then_succeeds(self, valid_settings):
        mock_api = MagicMock()
        rate_err = RateLimitError("429", response=_make_httpx_response(429), body=None)
        mock_api.chat.completions.create.side_effect = [
            rate_err,
            _make_completion("Recovered"),
        ]

        client = HFClient(settings=valid_settings, client=mock_api, backoff_base=0.0)
        with patch("llm.hf_client.time.sleep"):
            assert client.chat("hi") == "Recovered"
        assert mock_api.chat.completions.create.call_count == 2

    def test_rate_limit_exhausted_raises(self, valid_settings):
        mock_api = MagicMock()
        rate_err = RateLimitError("429", response=_make_httpx_response(429), body=None)
        mock_api.chat.completions.create.side_effect = rate_err

        client = HFClient(settings=valid_settings, client=mock_api, backoff_base=0.0)
        with patch("llm.hf_client.time.sleep"):
            with pytest.raises(LLMRateLimitError):
                client.chat("hi")
        assert mock_api.chat.completions.create.call_count == 3

    def test_timeout_exhausted_raises(self, valid_settings):
        mock_api = MagicMock()
        req = httpx.Request("POST", "https://router.huggingface.co/v1/chat/completions")
        mock_api.chat.completions.create.side_effect = APITimeoutError(request=req)

        client = HFClient(settings=valid_settings, client=mock_api, backoff_base=0.0)
        with patch("llm.hf_client.time.sleep"):
            with pytest.raises(LLMTimeoutError):
                client.chat("hi")

    def test_connection_error_exhausted_raises(self, valid_settings):
        mock_api = MagicMock()
        req = httpx.Request("POST", "https://router.huggingface.co/v1/chat/completions")
        mock_api.chat.completions.create.side_effect = APIConnectionError(request=req)

        client = HFClient(settings=valid_settings, client=mock_api, backoff_base=0.0)
        with patch("llm.hf_client.time.sleep"):
            with pytest.raises(LLMError, match="Could not connect"):
                client.chat("hi")

    def test_otpm_reduces_max_tokens_and_succeeds(self, valid_settings):
        mock_api = MagicMock()
        otpm_err = RateLimitError(
            "OTPM: Limit 1000, Requested 1534. reduce max_tokens and try again.",
            response=_make_httpx_response(429),
            body=None,
        )
        mock_api.chat.completions.create.side_effect = [
            otpm_err,
            _make_completion("Reduced OK"),
        ]

        client = HFClient(settings=valid_settings, client=mock_api, backoff_base=0.0)
        result = client.chat("hi", max_tokens=1500)
        assert result == "Reduced OK"
        second_call_tokens = mock_api.chat.completions.create.call_args_list[1].kwargs["max_tokens"]
        assert second_call_tokens <= 850

    def test_fallback_model_used_on_rate_limit(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_real_looking_test_token")
        monkeypatch.setenv("HF_MAX_RETRIES", "1")
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "openai/gpt-oss-20b")
        settings = load_settings()

        mock_api = MagicMock()
        rate_err = RateLimitError("429", response=_make_httpx_response(429), body=None)
        mock_api.chat.completions.create.side_effect = [
            rate_err,
            _make_completion("Fallback OK"),
        ]

        client = HFClient(settings=settings, client=mock_api, backoff_base=0.0)
        assert client.chat("hi") == "Fallback OK"
        assert mock_api.chat.completions.create.call_args_list[1].kwargs["model"] == "openai/gpt-oss-20b"


class TestHFClientChatJson:
    def test_valid_json_with_schema(self, valid_settings):
        payload = {
            "job_title": "Python Engineer",
            "required_skills": ["Python", "SQL"],
            "keywords": ["Python", "SQL", "REST"],
        }
        mock_api = MagicMock()
        mock_api.chat.completions.create.return_value = _make_completion(
            f"```json\n{json.dumps(payload)}\n```"
        )

        client = HFClient(settings=valid_settings, client=mock_api)
        result = client.chat_json("Extract JD", schema_name="jd_analysis")
        assert result["job_title"] == "Python Engineer"
        assert mock_api.chat.completions.create.call_count == 1

    def test_repairs_malformed_json(self, valid_settings):
        valid_payload = {
            "job_title": "Data Engineer",
            "required_skills": ["Python"],
            "keywords": ["Spark"],
        }
        mock_api = MagicMock()
        mock_api.chat.completions.create.side_effect = [
            _make_completion("{not valid json"),
            _make_completion(json.dumps(valid_payload)),
        ]

        client = HFClient(settings=valid_settings, client=mock_api)
        result = client.chat_json("Extract JD", schema_name="jd_analysis", max_repair_attempts=2)
        assert result["job_title"] == "Data Engineer"
        assert mock_api.chat.completions.create.call_count == 2

    def test_repairs_schema_validation_failure(self, valid_settings):
        # Missing required 'keywords' on first attempt
        bad_payload = {"job_title": "Data Engineer", "required_skills": ["Python"]}
        good_payload = {
            "job_title": "Data Engineer",
            "required_skills": ["Python"],
            "keywords": ["Python"],
        }
        mock_api = MagicMock()
        mock_api.chat.completions.create.side_effect = [
            _make_completion(json.dumps(bad_payload)),
            _make_completion(json.dumps(good_payload)),
        ]

        client = HFClient(settings=valid_settings, client=mock_api)
        result = client.chat_json("Extract JD", schema_name="jd_analysis", max_repair_attempts=1)
        assert result == good_payload
        assert mock_api.chat.completions.create.call_count == 2

    def test_raises_after_repair_attempts_exhausted(self, valid_settings):
        mock_api = MagicMock()
        mock_api.chat.completions.create.return_value = _make_completion("still broken")

        client = HFClient(settings=valid_settings, client=mock_api)
        with pytest.raises(LLMResponseError, match="Failed to obtain valid JSON"):
            client.chat_json("Extract JD", max_repair_attempts=1)
        assert mock_api.chat.completions.create.call_count == 2

    def test_health_check(self, valid_settings):
        mock_api = MagicMock()
        mock_api.chat.completions.create.return_value = _make_completion("OK")
        client = HFClient(settings=valid_settings, client=mock_api)
        assert client.health_check() is True
