"""
llm/hf_client.py
Reusable Hugging Face Inference API client (OpenAI-compatible router).
Handles retries, rate limits, timeouts, JSON extraction, and schema repair.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from config.settings import Settings, get_settings
from utils.logger import get_logger
from utils.validators import validate_against_schema

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class LLMError(Exception):
    """Base exception for all LLM client errors."""


class LLMAuthError(LLMError):
    """Raised when the Hugging Face token is missing, placeholder, or rejected."""


class LLMRateLimitError(LLMError):
    """Raised when rate limits / quota are exceeded after all retries."""


class LLMTimeoutError(LLMError):
    """Raised when the API request times out after all retries."""


class LLMResponseError(LLMError):
    """Raised when the LLM returns empty, malformed, or schema-invalid output."""


# ---------------------------------------------------------------------------
# JSON Extraction Helpers
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_from_text(raw: str) -> Any:
    """
    Parse JSON from an LLM response that may include markdown code fences
    or surrounding explanatory text.
    Raises json.JSONDecodeError if no valid JSON object/array can be parsed.
    """
    text = raw.strip()
    if not text:
        raise json.JSONDecodeError("Empty response", text, 0)

    # 1. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        fenced = fence_match.group(1).strip()
        try:
            return json.loads(fenced)
        except json.JSONDecodeError:
            pass

    # 3. First outermost { ... } or [ ... ] block
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            candidate = text[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    raise json.JSONDecodeError("No valid JSON found in LLM response", text, 0)


# ---------------------------------------------------------------------------
# Hugging Face Client
# ---------------------------------------------------------------------------

class HFClient:
    """
    Model-agnostic client for Hugging Face Inference Providers
    (via OpenAI-compatible router at router.huggingface.co/v1).
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_id: Optional[str] = None,
        client: Optional[OpenAI] = None,
        backoff_base: float = 2.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_id = model_id or self.settings.hf_model_id
        self.backoff_base = backoff_base

        self._client = client or OpenAI(
            base_url=self.settings.hf_api_base,
            api_key=self.settings.hf_token,
            timeout=float(self.settings.hf_timeout_seconds),
        )

    def _validate_token_configured(self) -> None:
        token = (self.settings.hf_token or "").strip()
        if not token or token == "hf_your_token_here":
            raise LLMAuthError(
                "HF_TOKEN is not configured. Set a valid Hugging Face token in .env "
                "(https://huggingface.co/settings/tokens)."
            )

    def _chat_single(
        self,
        api_client: OpenAI,
        target_model: str,
        messages: list[dict[str, str]],
        tokens: int,
        temp: float,
    ) -> str:
        """Execute a single chat completion with retries and OTPM max_tokens reduction."""
        max_retries = max(1, self.settings.hf_max_retries)
        current_tokens = tokens
        last_exc: Optional[Exception] = None

        for attempt in range(max_retries):
            try:
                logger.debug(
                    "LLM chat request model=%s max_tokens=%d attempt=%d/%d",
                    target_model,
                    current_tokens,
                    attempt + 1,
                    max_retries,
                )
                response = api_client.chat.completions.create(
                    model=target_model,
                    messages=messages,
                    max_tokens=current_tokens,
                    temperature=temp,
                )
                content = response.choices[0].message.content if response.choices else None
                if not content or not content.strip():
                    raise LLMResponseError("LLM returned an empty response.")
                return content.strip()

            except AuthenticationError as exc:
                logger.error("Hugging Face authentication failed: %s", exc)
                raise LLMAuthError(
                    "Hugging Face authentication failed. Verify HF_TOKEN in .env."
                ) from exc

            except RateLimitError as exc:
                last_exc = exc
                msg = str(exc)
                logger.warning("Rate limit hit on %s (attempt %d/%d): %s", target_model, attempt + 1, max_retries, msg)
                # Auto-reduce max_tokens if provider enforces an OTPM cap
                if "reduce max_tokens" in msg.lower() or "otpm" in msg.lower():
                    limit_match = re.search(r"Limit\s+(\d+)", msg, re.IGNORECASE)
                    cap = int(limit_match.group(1)) - 150 if limit_match else 850
                    reduced = max(400, min(current_tokens - 200, cap))
                    if reduced < current_tokens:
                        logger.info("Reducing max_tokens %d -> %d for %s", current_tokens, reduced, target_model)
                        current_tokens = reduced
                        continue
                if attempt < max_retries - 1:
                    time.sleep(self.backoff_base * (2 ** attempt))
                else:
                    raise LLMRateLimitError(
                        "LLM rate limit exceeded after retries. "
                        "Check your provider credits/limits or try again later."
                    ) from exc

            except APITimeoutError as exc:
                last_exc = exc
                logger.warning("HF request timed out (attempt %d/%d): %s", attempt + 1, max_retries, exc)
                if attempt < max_retries - 1:
                    time.sleep(self.backoff_base * (2 ** attempt))
                else:
                    raise LLMTimeoutError(
                        f"Hugging Face API timed out after {max_retries} attempts."
                    ) from exc

            except APIConnectionError as exc:
                last_exc = exc
                logger.warning("HF connection error (attempt %d/%d): %s", attempt + 1, max_retries, exc)
                if attempt < max_retries - 1:
                    time.sleep(self.backoff_base * (2 ** attempt))
                else:
                    raise LLMError(
                        f"Could not connect to Hugging Face API after {max_retries} attempts: {exc}"
                    ) from exc

            except APIStatusError as exc:
                status = getattr(exc, "status_code", 0)
                if status in (401, 403):
                    raise LLMAuthError(f"Hugging Face auth/permission error ({status}): {exc}") from exc
                if status == 402:
                    raise LLMRateLimitError(
                        "Hugging Face monthly inference credits exhausted (HTTP 402). "
                        "Add credits / upgrade to PRO at https://huggingface.co/settings/billing, "
                        "or point HF_API_BASE in .env to a local Ollama/OpenAI-compatible endpoint."
                    ) from exc
                if status == 429:
                    last_exc = exc
                    if attempt < max_retries - 1:
                        time.sleep(self.backoff_base * (2 ** attempt))
                        continue
                    raise LLMRateLimitError(f"Rate limit (429): {exc}") from exc
                if 500 <= status < 600 and attempt < max_retries - 1:
                    last_exc = exc
                    logger.warning("HF server error %d (attempt %d/%d)", status, attempt + 1, max_retries)
                    time.sleep(self.backoff_base * (2 ** attempt))
                    continue
                raise LLMError(f"Hugging Face API error ({status}): {exc}") from exc

        raise LLMError(f"LLM request failed: {last_exc}")

    def chat(
        self,
        prompt: str,
        system_message: str = "You are a helpful, accurate AI assistant.",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        model_id: Optional[str] = None,
    ) -> str:
        """
        Send a chat completion request with exponential-backoff retries and
        automatic fallback to configured open-weight models / secondary provider
        if rate limits (429/402) are exceeded.

        Returns:
            Stripped assistant message text.
        """
        self._validate_token_configured()

        target_model = model_id or self.model_id
        tokens = max_tokens if max_tokens is not None else self.settings.hf_max_tokens
        temp = temperature if temperature is not None else self.settings.hf_temperature

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]

        try:
            return self._chat_single(self._client, target_model, messages, tokens, temp)
        except LLMRateLimitError as primary_err:
            # Try same-provider open-weight fallback models (only if model_id wasn't explicitly pinned)
            if model_id is None:
                for fb_model in self.settings.llm_fallback_models:
                    if fb_model == target_model:
                        continue
                    logger.warning("Falling back from %s to %s due to rate limit", target_model, fb_model)
                    try:
                        return self._chat_single(self._client, fb_model, messages, tokens, temp)
                    except LLMRateLimitError:
                        continue

            # Try optional secondary open-source provider (e.g. OpenRouter or Ollama)
            has_fb_token = bool(self.settings.llm_fallback_token.strip()) or "localhost" in self.settings.llm_fallback_base
            if self.settings.llm_fallback_base and self.settings.llm_fallback_model and has_fb_token:
                logger.warning(
                    "Falling back to secondary provider %s (%s)",
                    self.settings.llm_fallback_base,
                    self.settings.llm_fallback_model,
                )
                fb_client = OpenAI(
                    base_url=self.settings.llm_fallback_base,
                    api_key=self.settings.llm_fallback_token or "ollama",
                    timeout=float(self.settings.hf_timeout_seconds),
                )
                return self._chat_single(
                    fb_client, self.settings.llm_fallback_model, messages, tokens, temp
                )

            raise primary_err

    def chat_json(
        self,
        prompt: str,
        system_message: str = (
            "You are a precise data extraction assistant. "
            "Respond ONLY with valid JSON matching the requested schema. "
            "Do not include markdown commentary outside JSON."
        ),
        schema_name: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        max_repair_attempts: int = 2,
    ) -> dict[str, Any]:
        """
        Send a prompt expecting a JSON object response, optionally validating
        against a schema in schemas/<schema_name>.schema.json.
        Automatically attempts a repair prompt if parsing or validation fails.
        """
        raw = self.chat(
            prompt=prompt,
            system_message=system_message,
            max_tokens=max_tokens,
            temperature=temperature if temperature is not None else 0.1,
        )

        last_error = ""
        for repair_idx in range(max_repair_attempts + 1):
            try:
                parsed = extract_json_from_text(raw)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")

                if schema_name:
                    errors = validate_against_schema(parsed, schema_name)
                    if errors:
                        raise ValueError("Schema validation errors:\n- " + "\n- ".join(errors))

                return parsed

            except (json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc)
                logger.debug("JSON parse/validation failed (try %d): %s\nRaw: %s", repair_idx + 1, last_error, raw[:500])

                if repair_idx >= max_repair_attempts:
                    break

                repair_prompt = (
                    "Your previous response was not valid JSON or failed schema validation.\n"
                    f"Error: {last_error}\n\n"
                    "Previous output:\n"
                    f"{raw[:2000]}\n\n"
                    "Return ONLY a corrected, valid JSON object with no extra text."
                )
                raw = self.chat(
                    prompt=repair_prompt,
                    system_message=system_message,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )

        raise LLMResponseError(
            f"Failed to obtain valid JSON after {max_repair_attempts + 1} attempts: {last_error}"
        )

    def health_check(self) -> bool:
        """
        Verify Hugging Face API connectivity and credentials with a minimal request.
        Returns True if the model responds, raises LLMError subclass on failure.
        """
        reply = self.chat(
            prompt="Reply with the single word: OK",
            system_message="You are a health-check responder.",
            max_tokens=10,
            temperature=0.0,
        )
        return bool(reply)
