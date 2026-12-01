"""
config/settings.py
Loads environment variables from .env and exposes a typed Settings dataclass.
Raises descriptive errors on missing required fields.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Resolve .env relative to the project root (two levels up from this file)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)


@dataclass(frozen=True)
class Settings:
    # --- HuggingFace / Primary LLM ---
    hf_token: str
    hf_model_id: str
    hf_api_base: str
    hf_max_tokens: int
    hf_temperature: float
    hf_timeout_seconds: int
    hf_max_retries: int

    # --- Embeddings ---
    embed_model_id: str
    semantic_similarity_threshold: float

    # --- Application paths ---
    log_level: str
    log_file: Path
    data_dir: Path
    output_dir: Path
    project_root: Path

    # --- Fallback LLMs ---
    llm_fallback_models: tuple[str, ...] = ()
    llm_fallback_base: str = ""
    llm_fallback_token: str = ""
    llm_fallback_model: str = ""

    # --- Derived paths ---
    uploads_dir: Path = field(init=False)
    jd_dir: Path = field(init=False)
    company_dir: Path = field(init=False)
    session_dir: Path = field(init=False)
    optimized_cvs_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        # Use object.__setattr__ because the dataclass is frozen
        object.__setattr__(self, "uploads_dir", self.data_dir / "uploads")
        object.__setattr__(self, "jd_dir", self.data_dir / "jd")
        object.__setattr__(self, "company_dir", self.data_dir / "company")
        object.__setattr__(self, "session_dir", self.data_dir / "session")
        object.__setattr__(self, "optimized_cvs_dir", self.output_dir / "optimized_cvs")
        object.__setattr__(self, "reports_dir", self.output_dir / "reports")

        # Ensure directories exist
        for attr in ("uploads_dir", "jd_dir", "company_dir", "session_dir",
                     "optimized_cvs_dir", "reports_dir"):
            getattr(self, attr).mkdir(parents=True, exist_ok=True)

        self.log_file.parent.mkdir(parents=True, exist_ok=True)


def _require(key: str, default: Optional[str] = None) -> str:
    value = os.environ.get(key, default)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            f"Copy .env.example to .env and populate it."
        )
    return value


def _optional(key: str, default: str) -> str:
    return os.environ.get(key, default)


def load_settings() -> Settings:
    """Load and validate all settings. Call once at startup."""
    root = _PROJECT_ROOT
    raw_fallbacks = _optional("LLM_FALLBACK_MODELS", "openai/gpt-oss-20b,openai/gpt-oss-120b")
    fallback_models = tuple(m.strip() for m in raw_fallbacks.split(",") if m.strip())
    return Settings(
        hf_token=_require("HF_TOKEN"),
        hf_model_id=_optional("HF_MODEL_ID", "Qwen/Qwen2.5-72B-Instruct"),
        hf_api_base=_optional("HF_API_BASE", "https://router.huggingface.co/v1"),
        hf_max_tokens=int(_optional("HF_MAX_TOKENS", "4096")),
        hf_temperature=float(_optional("HF_TEMPERATURE", "0.3")),
        hf_timeout_seconds=int(_optional("HF_TIMEOUT_SECONDS", "120")),
        hf_max_retries=int(_optional("HF_MAX_RETRIES", "3")),
        llm_fallback_models=fallback_models,
        llm_fallback_base=_optional("LLM_FALLBACK_BASE", ""),
        llm_fallback_token=_optional("LLM_FALLBACK_TOKEN", ""),
        llm_fallback_model=_optional("LLM_FALLBACK_MODEL", ""),
        embed_model_id=_optional("EMBED_MODEL_ID", "BAAI/bge-small-en-v1.5"),
        semantic_similarity_threshold=float(
            _optional("SEMANTIC_SIMILARITY_THRESHOLD", "0.78")
        ),
        log_level=_optional("LOG_LEVEL", "INFO"),
        log_file=root / _optional("LOG_FILE", "logs/app.log"),
        data_dir=root / _optional("DATA_DIR", "data"),
        output_dir=root / _optional("OUTPUT_DIR", "output"),
        project_root=root,
    )


# Module-level singleton — imported by other modules
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Return the cached Settings singleton (lazy-loaded)."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings
