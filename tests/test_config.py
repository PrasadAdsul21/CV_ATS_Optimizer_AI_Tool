"""tests/test_config.py — Tests for config/settings.py"""
from __future__ import annotations

import pytest
from config.settings import load_settings, get_settings, Settings


class TestLoadSettings:
    def test_loads_successfully_with_env(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_abc123")
        s = load_settings()
        assert s.hf_token == "hf_abc123"
        assert isinstance(s, Settings)

    def test_default_model_id(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_abc")
        monkeypatch.delenv("HF_MODEL_ID", raising=False)
        s = load_settings()
        assert s.hf_model_id == "Qwen/Qwen2.5-72B-Instruct"

    def test_custom_model_id(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_abc")
        monkeypatch.setenv("HF_MODEL_ID", "Qwen/Qwen3-30B-A3B-Instruct-2507")
        s = load_settings()
        assert s.hf_model_id == "Qwen/Qwen3-30B-A3B-Instruct-2507"

    def test_raises_on_missing_hf_token(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        with pytest.raises(EnvironmentError, match="HF_TOKEN"):
            load_settings()

    def test_derived_paths_created(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        s = load_settings()
        assert s.uploads_dir.exists()
        assert s.session_dir.exists()
        assert s.reports_dir.exists()

    def test_similarity_threshold_float(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_x")
        monkeypatch.setenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.85")
        s = load_settings()
        assert s.semantic_similarity_threshold == pytest.approx(0.85)


class TestGetSettings:
    def test_returns_singleton(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_singleton")
        import config.settings as cs
        cs._settings = None  # reset
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
        cs._settings = None  # cleanup
