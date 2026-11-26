"""tests/test_skill_matcher.py — Tests for core/skill_matcher.py"""
from __future__ import annotations

import numpy as np

from core.cv_parser import CVProfile
from core.jd_extractor import JDProfile
from core.skill_matcher import match_jd_to_cv


class _FakeEmbedder:
    """Deterministic orthogonal-vector embedder for fast, offline testing."""

    def encode(self, sentences: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        vecs = []
        for s in sentences:
            sl = s.lower()
            if "container" in sl or "kubernetes" in sl or "k8s" in sl:
                vecs.append([1.0, 0.0, 0.0, 0.0, 0.0])
            elif "backend" in sl or "python" in sl or "engineer" in sl:
                vecs.append([0.0, 1.0, 0.0, 0.0, 0.0])
            elif "rust" in sl:
                vecs.append([0.0, 0.0, 1.0, 0.0, 0.0])
            elif "graphql" in sl:
                vecs.append([0.0, 0.0, 0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 0.0, 0.0, 1.0])
        return np.array(vecs, dtype=float)


def test_match_jd_to_cv_exact_semantic_and_missing():
    jd = JDProfile(
        job_title="Senior Python Engineer",
        required_skills=["Python", "Kubernetes", "Rust"],
        preferred_skills=["GraphQL"],
        experience_years=5,
        keywords=["Python", "Kubernetes", "Rust", "CI/CD"],
    )
    cv = CVProfile(
        source_file="cv.pdf",
        raw_text="Senior Python Engineer with 6 years experience. Built CI/CD and container orchestration.",
        experience=[
            {
                "title": "Senior Python Engineer",
                "company": "Acme",
                "duration": "2019-2024",
                "bullets": ["Built CI/CD pipelines and container orchestration"],
            }
        ],
        skills=["Python", "CI/CD", "container orchestration"],
        detected_sections=["experience", "skills"],
    )

    result = match_jd_to_cv(jd, cv, threshold=0.78, embedder=_FakeEmbedder())

    assert "Python" in result.exact_matches
    assert any(sm.jd_skill == "Kubernetes" for sm in result.semantic_matches)
    assert "Rust" in result.missing_required_skills
    assert "GraphQL" in result.missing_preferred_skills
    assert result.role_title_similarity == 1.0
    assert result.role_title_mismatch is False
    assert result.experience_gap_years == 0
