"""
core/skill_matcher.py
Deterministic + semantic JD-to-CV matching using BGE embeddings (local, no API).
Identifies exact matches, semantic matches, missing skills, weakly demonstrated skills,
missing keywords, role-title alignment, and experience gaps.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Protocol

import numpy as np

from config.settings import get_settings
from core.cv_parser import CVProfile
from core.jd_extractor import JDProfile
from utils.logger import get_logger
from utils.text_cleaner import extract_years_of_experience

logger = get_logger(__name__)


class EmbedderProtocol(Protocol):
    def encode(self, sentences: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        ...


_embedder_cache: dict[str, Any] = {}


def get_embedder(model_id: Optional[str] = None) -> Any:
    """Lazy-load and cache SentenceTransformer embedding model."""
    target = model_id or get_settings().embed_model_id
    if target not in _embedder_cache:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: %s", target)
        _embedder_cache[target] = SentenceTransformer(target)
    return _embedder_cache[target]


@dataclass
class SemanticMatch:
    jd_skill: str
    cv_evidence: str
    similarity: float


@dataclass
class MatchResult:
    exact_matches: list[str] = field(default_factory=list)
    semantic_matches: list[SemanticMatch] = field(default_factory=list)
    missing_required_skills: list[str] = field(default_factory=list)
    missing_preferred_skills: list[str] = field(default_factory=list)
    weakly_demonstrated_skills: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    role_title_similarity: float = 0.0
    role_title_mismatch: bool = False
    candidate_titles: list[str] = field(default_factory=list)
    jd_experience_years: Optional[int] = None
    cv_experience_years: Optional[int] = None
    experience_gap_years: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _term_in_text(term: str, text: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(term.strip()) + r"(?!\w)"
    return bool(re.search(pattern, text, re.IGNORECASE))


def _term_count_in_text(term: str, text: str) -> int:
    pattern = r"(?<!\w)" + re.escape(term.strip()) + r"(?!\w)"
    return len(re.findall(pattern, text, re.IGNORECASE))


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return np.matmul(a_norm, b_norm.T)


def _estimate_cv_years(cv: CVProfile) -> Optional[int]:
    """Estimate years of experience from raw text or number of experience entries."""
    from_text = extract_years_of_experience(cv.raw_text)
    if from_text is not None:
        return from_text
    if cv.experience:
        return max(1, len(cv.experience) * 2)
    return None


def match_jd_to_cv(
    jd: JDProfile,
    cv: CVProfile,
    threshold: Optional[float] = None,
    embedder: Optional[EmbedderProtocol] = None,
) -> MatchResult:
    """
    Compare a JDProfile against a CVProfile using exact + semantic matching.
    """
    sim_threshold = (
        threshold
        if threshold is not None
        else get_settings().semantic_similarity_threshold
    )

    cv_skills_lower = {s.strip().lower(): s.strip() for s in cv.skills if s.strip()}
    cv_evidence_pool = list(cv.skills)
    for exp in cv.experience:
        for bullet in exp.get("bullets", []):
            if bullet and str(bullet).strip():
                cv_evidence_pool.append(str(bullet).strip())
    for proj in cv.projects:
        desc = proj.get("description", "")
        if desc and str(desc).strip():
            cv_evidence_pool.append(str(desc).strip())

    # Dedupe evidence pool
    cv_evidence_pool = list(dict.fromkeys(cv_evidence_pool))

    all_jd_skills = list(dict.fromkeys(jd.required_skills + jd.preferred_skills))
    required_lower = {s.lower() for s in jd.required_skills}

    exact_matches: list[str] = []
    unmatched_skills: list[str] = []

    for skill in all_jd_skills:
        if skill.lower() in cv_skills_lower or _term_in_text(skill, cv.raw_text):
            exact_matches.append(skill)
        else:
            unmatched_skills.append(skill)

    # Semantic matching on unmatched skills
    semantic_matches: list[SemanticMatch] = []
    still_missing: list[str] = []

    if unmatched_skills and cv_evidence_pool:
        emb = embedder or get_embedder()
        jd_vecs = np.asarray(emb.encode(unmatched_skills, normalize_embeddings=True))
        cv_vecs = np.asarray(emb.encode(cv_evidence_pool, normalize_embeddings=True))
        sims = _cosine_matrix(jd_vecs, cv_vecs)

        for idx, skill in enumerate(unmatched_skills):
            best_col = int(np.argmax(sims[idx]))
            best_score = float(sims[idx, best_col])
            if best_score >= sim_threshold:
                semantic_matches.append(
                    SemanticMatch(
                        jd_skill=skill,
                        cv_evidence=cv_evidence_pool[best_col][:120],
                        similarity=round(best_score, 4),
                    )
                )
            else:
                still_missing.append(skill)
    else:
        still_missing = unmatched_skills

    missing_required = [s for s in still_missing if s.lower() in required_lower]
    missing_preferred = [s for s in still_missing if s.lower() not in required_lower]

    # Weakly demonstrated skills: exact match appears only once in raw_text and not in experience bullets
    exp_text = " ".join(
        " ".join(str(b) for b in exp.get("bullets", []))
        for exp in cv.experience
    )
    weakly_demonstrated: list[str] = []
    for skill in exact_matches:
        count = _term_count_in_text(skill, cv.raw_text)
        in_exp_bullets = _term_in_text(skill, exp_text) if exp_text else False
        if count <= 1 and (exp_text and not in_exp_bullets):
            weakly_demonstrated.append(skill)

    # Keyword coverage
    matched_keywords: list[str] = []
    missing_keywords: list[str] = []
    for kw in jd.keywords:
        if _term_in_text(kw, cv.raw_text) or kw.lower() in cv_skills_lower:
            matched_keywords.append(kw)
        else:
            missing_keywords.append(kw)

    # Role title alignment
    candidate_titles = [
        str(exp.get("title", "")).strip()
        for exp in cv.experience
        if str(exp.get("title", "")).strip()
    ]
    jd_titles = [jd.job_title] + list(jd.alt_titles)
    role_title_similarity = 0.0
    if candidate_titles and jd_titles:
        # Check exact/substring first
        if any(
            jt.lower() in ct.lower() or ct.lower() in jt.lower()
            for jt in jd_titles
            for ct in candidate_titles
        ):
            role_title_similarity = 1.0
        else:
            emb = embedder or get_embedder()
            jt_vecs = np.asarray(emb.encode(jd_titles, normalize_embeddings=True))
            ct_vecs = np.asarray(emb.encode(candidate_titles, normalize_embeddings=True))
            role_title_similarity = round(float(np.max(_cosine_matrix(jt_vecs, ct_vecs))), 4)
    elif jd.job_title.lower() in cv.raw_text.lower():
        role_title_similarity = 0.85

    role_title_mismatch = role_title_similarity < 0.60

    # Experience gap
    cv_years = _estimate_cv_years(cv)
    jd_years = jd.experience_years
    gap_years = max(0, jd_years - cv_years) if (jd_years is not None and cv_years is not None) else 0

    return MatchResult(
        exact_matches=exact_matches,
        semantic_matches=semantic_matches,
        missing_required_skills=missing_required,
        missing_preferred_skills=missing_preferred,
        weakly_demonstrated_skills=weakly_demonstrated,
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords,
        role_title_similarity=role_title_similarity,
        role_title_mismatch=role_title_mismatch,
        candidate_titles=candidate_titles,
        jd_experience_years=jd_years,
        cv_experience_years=cv_years,
        experience_gap_years=gap_years,
    )
