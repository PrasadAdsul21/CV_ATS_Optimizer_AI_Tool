"""
core/cv_optimizer.py
AI-assisted CV optimization grounded strictly in candidate evidence.
Never invents employers, titles, dates, metrics, or unverified skills.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Optional

from core.company_researcher import CompanyProfile
from core.cv_parser import CVProfile, detect_sections
from core.gap_analyzer import GapReport
from core.jd_extractor import JDProfile
from llm.hf_client import HFClient
from llm.prompts.cv_optimization import SYSTEM_PROMPT, build_cv_optimization_prompt
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class OptimizedCV:
    """Structured representation of an ATS-optimized CV."""
    source_file: str
    full_name: str = ""
    email: str = ""
    phone: str = ""
    linkedin: str = ""
    summary: str = ""
    experience: list[dict[str, Any]] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    education: list[dict[str, Any]] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    projects: list[dict[str, Any]] = field(default_factory=list)
    achievements: list[str] = field(default_factory=list)
    optimization_notes: list[str] = field(default_factory=list)
    optimized_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_plain_text(self) -> str:
        """Render clean plain text for deterministic re-scoring."""
        parts: list[str] = []
        if self.full_name:
            parts.append(self.full_name)
        contact = " | ".join(x for x in (self.email, self.phone, self.linkedin) if x)
        if contact:
            parts.append(contact)
        if self.summary:
            parts.extend(["\nPROFESSIONAL SUMMARY", self.summary])
        if self.experience:
            parts.append("\nEXPERIENCE")
            for exp in self.experience:
                header = " | ".join(
                    str(exp.get(k, "")).strip()
                    for k in ("title", "company", "duration")
                    if exp.get(k)
                )
                if header:
                    parts.append(header)
                for b in exp.get("bullets", []):
                    parts.append(f"- {b}")
        if self.skills:
            parts.extend(["\nSKILLS", ", ".join(self.skills)])
        if self.projects:
            parts.append("\nPROJECTS")
            for p in self.projects:
                parts.append(f"{p.get('name', '')}: {p.get('description', '')}".strip(": "))
        if self.education:
            parts.append("\nEDUCATION")
            for ed in self.education:
                parts.append(
                    " | ".join(
                        str(ed.get(k, "")).strip()
                        for k in ("degree", "institution", "year")
                        if ed.get(k)
                    )
                )
        if self.certifications:
            parts.append("\nCERTIFICATIONS")
            parts.extend(self.certifications)
        if self.achievements:
            parts.append("\nACHIEVEMENTS")
            parts.extend(f"- {a}" for a in self.achievements)
        return "\n".join(parts)

    def to_cv_profile(self) -> CVProfile:
        """Convert to CVProfile so the exact same ATS scorer can score it."""
        text = self.to_plain_text()
        return CVProfile(
            source_file=self.source_file,
            raw_text=text,
            full_name=self.full_name,
            email=self.email,
            phone=self.phone,
            linkedin=self.linkedin,
            summary=self.summary,
            experience=self.experience,
            skills=self.skills,
            education=self.education,
            certifications=self.certifications,
            projects=self.projects,
            achievements=self.achievements,
            detected_sections=detect_sections(text),
            warnings=[],  # Optimized output is clean single-column
            llm_structured=True,
        )


def optimize_cv(
    cv: CVProfile,
    jd: JDProfile,
    gap: GapReport,
    company: Optional[CompanyProfile] = None,
    confirmed_additions: Optional[list[str]] = None,
    llm_client: Optional[HFClient] = None,
) -> OptimizedCV:
    """
    Generate an ATS-optimized CV grounded in the candidate's existing evidence
    plus any skills/keywords explicitly confirmed by the user.
    """
    client = llm_client or HFClient()
    additions = [s.strip() for s in (confirmed_additions or []) if s and s.strip()]

    cv_payload = {
        "full_name": cv.full_name,
        "summary": cv.summary,
        "experience": cv.experience,
        "skills": cv.skills,
        "projects": cv.projects,
        "education": cv.education,
        "certifications": cv.certifications,
        "achievements": cv.achievements,
        "raw_text_excerpt": cv.raw_text[:3000] if not cv.experience else "",
    }
    jd_payload = {
        "job_title": jd.job_title,
        "required_skills": jd.required_skills,
        "preferred_skills": jd.preferred_skills,
        "keywords": jd.keywords[:30],
        "responsibilities": jd.responsibilities[:10],
    }

    prompt = build_cv_optimization_prompt(
        cv_data=cv_payload,
        jd_data=jd_payload,
        gap_data=gap.to_dict(),
        company_data=company.to_dict() if company else None,
        confirmed_additions=additions,
    )

    data = client.chat_json(
        prompt=prompt,
        system_message=SYSTEM_PROMPT,
    )

    # Dedupe skills case-insensitively while guaranteeing user-confirmed additions appear
    opt_skills: list[str] = []
    seen_skills: set[str] = set()
    for s in list(data.get("skills") or cv.skills) + additions:
        cleaned = str(s).strip()
        if cleaned and cleaned.lower() not in seen_skills:
            seen_skills.add(cleaned.lower())
            opt_skills.append(cleaned)

    notes = [
        str(n).strip() for n in (data.get("optimization_notes") or []) if str(n).strip()
    ]
    if additions:
        notes.append(f"Included user-confirmed keywords/skills: {', '.join(additions)}")

    optimized = OptimizedCV(
        source_file=cv.source_file,
        full_name=cv.full_name,
        email=cv.email,
        phone=cv.phone,
        linkedin=cv.linkedin,
        summary=(data.get("summary") or cv.summary).strip(),
        experience=list(data.get("experience") or cv.experience),
        skills=opt_skills,
        education=cv.education,
        certifications=cv.certifications,
        projects=list(data.get("projects") or cv.projects),
        achievements=cv.achievements,
        optimization_notes=notes,
    )

    logger.info("CV optimization complete: %d notes", len(optimized.optimization_notes))
    return optimized
