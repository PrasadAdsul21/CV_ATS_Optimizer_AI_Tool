"""
core/cv_parser.py
CV document parsing: routes to PDF/DOCX reader, then structures raw text.
Phase 1: extraction + basic section detection (LLM structuring is a Phase 2 stub).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from utils.file_utils import write_json
from utils.logger import get_logger
from utils.text_cleaner import clean_text
from utils.validators import assert_valid, validate_file_path
from document.pdf_reader import extract_pdf
from document.docx_reader import extract_docx

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class CVProfile:
    """Structured representation of a parsed CV."""
    source_file: str
    raw_text: str
    full_name: str = ""
    email: str = ""
    phone: str = ""
    linkedin: str = ""
    summary: str = ""
    experience: list[dict] = field(default_factory=list)      # [{title, company, duration, bullets}]
    skills: list[str] = field(default_factory=list)
    education: list[dict] = field(default_factory=list)       # [{degree, institution, year}]
    certifications: list[str] = field(default_factory=list)
    projects: list[dict] = field(default_factory=list)        # [{name, description}]
    achievements: list[str] = field(default_factory=list)
    detected_sections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    llm_structured: bool = False   # True once Phase 3 LLM structuring applied

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Section heading detection (deterministic regex)
# ---------------------------------------------------------------------------

_SECTION_PATTERNS: dict[str, list[str]] = {
    "summary":       [r"\b(summary|profile|objective|about me)\b"],
    "experience":    [r"\b(experience|employment|work history|career|positions? held)\b"],
    "skills":        [r"\b(skills?|technical skills?|competencies|expertise)\b"],
    "education":     [r"\b(education|academic|qualifications?|degrees?)\b"],
    "certifications":[r"\b(certifications?|certificates?|licen[sc]es?|credentials?)\b"],
    "projects":      [r"\b(projects?|portfolio)\b"],
    "achievements":  [r"\b(achievements?|accomplishments?|awards?|honours?|honors?)\b"],
}


def detect_sections(text: str) -> list[str]:
    """Return list of detected section names present in the text."""
    found: list[str] = []
    for section, patterns in _SECTION_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text, re.IGNORECASE):
                found.append(section)
                break
    return found


# ---------------------------------------------------------------------------
# Simple heuristic contact info extraction
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_PHONE_RE = re.compile(
    r"(?:\+?\d[\d\s\-().]{7,}\d)"
)
_LINKEDIN_RE = re.compile(r"linkedin\.com/in/[\w\-]+", re.IGNORECASE)


def _extract_contact(text: str) -> dict:
    """Heuristically extract email, phone, LinkedIn from text."""
    email_m = _EMAIL_RE.search(text)
    phone_m = _PHONE_RE.search(text)
    linkedin_m = _LINKEDIN_RE.search(text)
    return {
        "email": email_m.group(0) if email_m else "",
        "phone": phone_m.group(0).strip() if phone_m else "",
        "linkedin": linkedin_m.group(0) if linkedin_m else "",
    }


# ---------------------------------------------------------------------------
# Skills heuristic extraction
# ---------------------------------------------------------------------------

_KNOWN_SKILLS_PATTERNS = [
    r"\b(Python|Java|JavaScript|TypeScript|C\+\+|C#|Go|Rust|Ruby|PHP|Swift|Kotlin)\b",
    r"\b(React|Angular|Vue|Node\.js|Django|Flask|FastAPI|Spring|\.NET|Rails)\b",
    r"\b(SQL|PostgreSQL|MySQL|MongoDB|Redis|Elasticsearch|Cassandra|DynamoDB)\b",
    r"\b(AWS|Azure|GCP|Docker|Kubernetes|Terraform|Ansible|CI/CD|DevOps)\b",
    r"\b(Machine Learning|Deep Learning|NLP|Computer Vision|TensorFlow|PyTorch|scikit-learn)\b",
    r"\b(Agile|Scrum|Kanban|JIRA|Confluence|Git|GitHub|GitLab|Bitbucket)\b",
    r"\b(REST|GraphQL|gRPC|Microservices|API|OAuth|JWT|OpenID)\b",
    r"\b(Linux|Unix|Bash|PowerShell|Shell scripting)\b",
    r"\b(Excel|PowerPoint|Word|Tableau|Power BI|Looker|Pandas|NumPy)\b",
]


def _extract_skills_heuristic(text: str) -> list[str]:
    """Extract technology/skill mentions via pattern matching."""
    found: set[str] = set()
    for pat in _KNOWN_SKILLS_PATTERNS:
        matches = re.findall(pat, text, re.IGNORECASE)
        for m in matches:
            if isinstance(m, tuple):
                found.update(x for x in m if x)
            else:
                found.add(m)
    return sorted(found, key=str.lower)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def structure_cv_with_llm(
    profile: CVProfile,
    llm_client: Optional[Any] = None,
) -> CVProfile:
    """
    Use HFClient to extract structured employment history, skills, projects,
    education, certifications, and achievements into CVProfile.
    """
    if not profile.raw_text.strip():
        logger.warning("Skipping LLM structuring: CV raw_text is empty.")
        return profile

    from llm.hf_client import HFClient
    from llm.prompts.cv_analysis import SYSTEM_PROMPT, build_cv_analysis_prompt

    client = llm_client or HFClient()
    prompt = build_cv_analysis_prompt(profile.raw_text)
    data = client.chat_json(
        prompt=prompt,
        system_message=SYSTEM_PROMPT,
    )

    # Merge LLM skills with deterministic heuristic skills (case-insensitive dedupe)
    merged_skills: list[str] = []
    seen: set[str] = set()
    for skill in list(data.get("skills") or []) + profile.skills:
        s = str(skill).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            merged_skills.append(s)

    structured = CVProfile(
        source_file=profile.source_file,
        raw_text=profile.raw_text,
        full_name=(data.get("full_name") or profile.full_name or "").strip(),
        email=(data.get("email") or profile.email or "").strip(),
        phone=(data.get("phone") or profile.phone or "").strip(),
        linkedin=(data.get("linkedin") or profile.linkedin or "").strip(),
        summary=(data.get("summary") or profile.summary or "").strip(),
        experience=list(data.get("experience") or []),
        skills=merged_skills,
        education=list(data.get("education") or []),
        certifications=[str(c).strip() for c in (data.get("certifications") or []) if str(c).strip()],
        projects=list(data.get("projects") or []),
        achievements=[str(a).strip() for a in (data.get("achievements") or []) if str(a).strip()],
        detected_sections=profile.detected_sections,
        warnings=profile.warnings,
        llm_structured=True,
    )

    assert_valid(structured.to_dict(), "cv_data")
    logger.info(
        "CV structured via LLM: roles=%d, skills=%d, edu=%d",
        len(structured.experience),
        len(structured.skills),
        len(structured.education),
    )
    return structured


def parse_cv(
    file_path: str | Path,
    use_llm: bool = False,
    llm_client: Optional[Any] = None,
    save_json_path: Optional[str | Path] = None,
) -> CVProfile:
    """
    Parse a CV from a PDF or DOCX file.

    Args:
        file_path: Absolute or relative path to the CV file.
        use_llm: When True, run LLM-based structuring via HFClient.
        llm_client: Optional pre-configured HFClient instance.
        save_json_path: Optional path to persist structured CVProfile JSON.

    Returns:
        CVProfile dataclass with extracted information.
    """
    path = validate_file_path(file_path, (".pdf", ".docx", ".doc"))
    logger.info("Parsing CV: %s", path)

    # --- Route to appropriate reader ---
    if path.suffix.lower() == ".pdf":
        extraction = extract_pdf(path)
        raw_text = extraction.raw_text
        warnings = list(extraction.warnings)
    else:
        extraction = extract_docx(path)
        raw_text = extraction.raw_text
        warnings = list(extraction.warnings)

    if not raw_text.strip():
        warnings.append("No text could be extracted from this file.")
        logger.warning("Empty extraction result for: %s", path)

    # --- Heuristic analysis ---
    contact = _extract_contact(raw_text)
    detected_sections = detect_sections(raw_text)
    skills = _extract_skills_heuristic(raw_text)

    # Warn on missing critical sections
    for critical in ("experience", "skills", "education"):
        if critical not in detected_sections:
            warnings.append(
                f"Could not detect a '{critical}' section. "
                f"Ensure your CV has clearly labelled sections."
            )

    profile = CVProfile(
        source_file=str(path),
        raw_text=raw_text,
        email=contact["email"],
        phone=contact["phone"],
        linkedin=contact["linkedin"],
        skills=skills,
        detected_sections=detected_sections,
        warnings=warnings,
        llm_structured=False,
    )

    if use_llm:
        profile = structure_cv_with_llm(profile, llm_client=llm_client)

    if save_json_path is not None:
        write_json(Path(save_json_path), profile.to_dict())

    logger.info(
        "CV parsed: %d chars, sections=%s, skills=%d, llm=%s",
        len(raw_text), detected_sections, len(profile.skills), profile.llm_structured
    )
    return profile
