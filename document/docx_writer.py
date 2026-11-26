"""
document/docx_writer.py
Generates an editable, clean, ATS-friendly DOCX from an OptimizedCV.
Single-column layout with standard headings and bullet points (no ATS-hostile tables).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from docx import Document
from docx.shared import Inches, Pt, RGBColor

from config.settings import Settings, get_settings
from core.cv_optimizer import OptimizedCV
from utils.file_utils import timestamped_path
from utils.logger import get_logger

logger = get_logger(__name__)


def _add_section_heading(doc: Document, title: str) -> None:
    p = doc.add_heading(title.upper(), level=2)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    for run in p.runs:
        run.font.name = "Calibri"
        run.font.size = Pt(11)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)


def write_docx(
    cv: OptimizedCV,
    output_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Path:
    """Write an OptimizedCV to a styled, editable DOCX file."""
    cfg = settings or get_settings()
    stem = Path(cv.source_file).stem if cv.source_file else "optimized_cv"
    path = output_path or timestamped_path(cfg.optimized_cvs_dir, f"{stem}_optimized", ".docx")
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # Name & Contact
    name_p = doc.add_paragraph()
    name_p.paragraph_format.space_after = Pt(2)
    name_run = name_p.add_run(cv.full_name or "Candidate Name")
    name_run.font.name = "Calibri"
    name_run.font.size = Pt(18)
    name_run.font.bold = True
    name_run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    contact_parts = [x for x in (cv.email, cv.phone, cv.linkedin) if x]
    if contact_parts:
        cp = doc.add_paragraph(" | ".join(contact_parts))
        cp.paragraph_format.space_after = Pt(6)

    # Summary
    if cv.summary:
        _add_section_heading(doc, "Professional Summary")
        doc.add_paragraph(cv.summary)

    # Skills
    if cv.skills:
        _add_section_heading(doc, "Core Skills")
        doc.add_paragraph(", ".join(cv.skills))

    # Experience
    if cv.experience:
        _add_section_heading(doc, "Professional Experience")
        for exp in cv.experience:
            title = str(exp.get("title", "")).strip()
            company = str(exp.get("company", "")).strip()
            duration = str(exp.get("duration", "")).strip()
            header_line = " | ".join(x for x in (title, company, duration) if x)
            hp = doc.add_paragraph()
            hp.paragraph_format.space_before = Pt(4)
            hp.paragraph_format.space_after = Pt(2)
            hr = hp.add_run(header_line)
            hr.bold = True

            for bullet in exp.get("bullets", []):
                bp = doc.add_paragraph(str(bullet).strip(), style="List Bullet")
                bp.paragraph_format.space_after = Pt(1)

    # Projects
    if cv.projects:
        _add_section_heading(doc, "Projects")
        for proj in cv.projects:
            pp = doc.add_paragraph()
            name = str(proj.get("name", "")).strip()
            desc = str(proj.get("description", "")).strip()
            if name:
                r = pp.add_run(f"{name}: ")
                r.bold = True
            if desc:
                pp.add_run(desc)

    # Education
    if cv.education:
        _add_section_heading(doc, "Education")
        for ed in cv.education:
            line = " | ".join(
                str(ed.get(k, "")).strip()
                for k in ("degree", "institution", "year")
                if ed.get(k)
            )
            if line:
                doc.add_paragraph(line)

    # Certifications
    if cv.certifications:
        _add_section_heading(doc, "Certifications")
        for cert in cv.certifications:
            doc.add_paragraph(cert, style="List Bullet")

    # Achievements
    if cv.achievements:
        _add_section_heading(doc, "Achievements")
        for ach in cv.achievements:
            doc.add_paragraph(ach, style="List Bullet")

    doc.save(str(path))
    logger.info("Generated optimized DOCX: %s", path)
    return path
