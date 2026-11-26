"""
document/pdf_writer.py
Generates a clean, single-column ATS-friendly PDF from an OptimizedCV using reportlab.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from config.settings import Settings, get_settings
from core.cv_optimizer import OptimizedCV
from utils.file_utils import timestamped_path
from utils.logger import get_logger

logger = get_logger(__name__)


def write_pdf(
    cv: OptimizedCV,
    output_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Path:
    """Write an OptimizedCV to a clean, single-column PDF file."""
    cfg = settings or get_settings()
    stem = Path(cv.source_file).stem if cv.source_file else "optimized_cv"
    path = output_path or timestamped_path(cfg.optimized_cvs_dir, f"{stem}_optimized", ".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(path),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    base = getSampleStyleSheet()
    accent = colors.HexColor("#1F4E79")

    name_style = ParagraphStyle(
        "CVName", parent=base["Heading1"], fontSize=17, textColor=accent, spaceAfter=4
    )
    contact_style = ParagraphStyle(
        "CVContact", parent=base["Normal"], fontSize=9.5, textColor=colors.dimgray, spaceAfter=8
    )
    section_style = ParagraphStyle(
        "CVSection",
        parent=base["Heading2"],
        fontSize=11,
        textColor=accent,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "CVBody", parent=base["Normal"], fontSize=10, leading=13, spaceAfter=3
    )
    role_style = ParagraphStyle(
        "CVRole", parent=base["Normal"], fontSize=10.5, leading=13, spaceBefore=4, spaceAfter=2
    )
    bullet_style = ParagraphStyle(
        "CVBullet",
        parent=base["Normal"],
        fontSize=10,
        leading=13,
        leftIndent=14,
        spaceAfter=2,
    )

    story: list = []

    story.append(Paragraph(escape(cv.full_name or "Candidate Name"), name_style))
    contact = " | ".join(x for x in (cv.email, cv.phone, cv.linkedin) if x)
    if contact:
        story.append(Paragraph(escape(contact), contact_style))

    if cv.summary:
        story.append(Paragraph("PROFESSIONAL SUMMARY", section_style))
        story.append(Paragraph(escape(cv.summary), body_style))

    if cv.skills:
        story.append(Paragraph("CORE SKILLS", section_style))
        story.append(Paragraph(escape(", ".join(cv.skills)), body_style))

    if cv.experience:
        story.append(Paragraph("PROFESSIONAL EXPERIENCE", section_style))
        for exp in cv.experience:
            header = " | ".join(
                str(exp.get(k, "")).strip()
                for k in ("title", "company", "duration")
                if exp.get(k)
            )
            if header:
                story.append(Paragraph(f"<b>{escape(header)}</b>", role_style))
            for bullet in exp.get("bullets", []):
                story.append(Paragraph(f"• {escape(str(bullet).strip())}", bullet_style))

    if cv.projects:
        story.append(Paragraph("PROJECTS", section_style))
        for proj in cv.projects:
            name = escape(str(proj.get("name", "")).strip())
            desc = escape(str(proj.get("description", "")).strip())
            text = f"<b>{name}:</b> {desc}" if name else desc
            story.append(Paragraph(text, body_style))

    if cv.education:
        story.append(Paragraph("EDUCATION", section_style))
        for ed in cv.education:
            line = " | ".join(
                str(ed.get(k, "")).strip()
                for k in ("degree", "institution", "year")
                if ed.get(k)
            )
            if line:
                story.append(Paragraph(escape(line), body_style))

    if cv.certifications:
        story.append(Paragraph("CERTIFICATIONS", section_style))
        for cert in cv.certifications:
            story.append(Paragraph(f"• {escape(cert)}", bullet_style))

    if cv.achievements:
        story.append(Paragraph("ACHIEVEMENTS", section_style))
        for ach in cv.achievements:
            story.append(Paragraph(f"• {escape(ach)}", bullet_style))

    story.append(Spacer(1, 6))
    doc.build(story)
    logger.info("Generated optimized PDF: %s", path)
    return path
