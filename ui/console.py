"""
ui/console.py
Rich-based interactive console menu with session state management.
Dispatches to core modules; handles keyboard interrupts gracefully.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from ui.progress import spinner
from utils.file_utils import list_files, read_json, read_text, safe_copy, write_json
from utils.logger import get_logger

logger = get_logger(__name__)
console = Console()

APP_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------

@dataclass
class SessionState:
    """Lightweight in-memory + on-disk session tracker."""
    company_profile_path: Optional[str] = None
    jd_profile_path: Optional[str] = None
    cv_file_path: Optional[str] = None
    cv_profile_path: Optional[str] = None
    match_result_path: Optional[str] = None
    ats_score_path: Optional[str] = None
    gap_report_path: Optional[str] = None
    optimized_cv_path: Optional[str] = None
    optimized_score_path: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def touch(self) -> None:
        self.updated_at = datetime.now().isoformat()

    def save(self, path: Path) -> None:
        self.touch()
        write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> "SessionState":
        if path.exists():
            try:
                data = read_json(path)
                return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
            except Exception as exc:
                logger.warning("Could not load session state: %s", exc)
        return cls()

    @property
    def has_company(self) -> bool:
        return bool(self.company_profile_path and Path(self.company_profile_path).exists())

    @property
    def has_jd(self) -> bool:
        return bool(self.jd_profile_path and Path(self.jd_profile_path).exists())

    @property
    def has_cv(self) -> bool:
        return bool(self.cv_file_path and Path(self.cv_file_path).exists())

    @property
    def has_cv_profile(self) -> bool:
        return bool(self.cv_profile_path and Path(self.cv_profile_path).exists())

    @property
    def has_match(self) -> bool:
        return bool(self.match_result_path and Path(self.match_result_path).exists())

    @property
    def has_score(self) -> bool:
        return bool(self.ats_score_path and Path(self.ats_score_path).exists())

    @property
    def has_gap(self) -> bool:
        return bool(self.gap_report_path and Path(self.gap_report_path).exists())

    @property
    def has_optimized(self) -> bool:
        return bool(self.optimized_cv_path and Path(self.optimized_cv_path).exists())


# ---------------------------------------------------------------------------
# Menu Item
# ---------------------------------------------------------------------------

@dataclass
class MenuItem:
    key: str
    label: str
    enabled_check: Callable[[SessionState], bool]
    handler: Callable[[SessionState, Any], None]
    requires: str = ""


# ---------------------------------------------------------------------------
# Helper UI & Loader functions
# ---------------------------------------------------------------------------

def _header(session: SessionState) -> Panel:
    """Render the application header panel."""
    title = Text(
        f"  AI Resume Intelligence & ATS Optimizer  v{APP_VERSION}  ",
        style="bold white on dark_blue",
    )
    status_rows = [
        ("Company",         session.company_profile_path if session.has_company else "[dim]Not loaded[/dim]", session.has_company),
        ("Job Description", session.jd_profile_path if session.has_jd else "[dim]Not loaded[/dim]", session.has_jd),
        ("CV File",         session.cv_file_path if session.has_cv else "[dim]Not loaded[/dim]", session.has_cv),
        ("Optimized CV",    session.optimized_cv_path if session.has_optimized else "[dim]Not generated[/dim]", session.has_optimized),
    ]
    lines: list[str] = []
    for label, value, ok in status_rows:
        icon = "[green]✓[/green]" if ok else "[yellow]○[/yellow]"
        short = Path(value).name if ok and value else value
        lines.append(f"  {icon}  {label:<20} {short}")

    body = "\n".join(lines)
    return Panel(
        f"[bold white]{title}[/bold white]\n\n[dim]Session Status[/dim]\n{body}",
        border_style="blue",
        padding=(0, 1),
    )


def _menu_table(items: list[MenuItem], session: SessionState) -> Table:
    """Render menu options as a Rich table."""
    table = Table(box=box.ROUNDED, show_header=False, padding=(0, 2), border_style="blue")
    table.add_column("Key", style="bold cyan", width=4)
    table.add_column("Label", min_width=42)
    table.add_column("Status", width=18)

    for item in items:
        enabled = item.enabled_check(session)
        label = item.label if enabled else f"[dim]{item.label}[/dim]"
        status = "[green]Ready[/green]" if enabled else f"[dim]Needs: {item.requires}[/dim]"
        table.add_row(item.key, label, status)

    return table


def _clear() -> None:
    console.clear()


def _pause() -> None:
    console.print()
    Prompt.ask("[dim]Press Enter to return to the menu[/dim]", default="")


def _read_multiline_input(prompt_msg: str) -> str:
    console.print(f"[cyan]{prompt_msg}[/cyan]")
    console.print("[dim]Paste text below. Type 'END' on a new line when finished:[/dim]")
    lines: list[str] = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _load_company(session: SessionState):
    if not session.has_company:
        return None
    from core.company_researcher import CompanyProfile
    data = read_json(Path(session.company_profile_path))
    return CompanyProfile(**{k: v for k, v in data.items() if k in CompanyProfile.__dataclass_fields__})


def _load_jd(session: SessionState):
    from core.jd_extractor import JDProfile
    data = read_json(Path(session.jd_profile_path))
    return JDProfile(**{k: v for k, v in data.items() if k in JDProfile.__dataclass_fields__})


def _load_cv(session: SessionState):
    from core.cv_parser import CVProfile, parse_cv
    if session.has_cv_profile:
        data = read_json(Path(session.cv_profile_path))
        return CVProfile(**{k: v for k, v in data.items() if k in CVProfile.__dataclass_fields__})
    return parse_cv(Path(session.cv_file_path))


def _load_match(session: SessionState):
    from core.skill_matcher import MatchResult, SemanticMatch
    data = read_json(Path(session.match_result_path))
    sm_list = [SemanticMatch(**m) for m in data.get("semantic_matches", [])]
    data["semantic_matches"] = sm_list
    return MatchResult(**{k: v for k, v in data.items() if k in MatchResult.__dataclass_fields__})


def _load_score(path_str: str):
    from core.ats_scorer import ATSScore
    data = read_json(Path(path_str))
    return ATSScore(**{k: v for k, v in data.items() if k in ATSScore.__dataclass_fields__})


def _load_gap(session: SessionState):
    from core.gap_analyzer import GapReport
    data = read_json(Path(session.gap_report_path))
    return GapReport(**{k: v for k, v in data.items() if k in GapReport.__dataclass_fields__})


def _load_optimized_cv(session: SessionState):
    from core.cv_optimizer import OptimizedCV
    data = read_json(Path(session.optimized_cv_path))
    return OptimizedCV(**{k: v for k, v in data.items() if k in OptimizedCV.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Menu Handlers (1–8)
# ---------------------------------------------------------------------------

def _handle_company_research(session: SessionState, settings: Any) -> None:
    """Menu 1: Analyze Company Background."""
    from core.company_researcher import analyze_company

    console.print(Panel("[bold]1. Analyze Company Background[/bold]", border_style="cyan"))
    company_name = Prompt.ask("Company name").strip()
    if not company_name:
        console.print("[red]Company name cannot be empty.[/red]")
        return
    website = Prompt.ask("Official website URL (optional, press Enter to skip)", default="").strip()
    notes = Prompt.ask("Additional context / product notes (optional)", default="").strip()

    with spinner("Analyzing company background with Qwen2.5..."):
        profile, saved_path, warnings = analyze_company(
            company_name=company_name,
            website=website,
            additional_context=notes,
            settings=settings,
        )

    for w in warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")

    session.company_profile_path = str(saved_path)

    console.print(
        Panel(
            f"[bold]{profile.company_name}[/bold] ({profile.domain})\n"
            f"[dim]Size:[/dim] {profile.size_estimate} | [dim]Website:[/dim] {profile.website or 'N/A'}\n\n"
            f"[cyan]Products/Services:[/cyan] {', '.join(profile.products_services) or 'N/A'}\n"
            f"[cyan]Tech Environment:[/cyan] {', '.join(profile.tech_environment) or 'N/A'}\n"
            f"[cyan]Insights:[/cyan] {profile.insights}\n"
            f"[dim]Sources: {', '.join(profile.sources)}[/dim]",
            title="Company Intelligence",
            border_style="green",
        )
    )


def _handle_jd_analysis(session: SessionState, settings: Any) -> None:
    """Menu 2: Analyze Job Description."""
    from core.jd_extractor import analyze_jd

    console.print(Panel("[bold]2. Analyze Job Description[/bold]", border_style="cyan"))
    existing = list_files(settings.jd_dir, (".txt", ".md"))
    if existing:
        console.print("\n[dim]Text files in data/jd/:[/dim]")
        for idx, f in enumerate(existing, 1):
            console.print(f"  [cyan]{idx}.[/cyan] {f.name}")

    mode_or_text = Prompt.ask(
        "Press [bold]Enter[/bold] to paste JD, or type [bold]file[/bold] to load from a file",
        default="paste",
    ).strip()

    if mode_or_text.lower() == "file":
        path_str = Prompt.ask("Enter path to JD text file").strip()
        jd_text = read_text(Path(path_str))
    elif mode_or_text.lower() in ("paste", ""):
        jd_text = _read_multiline_input("Paste the Job Description")
    else:
        # User pasted the JD text directly at the first prompt
        jd_text = mode_or_text

    if not jd_text.strip():
        console.print("[red]Job Description text cannot be empty.[/red]")
        return

    company = _load_company(session)
    if company:
        console.print(f"[dim]Using loaded company context: {company.company_name} ({company.domain})[/dim]")

    with spinner("Extracting JD requirements & ATS keywords..."):
        jd, saved_path = analyze_jd(jd_text, company=company, settings=settings)

    session.jd_profile_path = str(saved_path)

    console.print(
        Panel(
            f"[bold]{jd.job_title}[/bold] ({jd.seniority_level})\n"
            f"[dim]Company Context:[/dim] {company.company_name if company else 'None'}\n"
            f"[dim]Alt Titles:[/dim] {', '.join(jd.alt_titles) or 'None'}\n"
            f"[dim]Experience:[/dim] {jd.experience_years if jd.experience_years is not None else 'Not specified'} years\n\n"
            f"[cyan]Required Skills ({len(jd.required_skills)}):[/cyan] {', '.join(jd.required_skills) or 'None'}\n"
            f"[cyan]Preferred Skills ({len(jd.preferred_skills)}):[/cyan] {', '.join(jd.preferred_skills) or 'None'}\n"
            f"[cyan]ATS Keywords ({len(jd.keywords)}):[/cyan] {', '.join(jd.keywords[:20])}",
            title="JD Analysis Complete",
            border_style="green",
        )
    )


def _handle_select_cv(session: SessionState, settings: Any) -> None:
    """Menu 3: Select Existing CV."""
    from core.cv_parser import parse_cv, structure_cv_with_llm

    console.print(Panel("[bold]3. Select Existing CV[/bold]", border_style="cyan"))
    existing = list_files(settings.uploads_dir, (".pdf", ".docx"))
    if existing:
        console.print("\n[dim]Files already in data/uploads/:[/dim]")
        for i, f in enumerate(existing, 1):
            console.print(f"  [cyan]{i}.[/cyan] {f.name}")
        console.print()

    file_path_str = Prompt.ask(
        "Enter the [bold]full path[/bold] to your CV (PDF or DOCX), or press Enter to pick from uploads",
        default="",
    ).strip()

    if not file_path_str and existing:
        idx_str = Prompt.ask(f"Enter file number [1-{len(existing)}]", default="1")
        try:
            chosen = existing[int(idx_str) - 1]
        except (ValueError, IndexError):
            console.print("[red]Invalid selection.[/red]")
            return
        file_path_str = str(chosen)
    elif not file_path_str:
        console.print("[yellow]No path entered and no files in data/uploads/.[/yellow]")
        return

    path = Path(file_path_str)
    if not path.exists():
        console.print(f"[red]File not found:[/red] {path}")
        return
    if path.suffix.lower() not in (".pdf", ".docx"):
        console.print(f"[red]Unsupported format:[/red] {path.suffix}. Use PDF or DOCX.")
        return

    if path.parent.resolve() != settings.uploads_dir.resolve():
        dest = safe_copy(path, settings.uploads_dir)
        console.print(f"[dim]Original preserved. Working copy: {dest.name}[/dim]")
        session.cv_file_path = str(dest)
    else:
        session.cv_file_path = str(path)

    with spinner("Extracting CV content..."):
        profile = parse_cv(Path(session.cv_file_path))

    for w in profile.warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")

    if Confirm.ask("Run LLM structuring on this CV now? (requires valid HF_TOKEN)", default=True):
        try:
            with spinner("Structuring CV with Qwen2.5..."):
                profile = structure_cv_with_llm(profile)
        except Exception as exc:
            console.print(f"[yellow]⚠ LLM structuring skipped ({exc}). Using deterministic parse.[/yellow]")

    cv_json_path = settings.session_dir / f"{Path(session.cv_file_path).stem}_profile.json"
    write_json(cv_json_path, profile.to_dict())
    session.cv_profile_path = str(cv_json_path)

    preview = profile.raw_text[:700].strip()
    console.print(
        Panel(
            preview + ("\n[dim]... (truncated)[/dim]" if len(profile.raw_text) > 700 else ""),
            title=f"[green]CV Loaded — {Path(session.cv_file_path).name}[/green]",
            border_style="green",
        )
    )
    console.print(
        f"[dim]Sections: {', '.join(profile.detected_sections) or 'none'} | "
        f"Skills detected: {len(profile.skills)} | LLM structured: {profile.llm_structured}[/dim]"
    )


def _handle_compare_cv_jd(session: SessionState, settings: Any) -> None:
    """Menu 4: Compare CV Against JD."""
    from core.skill_matcher import match_jd_to_cv

    console.print(Panel("[bold]4. Compare CV Against JD[/bold]", border_style="cyan"))
    jd = _load_jd(session)
    cv = _load_cv(session)

    with spinner("Running exact + semantic BGE matching..."):
        match = match_jd_to_cv(jd, cv, threshold=settings.semantic_similarity_threshold)

    match_path = settings.session_dir / "match_result.json"
    write_json(match_path, match.to_dict())
    session.match_result_path = str(match_path)

    table = Table(title="JD ↔ CV Comparison", box=box.ROUNDED, border_style="cyan")
    table.add_column("Dimension", style="bold")
    table.add_column("Details")

    table.add_row("Exact Skill Matches", ", ".join(match.exact_matches) or "[dim]None[/dim]")
    table.add_row(
        "Semantic Matches",
        ", ".join(f"{m.jd_skill} ({m.similarity:.2f})" for m in match.semantic_matches) or "[dim]None[/dim]",
    )
    table.add_row("[red]Missing Required[/red]", ", ".join(match.missing_required_skills) or "[green]None[/green]")
    table.add_row("[yellow]Missing Preferred[/yellow]", ", ".join(match.missing_preferred_skills) or "[green]None[/green]")
    table.add_row("Weakly Demonstrated", ", ".join(match.weakly_demonstrated_skills) or "[dim]None[/dim]")
    table.add_row("Missing Keywords", ", ".join(match.missing_keywords[:15]) or "[green]None[/green]")
    table.add_row(
        "Role Title Alignment",
        f"{match.role_title_similarity:.2f} (Mismatch: {'Yes' if match.role_title_mismatch else 'No'})",
    )
    table.add_row(
        "Experience Fit",
        f"CV ~{match.cv_experience_years or '?'} yrs vs JD {match.jd_experience_years or '?'} yrs "
        f"(Gap: {match.experience_gap_years} yrs)",
    )
    console.print(table)


def _handle_ats_gap_analysis(session: SessionState, settings: Any) -> None:
    """Menu 5: Generate ATS Gap Analysis."""
    from core.ats_scorer import score_cv
    from core.gap_analyzer import analyze_gaps
    from core.skill_matcher import match_jd_to_cv
    from reports import generate_json_report, generate_markdown_report

    console.print(Panel("[bold]5. Generate ATS Gap Analysis[/bold]", border_style="cyan"))
    jd = _load_jd(session)
    cv = _load_cv(session)
    company = _load_company(session)

    with spinner("Computing ATS score & gap analysis..."):
        match = _load_match(session) if session.has_match else match_jd_to_cv(jd, cv)
        if not session.has_match:
            mp = settings.session_dir / "match_result.json"
            write_json(mp, match.to_dict())
            session.match_result_path = str(mp)

        ats_score = score_cv(jd, cv, match, settings=settings)
        gap_report = analyze_gaps(jd, match, ats_score)

    score_path = settings.session_dir / "ats_score.json"
    gap_path = settings.session_dir / "gap_report.json"
    write_json(score_path, ats_score.to_dict())
    write_json(gap_path, gap_report.to_dict())
    session.ats_score_path = str(score_path)
    session.gap_report_path = str(gap_path)

    json_rpt = generate_json_report(jd, cv, match, ats_score, gap_report, company=company, settings=settings)
    md_rpt = generate_markdown_report(jd, cv, match, ats_score, gap_report, company=company, settings=settings)

    score_table = Table(
        title=f"ATS Compatibility Estimate: {ats_score.overall_score:.1f} / 100",
        box=box.ROUNDED,
        border_style="blue",
    )
    score_table.add_column("Category", style="bold")
    score_table.add_column("Weight", justify="right")
    score_table.add_column("Score", justify="right")
    score_table.add_column("Explanation")

    for name, cat in ats_score.categories.items():
        score_table.add_row(
            name.replace("_", " ").title(),
            f"{int(cat['weight'] * 100)}%",
            f"{cat['score']:.1f}",
            cat["explanation"],
        )
    console.print(score_table)
    console.print(f"[dim italic]{ats_score.disclaimer}[/dim italic]\n")

    if gap_report.critical_gaps:
        console.print("[red bold]Critical Gaps:[/red bold]")
        for g in gap_report.critical_gaps:
            console.print(f"  • {g['skill']} — {g['reason']}")
    if gap_report.recommendations:
        console.print("\n[cyan bold]Recommendations:[/cyan bold]")
        for r in gap_report.recommendations:
            console.print(f"  • {r}")

    console.print(f"\n[green]Reports saved:[/green]\n  • {md_rpt}\n  • {json_rpt}")


def _handle_optimize_cv(session: SessionState, settings: Any) -> None:
    """Menu 6: Optimize CV."""
    from core.ats_scorer import score_cv
    from core.cv_optimizer import optimize_cv
    from core.gap_analyzer import analyze_gaps
    from core.skill_matcher import match_jd_to_cv

    console.print(Panel("[bold]6. Optimize CV[/bold]", border_style="cyan"))
    jd = _load_jd(session)
    cv = _load_cv(session)
    company = _load_company(session)

    match = _load_match(session) if session.has_match else match_jd_to_cv(
        jd, cv, threshold=settings.semantic_similarity_threshold
    )
    if not session.has_match:
        mp = settings.session_dir / "match_result.json"
        write_json(mp, match.to_dict())
        session.match_result_path = str(mp)

    orig_score = _load_score(session.ats_score_path) if session.has_score else score_cv(
        jd, cv, match, settings=settings
    )
    if not session.has_score:
        sp = settings.session_dir / "ats_score.json"
        write_json(sp, orig_score.to_dict())
        session.ats_score_path = str(sp)

    gap = _load_gap(session) if session.has_gap else analyze_gaps(jd, match, orig_score)
    if not session.has_gap:
        gp = settings.session_dir / "gap_report.json"
        write_json(gp, gap.to_dict())
        session.gap_report_path = str(gp)

    # Interactive confirmation for missing JD skills / keywords
    missing_pool = list(
        dict.fromkeys(
            match.missing_required_skills
            + match.missing_preferred_skills
            + match.missing_keywords
        )
    )
    confirmed_additions: list[str] = []
    if missing_pool:
        console.print("\n[yellow bold]Missing JD Skills / Keywords Detected:[/yellow bold]")
        for idx, item in enumerate(missing_pool, 1):
            console.print(f"  [cyan]{idx}.[/cyan] {item}")
        console.print(
            "\n[dim]Select items you have experience with to include in your Skills/Summary.[/dim]"
        )
        selection = Prompt.ask(
            "Enter numbers (e.g. [bold]1,3[/bold]), [bold]all[/bold], or press Enter for [bold]none[/bold] (reframe only)",
            default="none",
        ).strip()

        if selection.lower() == "all":
            confirmed_additions = missing_pool
        elif selection.lower() not in ("", "none"):
            for token in selection.split(","):
                token = token.strip()
                if token.isdigit():
                    i = int(token) - 1
                    if 0 <= i < len(missing_pool):
                        confirmed_additions.append(missing_pool[i])

    with spinner("Optimizing CV content for Company + JD alignment..."):
        optimized = optimize_cv(
            cv,
            jd,
            gap,
            company=company,
            confirmed_additions=confirmed_additions,
        )
        opt_profile = optimized.to_cv_profile()
        opt_match = match_jd_to_cv(jd, opt_profile, threshold=settings.semantic_similarity_threshold)
        opt_score = score_cv(jd, opt_profile, opt_match, settings=settings)

    opt_path = settings.session_dir / "optimized_cv.json"
    opt_score_path = settings.session_dir / "optimized_ats_score.json"
    write_json(opt_path, optimized.to_dict())
    write_json(opt_score_path, opt_score.to_dict())
    session.optimized_cv_path = str(opt_path)
    session.optimized_score_path = str(opt_score_path)

    delta = opt_score.overall_score - orig_score.overall_score
    sign = "+" if delta >= 0 else ""

    console.print(
        Panel(
            f"[bold green]Optimization Complete![/bold green]\n"
            f"Estimated Score: [dim]{orig_score.overall_score:.1f}[/dim] → "
            f"[bold]{opt_score.overall_score:.1f} / 100[/bold] ([green]{sign}{delta:.1f}[/green])\n\n"
            f"[cyan]Optimized Summary:[/cyan]\n{optimized.summary}\n\n"
            f"[cyan]Optimization Notes:[/cyan]\n"
            + "\n".join(f"  • {n}" for n in optimized.optimization_notes),
            border_style="green",
        )
    )


def _handle_generate_docs(session: SessionState, settings: Any) -> None:
    """Menu 7: Generate Optimized DOCX / PDF."""
    from document.docx_writer import write_docx
    from document.pdf_writer import write_pdf

    console.print(Panel("[bold]7. Generate Optimized DOCX / PDF[/bold]", border_style="cyan"))
    optimized = _load_optimized_cv(session)

    with spinner("Generating editable DOCX and ATS-friendly PDF..."):
        docx_path = write_docx(optimized, settings=settings)
        pdf_path = write_pdf(optimized, settings=settings)

    console.print(
        Panel(
            f"[green]✓ Original CV preserved untouched:[/green] {session.cv_file_path}\n\n"
            f"[bold]Generated Files:[/bold]\n"
            f"  • DOCX (editable): {docx_path}\n"
            f"  • PDF  (ATS-clean): {pdf_path}",
            title="Documents Generated",
            border_style="green",
        )
    )


def _handle_compare_original_optimized(session: SessionState, settings: Any) -> None:
    """Menu 8: Compare Original and Optimized CV."""
    from core.ats_scorer import score_cv
    from core.skill_matcher import match_jd_to_cv
    from reports import generate_json_report, generate_markdown_report

    console.print(Panel("[bold]8. Compare Original vs Optimized CV[/bold]", border_style="cyan"))
    jd = _load_jd(session)
    cv = _load_cv(session)
    company = _load_company(session)
    optimized = _load_optimized_cv(session)

    orig_score = _load_score(session.ats_score_path) if session.has_score else score_cv(
        jd, cv, match_jd_to_cv(jd, cv), settings=settings
    )
    opt_score = _load_score(session.optimized_score_path) if session.optimized_score_path and Path(session.optimized_score_path).exists() else score_cv(
        jd, optimized.to_cv_profile(), match_jd_to_cv(jd, optimized.to_cv_profile()), settings=settings
    )
    match = _load_match(session) if session.has_match else match_jd_to_cv(jd, cv)
    gap = _load_gap(session)

    table = Table(title="Original vs Optimized ATS Estimate", box=box.ROUNDED, border_style="green")
    table.add_column("Category", style="bold")
    table.add_column("Original", justify="right")
    table.add_column("Optimized", justify="right")
    table.add_column("Delta", justify="right")

    for name, orig_cat in orig_score.categories.items():
        opt_cat = opt_score.categories.get(name, {})
        o_val = orig_cat.get("score", 0.0)
        n_val = opt_cat.get("score", 0.0)
        delta = n_val - o_val
        sign = "+" if delta >= 0 else ""
        color = "green" if delta > 0 else ("red" if delta < 0 else "dim")
        table.add_row(
            name.replace("_", " ").title(),
            f"{o_val:.1f}",
            f"{n_val:.1f}",
            f"[{color}]{sign}{delta:.1f}[/{color}]",
        )

    total_delta = opt_score.overall_score - orig_score.overall_score
    total_sign = "+" if total_delta >= 0 else ""
    table.add_row(
        "[bold]OVERALL ESTIMATE[/bold]",
        f"[bold]{orig_score.overall_score:.1f}[/bold]",
        f"[bold]{opt_score.overall_score:.1f}[/bold]",
        f"[bold green]{total_sign}{total_delta:.1f}[/bold green]",
    )
    console.print(table)
    console.print(f"[dim italic]{orig_score.disclaimer}[/dim italic]\n")

    json_rpt = generate_json_report(
        jd, cv, match, orig_score, gap,
        company=company, optimized_score=opt_score,
        optimization_notes=optimized.optimization_notes, settings=settings,
    )
    md_rpt = generate_markdown_report(
        jd, cv, match, orig_score, gap,
        company=company, optimized_score=opt_score,
        optimization_notes=optimized.optimization_notes, settings=settings,
    )
    console.print(f"[green]Updated comparison reports saved:[/green]\n  • {md_rpt}\n  • {json_rpt}")


# ---------------------------------------------------------------------------
# Main ConsoleApp
# ---------------------------------------------------------------------------

class ConsoleApp:
    """Main interactive console application."""

    def __init__(self, session_path: Path, settings: Any) -> None:
        self.session_path = session_path
        self.settings = settings
        self.session = SessionState.load(session_path)
        self._running = True

        self.menu_items: list[MenuItem] = [
            MenuItem("1", "Analyze Company Background", lambda s: True, _handle_company_research, ""),
            MenuItem("2", "Analyze Job Description", lambda s: True, _handle_jd_analysis, ""),
            MenuItem("3", "Select Existing CV", lambda s: True, _handle_select_cv, ""),
            MenuItem("4", "Compare CV Against JD", lambda s: s.has_cv and s.has_jd, _handle_compare_cv_jd, "CV + JD"),
            MenuItem("5", "Generate ATS Gap Analysis", lambda s: s.has_cv and s.has_jd, _handle_ats_gap_analysis, "CV + JD"),
            MenuItem("6", "Optimize CV", lambda s: s.has_cv and s.has_jd, _handle_optimize_cv, "CV + JD"),
            MenuItem("7", "Generate Optimized DOCX / PDF", lambda s: s.has_optimized, _handle_generate_docs, "Optimized CV"),
            MenuItem("8", "Compare Original and Optimized CV", lambda s: s.has_optimized, _handle_compare_original_optimized, "Optimized CV"),
            MenuItem("9", "Exit", lambda s: True, self._handle_exit, ""),
        ]

    def _handle_exit(self, session: SessionState, ctx: Any) -> None:
        if Confirm.ask("[yellow]Exit the application?[/yellow]", default=True):
            self._running = False

    def _dispatch(self, choice: str) -> None:
        for item in self.menu_items:
            if item.key == choice:
                if not item.enabled_check(self.session):
                    console.print(f"[red]Option {choice} requires: {item.requires}[/red]")
                    return
                try:
                    item.handler(self.session, self.settings)
                    self.session.save(self.session_path)
                except KeyboardInterrupt:
                    console.print("\n[yellow]Interrupted.[/yellow]")
                except Exception as exc:
                    console.print(f"\n[red]Error:[/red] {exc}")
                    logger.exception("Handler error for menu item %s", choice)
                return
        console.print(f"[red]Invalid option:[/red] '{choice}'. Enter 1–9.")

    def run(self) -> None:
        """Main event loop."""
        console.print(
            Panel(
                "[bold green]Welcome to AI Resume Intelligence & ATS Optimizer[/bold green]\n"
                f"[dim]v{APP_VERSION} | Python-based | HuggingFace Qwen2.5[/dim]",
                border_style="green",
            )
        )

        while self._running:
            _clear()
            console.print(_header(self.session))
            console.print()
            console.print(_menu_table(self.menu_items, self.session))
            console.print()

            try:
                choice = Prompt.ask(
                    "[bold cyan]Enter choice[/bold cyan] [dim][1-9][/dim]",
                    choices=[item.key for item in self.menu_items],
                    show_choices=False,
                )
            except (KeyboardInterrupt, EOFError):
                console.print("\n[yellow]Use option 9 to exit.[/yellow]")
                continue

            _clear()
            self._dispatch(choice)
            if self._running:
                _pause()

        console.print("\n[bold green]Goodbye! Good luck with your applications.[/bold green]\n")
