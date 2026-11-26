"""
ui/progress.py
Thin wrappers around Rich progress/spinner for use by core modules.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.spinner import Spinner

console = Console()


@contextmanager
def spinner(message: str) -> Generator[None, None, None]:
    """Context manager that shows a spinner while work runs."""
    with console.status(f"[cyan]{message}[/cyan]", spinner="dots"):
        yield


@contextmanager
def task_progress(description: str, total: int = 100) -> Generator[Progress, None, None]:
    """Context manager for a Rich progress bar."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        transient=True,
    ) as progress:
        progress.add_task(description, total=total)
        yield progress
