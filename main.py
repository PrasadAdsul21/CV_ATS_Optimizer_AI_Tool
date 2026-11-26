"""
main.py
Entry point for the AI Resume Intelligence & ATS Optimizer.
Initialises logging, loads settings, and launches the interactive console.
"""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    # --- Logging (must be first) ---
    try:
        from utils.logger import setup_logger
        from config.settings import get_settings

        settings = get_settings()
        setup_logger(log_level=settings.log_level, log_file=settings.log_file)

    except EnvironmentError as exc:
        # Settings failed — still set up basic logging then exit cleanly
        from utils.logger import setup_logger
        setup_logger(log_level="WARNING")
        from rich.console import Console
        from rich.panel import Panel
        c = Console()
        c.print(
            Panel(
                f"[red bold]Configuration Error[/red bold]\n\n{exc}\n\n"
                "[yellow]Steps to fix:[/yellow]\n"
                "  1. Copy [bold].env.example[/bold] to [bold].env[/bold]\n"
                "  2. Set your [bold]HF_TOKEN[/bold] from https://huggingface.co/settings/tokens\n"
                "  3. Re-run [bold]python main.py[/bold]",
                border_style="red",
                title="Setup Required",
            )
        )
        sys.exit(1)

    # --- Session state file ---
    session_path = settings.session_dir / "session.json"

    # --- Launch console ---
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Application starting. Model: %s", settings.hf_model_id)

    try:
        from ui.console import ConsoleApp
        app = ConsoleApp(session_path=session_path, settings=settings)
        app.run()
    except Exception as exc:
        logger.exception("Unhandled exception in ConsoleApp")
        from rich.console import Console
        from rich.markup import escape
        Console().print(f"\n[red]Fatal error:[/red] {escape(str(exc))}\nCheck logs at: {settings.log_file}")
        sys.exit(1)


if __name__ == "__main__":
    main()
