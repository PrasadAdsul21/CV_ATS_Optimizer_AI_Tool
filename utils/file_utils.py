"""
utils/file_utils.py
Safe file I/O helpers. No business logic.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.logger import get_logger

logger = get_logger(__name__)


def read_text(path: Path | str, encoding: str = "utf-8") -> str:
    """Read a text file; raises FileNotFoundError with a clear message."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return p.read_text(encoding=encoding, errors="replace")


def write_text(path: Path | str, content: str, encoding: str = "utf-8") -> Path:
    """Write text to a file, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding=encoding)
    logger.debug("Wrote text file: %s", p)
    return p


def read_json(path: Path | str) -> Any:
    """Read and parse a JSON file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: {p}")
    with p.open(encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path | str, data: Any, indent: int = 2) -> Path:
    """Serialize data to a JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False, default=str)
    logger.debug("Wrote JSON file: %s", p)
    return p


def safe_copy(src: Path | str, dest_dir: Path | str) -> Path:
    """
    Copy src into dest_dir, preserving the filename.
    Returns the destination path. Never overwrites — adds a timestamp suffix.
    """
    src = Path(src)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if dest.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = dest_dir / f"{src.stem}_{ts}{src.suffix}"
    shutil.copy2(src, dest)
    logger.debug("Copied %s → %s", src, dest)
    return dest


def timestamped_path(directory: Path | str, stem: str, suffix: str) -> Path:
    """Return a Path like directory/stem_20260101_120000.suffix."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(directory) / f"{stem}_{ts}{suffix}"


def list_files(directory: Path | str, extensions: tuple[str, ...]) -> list[Path]:
    """Return sorted list of files in directory matching the given extensions."""
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
