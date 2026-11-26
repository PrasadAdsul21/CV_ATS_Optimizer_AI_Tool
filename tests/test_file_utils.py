"""tests/test_file_utils.py — Tests for utils/file_utils.py"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from utils.file_utils import (
    read_text,
    write_text,
    read_json,
    write_json,
    safe_copy,
    timestamped_path,
    list_files,
)


class TestReadWriteText:
    def test_write_then_read(self, tmp_path):
        p = tmp_path / "test.txt"
        write_text(p, "hello world")
        assert read_text(p) == "hello world"

    def test_read_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_text(tmp_path / "missing.txt")

    def test_creates_parent_dirs(self, tmp_path):
        p = tmp_path / "nested" / "dir" / "file.txt"
        write_text(p, "data")
        assert p.exists()


class TestReadWriteJson:
    def test_roundtrip(self, tmp_path):
        data = {"key": "value", "num": 42, "list": [1, 2, 3]}
        p = tmp_path / "data.json"
        write_json(p, data)
        loaded = read_json(p)
        assert loaded == data

    def test_read_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_json(tmp_path / "missing.json")

    def test_nested_data(self, tmp_path):
        p = tmp_path / "nested.json"
        data = {"a": {"b": {"c": [1, 2]}}}
        write_json(p, data)
        assert read_json(p) == data


class TestSafeCopy:
    def test_copies_file(self, tmp_path):
        src = tmp_path / "cv.pdf"
        src.write_bytes(b"%PDF-1.4 test")
        dest_dir = tmp_path / "uploads"
        result = safe_copy(src, dest_dir)
        assert result.exists()
        assert result.read_bytes() == b"%PDF-1.4 test"

    def test_does_not_overwrite(self, tmp_path):
        src = tmp_path / "cv.pdf"
        src.write_bytes(b"content")
        dest_dir = tmp_path / "uploads"
        r1 = safe_copy(src, dest_dir)
        r2 = safe_copy(src, dest_dir)
        assert r1 != r2  # second copy gets timestamp suffix


class TestTimestampedPath:
    def test_returns_path_object(self, tmp_path):
        p = timestamped_path(tmp_path, "report", ".json")
        assert isinstance(p, Path)
        assert p.suffix == ".json"
        assert "report_" in p.name


class TestListFiles:
    def test_lists_matching_extensions(self, tmp_path):
        (tmp_path / "cv.pdf").write_bytes(b"pdf")
        (tmp_path / "cv.docx").write_bytes(b"docx")
        (tmp_path / "readme.md").write_text("md")
        files = list_files(tmp_path, (".pdf", ".docx"))
        names = [f.name for f in files]
        assert "cv.pdf" in names
        assert "cv.docx" in names
        assert "readme.md" not in names

    def test_empty_dir_returns_empty(self, tmp_path):
        assert list_files(tmp_path, (".pdf",)) == []

    def test_missing_dir_returns_empty(self, tmp_path):
        assert list_files(tmp_path / "nonexistent", (".pdf",)) == []
