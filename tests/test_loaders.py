"""Tests for file loaders."""

from pathlib import Path

import pytest

from ragdoc.ingestion.loaders import load_file, load_path


def test_txt_loads_as_single_document(tmp_path: Path) -> None:
    file = tmp_path / "note.txt"
    file.write_text("Привет, это заметка.", encoding="utf-8")
    docs = load_file(file)
    assert len(docs) == 1
    assert docs[0].source == "note.txt"
    assert docs[0].page is None
    assert docs[0].text == "Привет, это заметка."


def test_empty_txt_gives_no_documents(tmp_path: Path) -> None:
    file = tmp_path / "empty.txt"
    file.write_text("   ", encoding="utf-8")
    assert load_file(file) == []


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    file = tmp_path / "data.docx"
    file.write_bytes(b"not really a docx")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(file)


def test_load_path_walks_directory_recursively(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Документ A", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.md").write_text("Документ B", encoding="utf-8")
    (sub / "ignored.bin").write_bytes(b"\x00")  # unsupported -> skipped
    docs = load_path(tmp_path)
    assert sorted(d.source for d in docs) == ["a.txt", "b.md"]
