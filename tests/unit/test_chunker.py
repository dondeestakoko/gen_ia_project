"""Tests unitaires pour le découpage Markdown (chunker)."""

from pathlib import Path

import pytest

from src.ingestion.chunker import chunk_markdown_file


def test_chunk_markdown_preserves_sections_and_metadata(tmp_path: Path) -> None:
    doc = tmp_path / "tutorial" / "sample.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "# FastAPI Sample\n\nIntro paragraph.\n\n## Path Params\n\nDetails about path params.\n",
        encoding="utf-8",
    )

    chunks = chunk_markdown_file(doc, corpus_root=tmp_path, chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 2
    assert chunks[0].source == "tutorial/sample.md"
    assert chunks[0].title == "FastAPI Sample"
    assert chunks[0].section == "FastAPI Sample"
    assert chunks[1].section == "Path Params"
    assert "Details about path params." in chunks[1].text


def test_chunk_markdown_splits_long_section_with_overlap(tmp_path: Path) -> None:
    doc = tmp_path / "long.md"
    paragraphs = "\n\n".join(f"Paragraphe {i} " + ("x" * 120) for i in range(6))
    doc.write_text(f"# Long Doc\n\n{paragraphs}\n", encoding="utf-8")

    chunks = chunk_markdown_file(doc, corpus_root=tmp_path, chunk_size=300, chunk_overlap=50)

    assert len(chunks) >= 3
    assert all(c.source == "long.md" for c in chunks)


def test_chunk_markdown_rejects_invalid_overlap(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# Titre\n\nContenu\n", encoding="utf-8")

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_markdown_file(doc, corpus_root=tmp_path, chunk_size=200, chunk_overlap=200)
