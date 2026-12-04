"""Tests unitaires pour le chargement des prompts et l'extraction des citations."""

from pathlib import Path

import pytest

from src.rag.generator import extract_citations, format_context, load_prompt
from src.rag.retriever import RetrievedChunk


def test_load_prompt_versions() -> None:
    prompts_dir = Path("prompts")
    assert "FastAPI" in load_prompt(prompts_dir, "system", "v1")
    assert "[source:" in load_prompt(prompts_dir, "system", "v2")
    assert "{context}" in load_prompt(prompts_dir, "generation", "v2")

    with pytest.raises(FileNotFoundError):
        load_prompt(prompts_dir, "system", "v99")


def test_format_context_includes_source_and_score() -> None:
    chunk = RetrievedChunk(
        chunk_id="tutorial/body.md::chunk_0",
        source="tutorial/body.md",
        title="Request Body",
        section="Import Pydantic's BaseModel",
        text="Use BaseModel from pydantic.",
        score=0.9123,
    )
    formatted = format_context([chunk])

    assert "[source: tutorial/body.md]" in formatted
    assert "score: 0.912" in formatted
    assert "Use BaseModel from pydantic." in formatted


def test_extract_citations_deduplicates_in_order() -> None:
    answer = (
        "Utilisez BaseModel [source: tutorial/body.md] "
        "et Query [source: tutorial/query-params.md] "
        "(voir aussi [source: tutorial/body.md])."
    )
    assert extract_citations(answer) == ["tutorial/body.md", "tutorial/query-params.md"]
