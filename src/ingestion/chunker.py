"""Découpage (chunking) du corpus Markdown sensible à la structure des sections."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class DocumentChunk:
    """Représente un passage découpé d'une page de documentation."""

    chunk_id: str
    source: str
    title: str
    section: str
    text: str
    char_count: int


def _split_into_sections(markdown_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Découpe un document Markdown par titres (#, ##, ###) en conservant le titre principal."""
    matches = list(_HEADING_RE.finditer(markdown_text))
    if not matches:
        return ("Sans titre", [("Introduction", markdown_text.strip())])

    doc_title = matches[0].group(2).strip()
    sections: list[tuple[str, str]] = []

    if matches[0].start() > 0:
        preamble = markdown_text[: matches[0].start()].strip()
        if preamble:
            sections.append(("Introduction", preamble))

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown_text)
        body = markdown_text[start:end].strip()
        if body:
            sections.append((heading, body))

    return doc_title, sections


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Découpe un texte long en blocs de taille <= chunk_size avec chevauchement."""
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, len(para), step):
                sub = para[start : start + chunk_size].strip()
                if sub:
                    chunks.append(sub)
                if start + chunk_size >= len(para):
                    break
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            overlap_prefix = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            current = f"{overlap_prefix}\n\n{para}".strip() if overlap_prefix else para

    if current:
        chunks.append(current.strip())

    return chunks


def chunk_markdown_file(
    file_path: Path,
    corpus_root: Path,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Découpe un fichier Markdown en chunks enrichis de métadonnées."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être strictement inférieur à chunk_size.")

    raw_text = file_path.read_text(encoding="utf-8")
    rel_source = file_path.relative_to(corpus_root).as_posix()
    doc_title, sections = _split_into_sections(raw_text)

    result: list[DocumentChunk] = []
    chunk_idx = 0
    for section_name, section_body in sections:
        pieces = _split_text_with_overlap(section_body, chunk_size, chunk_overlap)
        for piece in pieces:
            enriched_text = f"Document: {doc_title} | Section: {section_name}\n\n{piece}"
            result.append(
                DocumentChunk(
                    chunk_id=f"{rel_source}::chunk_{chunk_idx}",
                    source=rel_source,
                    title=doc_title,
                    section=section_name,
                    text=enriched_text,
                    char_count=len(enriched_text),
                )
            )
            chunk_idx += 1

    return result


def chunk_corpus(
    corpus_dir: Path = Path("data/corpus"),
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Découpe l'ensemble des fichiers `.md` présents dans `corpus_dir`."""
    md_files = sorted(corpus_dir.rglob("*.md"))
    if not md_files:
        raise FileNotFoundError(
            f"Aucun fichier Markdown trouvé dans {corpus_dir}. "
            "Lancez d'abord le téléchargement du corpus."
        )

    all_chunks: list[DocumentChunk] = []
    for md_file in md_files:
        all_chunks.extend(
            chunk_markdown_file(
                file_path=md_file,
                corpus_root=corpus_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
