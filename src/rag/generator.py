"""Génération augmentée par la recherche (RAG) via l'API Gemini Interactions."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from google import genai

from src.rag.retriever import RetrievedChunk

_CITATION_RE = re.compile(r"\[source:\s*([^\]]+)\]")
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


@dataclass(frozen=True)
class RAGResponse:
    """Résultat complet d'un appel RAG (réponse, sources citées et passages récupérés)."""

    question: str
    answer: str
    cited_sources: list[str]
    retrieved_chunks: list[RetrievedChunk]
    prompt_version: str
    model: str


def load_prompt(prompts_dir: Path, kind: str, version: str) -> str:
    """Charge un fichier de prompt versionné (ex: `prompts/system_v2.md`)."""
    prompt_path = prompts_dir / f"{kind}_{version}.md"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt introuvable : {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Formate les passages récupérés en contexte lisible avec métadonnées de source."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"--- Extrait {idx} [source: {chunk.source}] (section: {chunk.section}, score: {chunk.score:.3f}) ---\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


def extract_citations(answer_text: str) -> list[str]:
    """Extrait la liste unique des sources citées au format `[source: ...]`."""
    seen: list[str] = []
    for match in _CITATION_RE.findall(answer_text):
        src = match.strip()
        if src and src not in seen:
            seen.append(src)
    return seen


class RAGGenerator:
    """Génère une réponse ancrée dans les extraits récupérés avec citation des sources."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        prompts_dir: Path = Path("prompts"),
        prompt_version: str = "v2",
    ) -> None:
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.model = model
        self.prompts_dir = prompts_dir
        self.prompt_version = prompt_version
        self.system_prompt = load_prompt(prompts_dir, "system", prompt_version)
        self.generation_template = load_prompt(prompts_dir, "generation", prompt_version)

    def generate(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> RAGResponse:
        """Appelle Gemini (Interactions API) avec les extraits et les prompts versionnés."""
        context = format_context(chunks)
        user_input = self.generation_template.format(context=context, question=question)

        answer = self._call_llm_with_retry(user_input)
        cited = extract_citations(answer)
        return RAGResponse(
            question=question,
            answer=answer,
            cited_sources=cited,
            retrieved_chunks=list(chunks),
            prompt_version=self.prompt_version,
            model=self.model,
        )

    def _call_llm_with_retry(self, user_input: str, max_retries: int = 6) -> str:
        delay = 5.0
        for attempt in range(max_retries):
            try:
                interaction = self.client.interactions.create(
                    model=self.model,
                    input=user_input,
                    system_instruction=self.system_prompt,
                    store=False,
                )
                return (interaction.output_text or "").strip()
            except Exception as exc:
                if attempt == max_retries - 1:
                    raise
                msg = str(exc)
                match = _RETRY_IN_RE.search(msg)
                wait_s = float(match.group(1)) + 3.0 if match else (62.0 if "429" in msg else delay)
                print(f"Rate limit LLM (tentative {attempt + 1}/{max_retries}), pause {wait_s:.0f}s...")
                time.sleep(wait_s)
                delay = min(delay * 2, 65.0)
        raise RuntimeError("Échec inattendu de la génération LLM.")

