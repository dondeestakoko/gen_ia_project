"""Calcul des embeddings avec le SDK officiel google-genai."""

from __future__ import annotations

import re
import time
from typing import Sequence

from google import genai
from google.genai import types

_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _extract_retry_delay(exc: Exception, fallback: float) -> float:
    msg = str(exc)
    match = _RETRY_IN_RE.search(msg)
    if match:
        return float(match.group(1)) + 3.0
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return max(fallback, 62.0)
    return fallback


class GeminiEmbedder:
    """Encapsule les appels à `client.models.embed_content` avec gestion de lots (batching)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-embedding-001",
        output_dimensionality: int | None = None,
        batch_size: int = 50,
    ) -> None:
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Calcule les vecteurs d'embedding pour une liste de textes."""
        if not texts:
            return []

        config = (
            types.EmbedContentConfig(output_dimensionality=self.output_dimensionality)
            if self.output_dimensionality
            else None
        )

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self._embed_with_retry(batch, config)
            for emb in response.embeddings:
                vectors.append(list(emb.values))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Calcule le vecteur d'embedding pour une question utilisateur."""
        return self.embed_texts([query])[0]

    def _embed_with_retry(
        self,
        batch: list[str],
        config: types.EmbedContentConfig | None,
        max_retries: int = 8,
    ):
        delay = 5.0
        for attempt in range(max_retries):
            try:
                if config is not None:
                    return self.client.models.embed_content(
                        model=self.model,
                        contents=batch,
                        config=config,
                    )
                return self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                )
            except Exception as exc:
                if attempt == max_retries - 1:
                    raise
                wait_s = _extract_retry_delay(exc, delay)
                print(f"Rate limit embeddings (tentative {attempt + 1}/{max_retries}), pause {wait_s:.0f}s...")
                time.sleep(wait_s)
                delay = min(delay * 2, 65.0)
        raise RuntimeError("Échec inattendu du calcul des embeddings.")

