"""Calcul des embeddings avec le SDK officiel google-genai."""

from __future__ import annotations

import time
from typing import Sequence

from google import genai
from google.genai import types


class GeminiEmbedder:
    """Encapsule les appels à `client.models.embed_content` avec gestion de lots (batching)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-embedding-001",
        output_dimensionality: int | None = None,
        batch_size: int = 64,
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
        max_retries: int = 4,
    ):
        delay = 2.0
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
            except Exception:
                if attempt == max_retries - 1:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("Échec inattendu du calcul des embeddings.")

