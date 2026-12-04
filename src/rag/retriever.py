"""Recherche sémantique des k passages les plus proches dans Qdrant."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from src.ingestion.embedder import GeminiEmbedder


@dataclass(frozen=True)
class RetrievedChunk:
    """Passage retourné par la recherche vectorielle avec son score de similarité."""

    chunk_id: str
    source: str
    title: str
    section: str
    text: str
    score: float


class QdrantRetriever:
    """Recherche les k passages les plus pertinents pour une question."""

    def __init__(
        self,
        qdrant_path: Path = Path("data/qdrant_db"),
        collection_name: str = "fastapi_docs_c1200_o200",
        embedding_model: str = "gemini-embedding-001",
        output_dimensionality: int | None = None,
        api_key: str | None = None,
    ) -> None:
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name
        self.embedder = GeminiEmbedder(
            api_key=api_key,
            model=embedding_model,
            output_dimensionality=output_dimensionality,
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retourne les `top_k` chunks les plus proches de `query` (similarité cosinus)."""
        query_vector = self.embedder.embed_query(query)
        client = QdrantClient(path=str(self.qdrant_path))
        try:
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points
        finally:
            client.close()

        results: list[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    source=str(payload.get("source", "")),
                    title=str(payload.get("title", "")),
                    section=str(payload.get("section", "")),
                    text=str(payload.get("text", "")),
                    score=float(hit.score),
                )
            )
        return results

