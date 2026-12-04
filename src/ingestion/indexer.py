"""Indexation des chunks et embeddings dans une base vectorielle Qdrant locale."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.ingestion.chunker import DocumentChunk, chunk_corpus
from src.ingestion.embedder import GeminiEmbedder


def index_chunks(
    chunks: Sequence[DocumentChunk],
    vectors: Sequence[Sequence[float]],
    qdrant_path: Path = Path("data/qdrant_db"),
    collection_name: str = "fastapi_docs_c1200_o200",
    recreate: bool = True,
) -> int:
    """Indexe les chunks et leurs vecteurs dans une collection Qdrant locale."""
    if len(chunks) != len(vectors):
        raise ValueError("Le nombre de chunks et de vecteurs doit être identique.")
    if not chunks:
        raise ValueError("Aucun chunk à indexer.")

    qdrant_path.mkdir(parents=True, exist_ok=True)
    vector_dim = len(vectors[0])

    client = QdrantClient(path=str(qdrant_path))
    try:
        if recreate and client.collection_exists(collection_name):
            client.delete_collection(collection_name)

        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )

        points = [
            PointStruct(
                id=idx,
                vector=list(vec),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "title": chunk.title,
                    "section": chunk.section,
                    "text": chunk.text,
                    "char_count": chunk.char_count,
                },
            )
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]

        batch_size = 128
        for start in range(0, len(points), batch_size):
            client.upsert(
                collection_name=collection_name,
                points=points[start : start + batch_size],
            )
    finally:
        client.close()

    return len(points)


def run_ingestion(
    corpus_dir: Path = Path("data/corpus"),
    qdrant_path: Path = Path("data/qdrant_db"),
    collection_name: str = "fastapi_docs_c1200_o200",
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    embedding_model: str = "gemini-embedding-001",
    output_dimensionality: int | None = None,
    api_key: str | None = None,
) -> dict[str, object]:
    """Pipeline complet d'ingestion : chunking -> embeddings -> indexation Qdrant."""
    chunks = chunk_corpus(
        corpus_dir=corpus_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embedder = GeminiEmbedder(
        api_key=api_key,
        model=embedding_model,
        output_dimensionality=output_dimensionality,
    )
    vectors = embedder.embed_texts([c.text for c in chunks])
    indexed_count = index_chunks(
        chunks=chunks,
        vectors=vectors,
        qdrant_path=qdrant_path,
        collection_name=collection_name,
        recreate=True,
    )
    return {
        "collection": collection_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embedding_model,
        "vector_dim": len(vectors[0]),
        "chunks_indexed": indexed_count,
    }
