"""Tests unitaires pour les métriques d'évaluation RAG."""

from src.rag.evaluator import compute_retrieval_metrics, is_refusal
from src.rag.retriever import RetrievedChunk


def _chunk(source: str, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{source}::chunk_0",
        source=source,
        title="Doc",
        section="Sec",
        text="Contenu",
        score=score,
    )


def test_compute_retrieval_metrics_perfect_hit_rank_1() -> None:
    retrieved = [_chunk("tutorial/cors.md"), _chunk("tutorial/body.md"), _chunk("tutorial/cors.md")]
    metrics = compute_retrieval_metrics(retrieved, expected_sources=["tutorial/cors.md"])

    assert metrics["hit_at_k"] == 1.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert abs(metrics["precision_at_k"] - (2 / 3)) < 1e-6


def test_compute_retrieval_metrics_hit_rank_2() -> None:
    retrieved = [_chunk("tutorial/body.md"), _chunk("tutorial/cors.md")]
    metrics = compute_retrieval_metrics(retrieved, expected_sources=["tutorial/cors.md"])

    assert metrics["hit_at_k"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["precision_at_k"] == 0.5


def test_compute_retrieval_metrics_miss() -> None:
    retrieved = [_chunk("tutorial/body.md")]
    metrics = compute_retrieval_metrics(retrieved, expected_sources=["tutorial/cors.md"])

    assert metrics == {"hit_at_k": 0.0, "precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}


def test_is_refusal_detects_standard_message() -> None:
    assert is_refusal("Je ne dispose pas de cette information dans la documentation disponible.")
    assert not is_refusal("Utilisez CORSMiddleware [source: tutorial/cors.md].")
