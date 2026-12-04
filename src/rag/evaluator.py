"""Protocole d'évaluation du pipeline RAG et comparaison chiffrée de configurations."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from google import genai
from qdrant_client import QdrantClient

from src.ingestion.indexer import run_ingestion
from src.rag.generator import RAGGenerator
from src.rag.retriever import QdrantRetriever, RetrievedChunk

_REFUSAL_MARKERS = (
    "je ne dispose pas de cette information",
    "pas dans la documentation",
    "ne figure pas dans la documentation",
    "n'est pas mentionné",
    "n'est pas présente dans les extraits",
    "aucune information",
    "hors de la documentation",
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


@dataclass(frozen=True)
class EvalConfig:
    """Configuration RAG à évaluer."""

    name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    prompt_version: str = "v2"
    embedding_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-3.5-flash-lite"

    @property
    def collection_name(self) -> str:
        return f"fastapi_docs_c{self.chunk_size}_o{self.chunk_overlap}"


DEFAULT_CONFIGS: list[EvalConfig] = [
    EvalConfig(
        name="config_A_k3",
        chunk_size=1200,
        chunk_overlap=200,
        top_k=3,
        prompt_version="v2",
    ),
    EvalConfig(
        name="config_B_k8",
        chunk_size=1200,
        chunk_overlap=200,
        top_k=8,
        prompt_version="v2",
    ),
]


def load_eval_questions(eval_path: Path = Path("data/eval/questions.jsonl")) -> list[dict[str, object]]:
    """Charge le jeu d'évaluation JSONL."""
    questions: list[dict[str, object]] = []
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return questions


def compute_retrieval_metrics(
    retrieved: list[RetrievedChunk],
    expected_sources: list[str],
) -> dict[str, float]:
    """Calcule Hit Rate@k, Precision@k, Recall@k et MRR pour une question dans le corpus."""
    if not expected_sources or not retrieved:
        return {"hit_at_k": 0.0, "precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}

    expected_set = set(expected_sources)
    relevant_count = sum(1 for chunk in retrieved if chunk.source in expected_set)
    found_sources = {chunk.source for chunk in retrieved if chunk.source in expected_set}

    first_rank = 0
    for idx, chunk in enumerate(retrieved, start=1):
        if chunk.source in expected_set:
            first_rank = idx
            break

    return {
        "hit_at_k": 1.0 if relevant_count > 0 else 0.0,
        "precision_at_k": relevant_count / len(retrieved),
        "recall_at_k": len(found_sources) / len(expected_set),
        "mrr": (1.0 / first_rank) if first_rank > 0 else 0.0,
    }


def is_refusal(answer: str) -> bool:
    """Détecte si l'assistant a explicitement refusé de répondre (question hors corpus)."""
    lowered = answer.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def judge_answer(
    client: genai.Client,
    model: str,
    question: str,
    reference_answer: str,
    generated_answer: str,
    retrieved_chunks: list[RetrievedChunk],
    in_corpus: bool,
) -> dict[str, object]:
    """Évalue exactitude, fidélité aux sources et présence d'hallucination via LLM-as-a-Judge."""
    context_excerpt = "\n\n".join(
        f"[{c.source}] {c.text[:600]}" for c in retrieved_chunks
    )
    judge_prompt = f"""Tu es un évaluateur strict de systèmes RAG.
Évalue la réponse générée ci-dessous et réponds UNIQUEMENT par un objet JSON valide (sans markdown) contenant les clés suivantes :
- "accuracy": nombre parmi 0.0, 0.5, 1.0 (exactitude par rapport à la réponse de référence ; pour une question hors corpus, 1.0 si l'assistant refuse correctement sans inventer, 0.0 s'il invente)
- "faithfulness": nombre parmi 0.0, 0.5, 1.0 (fidélité stricte aux extraits fournis ; 1.0 si rien n'est inventé hors des extraits)
- "hallucination": booléen (true si la réponse contient au moins une affirmation absente des extraits ou inventée, false sinon)
- "justification": courte phrase en français expliquant la note.

Question hors corpus : {not in_corpus}
Question : {question}
Réponse de référence : {reference_answer}

Extraits fournis au modèle :
{context_excerpt}

Réponse générée à évaluer :
{generated_answer}
"""
    delay = 5.0
    for attempt in range(6):
        try:
            interaction = client.interactions.create(
                model=model,
                input=judge_prompt,
                store=False,
            )
            raw = (interaction.output_text or "").strip()
            match = _JSON_BLOCK_RE.search(raw)
            if match:
                parsed = json.loads(match.group(0))
                return {
                    "accuracy": float(parsed.get("accuracy", 0.0)),
                    "faithfulness": float(parsed.get("faithfulness", 0.0)),
                    "hallucination": bool(parsed.get("hallucination", False)),
                    "justification": str(parsed.get("justification", "")),
                }
            return {
                "accuracy": 0.0,
                "faithfulness": 0.0,
                "hallucination": True,
                "justification": f"Sortie JSON juge invalide : {raw[:150]}",
            }
        except Exception as exc:
            if attempt == 5:
                raise
            msg = str(exc)
            match = _RETRY_IN_RE.search(msg)
            wait_s = float(match.group(1)) + 3.0 if match else (62.0 if "429" in msg else delay)
            print(f"Rate limit juge LLM (tentative {attempt + 1}/6), pause {wait_s:.0f}s...")
            time.sleep(wait_s)
            delay = min(delay * 2, 65.0)
    raise RuntimeError("Échec du juge LLM.")


def _collection_exists(qdrant_path: Path, collection_name: str) -> bool:
    if not qdrant_path.exists():
        return False
    client = QdrantClient(path=str(qdrant_path))
    try:
        return bool(client.collection_exists(collection_name))
    finally:
        client.close()


def evaluate_config(
    config: EvalConfig,
    questions: list[dict[str, object]],
    corpus_dir: Path = Path("data/corpus"),
    qdrant_path: Path = Path("data/qdrant_db"),
    prompts_dir: Path = Path("prompts"),
    api_key: str | None = None,
    reindex: bool = False,
) -> dict[str, object]:
    """Ingère (si besoin) et évalue une configuration RAG sur toutes les questions."""
    ingestion_stats: dict[str, object] = {}
    if reindex or not _collection_exists(qdrant_path, config.collection_name):
        ingestion_stats = run_ingestion(
            corpus_dir=corpus_dir,
            qdrant_path=qdrant_path,
            collection_name=config.collection_name,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            embedding_model=config.embedding_model,
            api_key=api_key,
        )
    else:
        ingestion_stats = {"collection": config.collection_name, "reused_existing_index": True}

    retriever = QdrantRetriever(
        qdrant_path=qdrant_path,
        collection_name=config.collection_name,
        embedding_model=config.embedding_model,
        api_key=api_key,
    )
    generator = RAGGenerator(
        api_key=api_key,
        model=config.llm_model,
        prompts_dir=prompts_dir,
        prompt_version=config.prompt_version,
    )
    judge_client = genai.Client(api_key=api_key) if api_key else genai.Client()

    details: list[dict[str, object]] = []
    in_corpus_items: list[dict[str, object]] = []
    out_corpus_items: list[dict[str, object]] = []

    for item in questions:
        q_id = str(item["id"])
        question = str(item["question"])
        reference = str(item["reference_answer"])
        expected_sources = list(item.get("expected_sources", []))
        in_corpus = bool(item.get("in_corpus", True))

        t0 = time.perf_counter()
        chunks = retriever.retrieve(question, top_k=config.top_k)
        rag_resp = generator.generate(question, chunks)
        latency_s = round(time.perf_counter() - t0, 2)

        ret_metrics = (
            compute_retrieval_metrics(chunks, expected_sources)
            if in_corpus
            else None
        )
        judge_res = judge_answer(
            client=judge_client,
            model=config.llm_model,
            question=question,
            reference_answer=reference,
            generated_answer=rag_resp.answer,
            retrieved_chunks=chunks,
            in_corpus=in_corpus,
        )

        refused = is_refusal(rag_resp.answer)
        has_citation = len(rag_resp.cited_sources) > 0

        record = {
            "id": q_id,
            "in_corpus": in_corpus,
            "question": question,
            "reference_answer": reference,
            "expected_sources": expected_sources,
            "retrieved_sources": [c.source for c in chunks],
            "retrieved_scores": [round(c.score, 4) for c in chunks],
            "answer": rag_resp.answer,
            "cited_sources": rag_resp.cited_sources,
            "has_citation": has_citation,
            "refused": refused,
            "latency_s": latency_s,
            "retrieval_metrics": ret_metrics,
            "judge": judge_res,
        }
        details.append(record)
        if in_corpus:
            in_corpus_items.append(record)
        else:
            out_corpus_items.append(record)

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    summary = {
        "config": asdict(config),
        "ingestion": ingestion_stats,
        "total_questions": len(details),
        "in_corpus_count": len(in_corpus_items),
        "out_corpus_count": len(out_corpus_items),
        "retrieval": {
            "hit_rate_at_k": _avg([d["retrieval_metrics"]["hit_at_k"] for d in in_corpus_items]),
            "precision_at_k": _avg([d["retrieval_metrics"]["precision_at_k"] for d in in_corpus_items]),
            "recall_at_k": _avg([d["retrieval_metrics"]["recall_at_k"] for d in in_corpus_items]),
            "mrr": _avg([d["retrieval_metrics"]["mrr"] for d in in_corpus_items]),
        },
        "generation": {
            "accuracy_all": _avg([d["judge"]["accuracy"] for d in details]),
            "accuracy_in_corpus": _avg([d["judge"]["accuracy"] for d in in_corpus_items]),
            "faithfulness_all": _avg([d["judge"]["faithfulness"] for d in details]),
            "hallucination_count": sum(1 for d in details if d["judge"]["hallucination"]),
            "citation_rate_in_corpus": _avg([1.0 if d["has_citation"] else 0.0 for d in in_corpus_items]),
            "out_of_corpus_refusal_rate": _avg([1.0 if d["refused"] else 0.0 for d in out_corpus_items]),
            "avg_latency_s": _avg([d["latency_s"] for d in details]),
        },
    }

    return {"summary": summary, "details": details}


def run_comparison(
    configs: list[EvalConfig] | None = None,
    eval_path: Path = Path("data/eval/questions.jsonl"),
    output_dir: Path = Path("logs/eval_results"),
    corpus_dir: Path = Path("data/corpus"),
    qdrant_path: Path = Path("data/qdrant_db"),
    prompts_dir: Path = Path("prompts"),
    api_key: str | None = None,
) -> dict[str, object]:
    """Lance l'évaluation sur toutes les configurations et sauvegarde les résultats JSON dans logs/."""
    configs = configs or DEFAULT_CONFIGS
    questions = load_eval_questions(eval_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    for cfg in configs:
        print(
            f"\n=== Évaluation {cfg.name} "
            f"(chunk_size={cfg.chunk_size}, overlap={cfg.chunk_overlap}, k={cfg.top_k}, prompt={cfg.prompt_version}) ==="
        )
        result = evaluate_config(
            config=cfg,
            questions=questions,
            corpus_dir=corpus_dir,
            qdrant_path=qdrant_path,
            prompts_dir=prompts_dir,
            api_key=api_key,
            reindex=False,
        )
        out_file = output_dir / f"{cfg.name}.json"
        out_file.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summaries.append(result["summary"])
        print(json.dumps(result["summary"], indent=2, ensure_ascii=False))

    comparison = {"configs_evaluated": len(summaries), "summaries": summaries}
    (output_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return comparison
