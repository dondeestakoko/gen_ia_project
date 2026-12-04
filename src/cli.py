"""Interface en ligne de commande (CLI) de l'assistant de support technique FastAPI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.ingestion.download_docs import download_fastapi_corpus
from src.ingestion.indexer import run_ingestion
from src.rag.evaluator import run_comparison
from src.rag.generator import RAGGenerator
from src.rag.retriever import QdrantRetriever
from src.tools.tickets import creer_ticket, lister_tickets

load_dotenv()


def _require_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "your_gemini_api_key_here":
        print(
            "Erreur : GEMINI_API_KEY n'est pas configurée. "
            "Copiez .env.example vers .env et renseignez votre clé Google AI Studio.",
            file=sys.stderr,
        )
        sys.exit(1)
    return api_key


def main() -> None:
    llm_model = os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite")
    embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    default_chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "1200"))
    default_chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
    default_top_k = int(os.getenv("RAG_TOP_K", "5"))
    default_prompt_version = os.getenv("RAG_PROMPT_VERSION", "v2")
    corpus_dir = Path(os.getenv("CORPUS_DIR", "data/corpus"))
    qdrant_path = Path(os.getenv("QDRANT_PATH", "data/qdrant_db"))
    default_collection = os.getenv("QDRANT_COLLECTION", "fastapi_docs_c1200_o200")
    prompts_dir = Path(os.getenv("PROMPTS_DIR", "prompts"))
    tickets_db_path = Path(os.getenv("TICKETS_DB_PATH", "data/tickets.db"))

    parser = argparse.ArgumentParser(
        prog="assistant-support",
        description="Assistant de support technique FastAPI (RAG + Tickets SQLite).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_dl = subparsers.add_parser("download", help="Télécharge le corpus officiel FastAPI (30+ pages).")
    p_dl.add_argument("--output-dir", type=Path, default=corpus_dir)

    p_ing = subparsers.add_parser("ingest", help="Découpe, calcule les embeddings et indexe dans Qdrant.")
    p_ing.add_argument("--chunk-size", type=int, default=default_chunk_size)
    p_ing.add_argument("--chunk-overlap", type=int, default=default_chunk_overlap)
    p_ing.add_argument("--collection", type=str, default=None)

    p_ask = subparsers.add_parser("ask", help="Pose une question technique à l'assistant RAG.")
    p_ask.add_argument("question", type=str, help="Question technique sur FastAPI.")
    p_ask.add_argument("--top-k", type=int, default=default_top_k)
    p_ask.add_argument("--prompt-version", type=str, default=default_prompt_version)
    p_ask.add_argument("--collection", type=str, default=default_collection)

    p_ticket = subparsers.add_parser("ticket", help="Gère les tickets de support (SQLite).")
    ticket_sub = p_ticket.add_subparsers(dest="ticket_action", required=True)

    p_t_create = ticket_sub.add_parser("create", help="Crée un ticket de support.")
    p_t_create.add_argument("--titre", required=True)
    p_t_create.add_argument("--description", required=True)
    p_t_create.add_argument("--priorite", default="normale", choices=["basse", "normale", "haute", "critique"])
    p_t_create.add_argument("--statut", default="ouvert", choices=["ouvert", "en_cours", "resolu", "ferme"])

    ticket_sub.add_parser("list", help="Liste tous les tickets enregistrés.")

    p_eval = subparsers.add_parser("eval", help="Lance le benchmark RAG comparatif sur data/eval/questions.jsonl.")
    p_eval.add_argument("--eval-file", type=Path, default=Path("data/eval/questions.jsonl"))

    args = parser.parse_args()

    if args.command == "download":
        res = download_fastapi_corpus(output_dir=args.output_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.command == "ingest":
        api_key = _require_api_key()
        collection = args.collection or f"fastapi_docs_c{args.chunk_size}_o{args.chunk_overlap}"
        res = run_ingestion(
            corpus_dir=corpus_dir,
            qdrant_path=qdrant_path,
            collection_name=collection,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_model=embedding_model,
            api_key=api_key,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.command == "ask":
        api_key = _require_api_key()
        retriever = QdrantRetriever(
            qdrant_path=qdrant_path,
            collection_name=args.collection,
            embedding_model=embedding_model,
            api_key=api_key,
        )
        chunks = retriever.retrieve(args.question, top_k=args.top_k)
        generator = RAGGenerator(
            api_key=api_key,
            model=llm_model,
            prompts_dir=prompts_dir,
            prompt_version=args.prompt_version,
        )
        response = generator.generate(args.question, chunks)
        print(response.answer)
        print("\n--- Passages récupérés ---")
        for i, c in enumerate(response.retrieved_chunks, start=1):
            print(f"{i}. {c.source} | {c.section} (score={c.score:.3f})")
        return

    if args.command == "ticket":
        if args.ticket_action == "create":
            ticket = creer_ticket(
                titre=args.titre,
                description=args.description,
                priorite=args.priorite,
                statut=args.statut,
                db_path=tickets_db_path,
            )
            print(json.dumps(ticket, indent=2, ensure_ascii=False))
        elif args.ticket_action == "list":
            tickets = lister_tickets(db_path=tickets_db_path)
            print(json.dumps(tickets, indent=2, ensure_ascii=False))
        return

    if args.command == "eval":
        api_key = _require_api_key()
        run_comparison(
            eval_path=args.eval_file,
            corpus_dir=corpus_dir,
            qdrant_path=qdrant_path,
            prompts_dir=prompts_dir,
            api_key=api_key,
        )


if __name__ == "__main__":
    main()
