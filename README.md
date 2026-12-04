# Assistant de support technique — FastAPI (Socle commun + Module A2)

Assistant Python de support technique basé sur un pipeline **RAG (Retrieval-Augmented Generation)** adossé à la documentation officielle de **FastAPI**, avec outil local de création de tickets SQLite et protocole complet d'évaluation.

## Stack technique

- **Python** : 3.11+ (géré via `uv`)
- **LLM** : Google Gemini API (`gemini-3.5-flash-lite`) via `google-genai` (Interactions API)
- **Embeddings** : `gemini-embedding-001`
- **Base vectorielle** : Qdrant en mode local persistant (`data/qdrant_db/`)
- **Base de tickets** : SQLite (`data/tickets.db`)
- **Corpus** : Documentation officielle FastAPI (30+ pages Markdown dans `data/corpus/`)

## Installation et configuration

1. **Installer les dépendances** :
   ```bash
   uv sync
   ```
2. **Configurer les variables d'environnement** :
   ```bash
   cp .env.example .env
   ```
   Renseignez ensuite `GEMINI_API_KEY` dans `.env`.

## Lancement

- Télécharger le corpus FastAPI :
  ```bash
  uv run python -m src.cli download
  ```
- Ingérer et indexer le corpus dans Qdrant :
  ```bash
  uv run python -m src.cli ingest --chunk-size 1200 --chunk-overlap 200
  ```
- Poser une question technique :
  ```bash
  uv run python -m src.cli ask "Comment déclarer un paramètre de requête optionnel dans FastAPI ?"
  ```
- Créer / lister des tickets de support :
  ```bash
  uv run python -m src.cli ticket create --titre "Erreur 422" --description "Validation Pydantic" --priorite haute
  uv run python -m src.cli ticket list
  ```
- Lancer le benchmark comparatif d'évaluation :
  ```bash
  uv run python -m src.cli eval
  ```

## Évaluation (Module A2)

Voir [docs/evaluation.md](docs/evaluation.md).
