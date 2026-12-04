# Évaluation du pipeline RAG — Module A2 (IA Générative)

Ce document présente la conception du pipeline RAG, la justification des choix techniques (découpage, prompts, métriques), la comparaison chiffrée de deux configurations sur le jeu de 20 questions (`data/eval/questions.jsonl`), ainsi que l'analyse détaillée des erreurs, hallucinations, questions hors corpus et limites observées.

---

## 1. Architecture du pipeline RAG et choix techniques

### 1.1 Corpus et stratégie de découpage (chunking)
- **Corpus** : 46 pages officielles de la documentation Markdown de **FastAPI** (`data/corpus/`, extraites du dépôt officiel `fastapi/fastapi` via `src/ingestion/download_docs.py`).
- **Stratégie retenue** (`src/ingestion/chunker.py`) : découpage **sensible à la structure Markdown** (`#`, `##`, `###`) combiné à une fenêtre glissante par paragraphes avec chevauchement (*overlap*).
  - **Taille** : `chunk_size = 1200` caractères (~200–250 tokens), `chunk_overlap = 200` caractères (~17 % de recouvrement).
  - **Enrichissement contextuel** : chaque chunk est préfixé par `Document: <titre> | Section: <section>` afin de préserver le contexte hiérarchique lors du calcul d'embedding.
  - **Volumétrie** : les 46 pages produisent **523 chunks** indexés dans Qdrant (`data/qdrant_db/`, distance cosinus).
  - **Justification** : un découpage trop fin (`500` caractères, 930 chunks) fragmente les explications techniques et multiplie les appels d'embeddings ; un bloc de `1200` caractères avec `200` caractères d'overlap conserve l'unité sémantique d'une sous-section tout en restant compact pour le LLM.

### 1.2 Modèles et prompts versionnés
- **Embeddings** : `gemini-embedding-001` (`client.models.embed_content`).
- **Génération** : `gemini-3.5-flash-lite` via l'API `google-genai` (`client.interactions.create`).
- **Prompts versionnés** (`prompts/`) :
  - `v1` (`system_v1.md`, `generation_v1.md`) : version initiale simple demandant de s'appuyer sur les extraits et de citer la source.
  - `v2` (`system_v2.md`, `generation_v2.md`, **retenue**) : consigne stricte d'ancrage dans `<contexte>`, phrase de refus standardisée pour les questions hors corpus (*« Je ne dispose pas de cette information dans la documentation disponible. »*), délimitation explicite par balises XML (`<contexte>`, `<question>`) et format de citation normé `[source: <chemin_du_fichier>]`.

---

## 2. Protocole d'évaluation

### 2.1 Jeu d'évaluation (`data/eval/questions.jsonl`)
- **20 questions** avec réponses de référence et sources attendues :
  - **15 questions dans le corpus (`Q01` à `Q15`)** couvrant des thèmes variés de FastAPI (paramètres de chemin/requête, Pydantic, validations numériques/chaînes, `response_model`, codes HTTP, `UploadFile`, `HTTPException`, dépendances `yield`, CORS, `BackgroundTasks`, `APIRouter`, `TestClient`, `lifespan`).
  - **5 questions hors corpus (`Q16` à `Q20`)** dont la réponse est absente de la documentation (tarif fictif FastAPI Enterprise, Django ORM, chart Helm AWS EKS/ArgoCD, numéro d'astreinte interne, plugin fictif QuantumCache).

### 2.2 Métriques mesurées (`src/rag/evaluator.py`)
- **Pertinence de la recherche** (sur les 15 questions dans le corpus) :
  - **Hit Rate@k** : part des questions pour lesquelles au moins un passage de la source attendue figure dans le top-`k`.
  - **Precision@k** : proportion moyenne de passages pertinents parmi les `k` premiers résultats retournés.
  - **Recall@k** : proportion des sources attendues retrouvées dans le top-`k`.
  - **MRR** (*Mean Reciprocal Rank*) : inverse moyen du rang du premier passage pertinent.
- **Qualité de la génération** (sur les 20 questions, évaluée via *LLM-as-a-Judge* structuré + règles déterministes) :
  - **Exactitude** (`0.0`, `0.5`, `1.0`) : conformité avec la réponse de référence (pour une question hors corpus, `1.0` si refus correct sans invention).
  - **Fidélité aux sources** (`0.0`, `0.5`, `1.0`) : respect strict des extraits fournis sans ajout externe.
  - **Nombre d'hallucinations** : nombre de réponses contenant au moins une information inventée ou absente des extraits.
  - **Taux de citation** : part des réponses dans le corpus contenant au moins une citation `[source: ...]`.
  - **Taux de refus hors corpus** : part des 5 questions hors corpus correctement refusées.

---

## 3. Comparaison chiffrée de deux configurations

Les deux configurations partagent le même index Qdrant (`chunk_size=1200`, `chunk_overlap=200`, 523 chunks, `gemini-embedding-001`, prompt `v2`, `gemini-3.5-flash-lite`) et font varier le nombre de passages récupérés **`k`** :

| Métrique | Config A (`k = 3`) | Config B (`k = 8`) | Écart (B − A) |
| :--- | :---: | :---: | :---: |
| **Hit Rate@k** *(15 q. corpus)* | **100,0 %** | **100,0 %** | `0,0 pt` |
| **Recall@k** *(15 q. corpus)* | **100,0 %** | **100,0 %** | `0,0 pt` |
| **MRR** *(15 q. corpus)* | **0,9333** | **0,9333** | `0,0000` |
| **Precision@k** *(taux de passages pertinents parmi les k)* | **88,89 %** | 75,00 % | `-13,89 pts` |
| **Exactitude globale** *(20 q.)* | 87,50 % | **92,50 %** | **`+5,00 pts`** |
| **Exactitude dans le corpus** *(15 q.)* | 83,33 % | **90,00 %** | **`+6,67 pts`** |
| **Fidélité aux sources** *(20 q.)* | **100,0 %** | **100,0 %** | `0,0 pt` |
| **Hallucinations constatées** | **0 / 20** | **0 / 20** | `0` |
| **Taux de citation** *(15 q. corpus)* | 93,33 % (14/15) | 93,33 % (14/15) | `0,0 pt` |
| **Taux de refus hors corpus** *(5 q.)* | **100,0 %** (5/5) | **100,0 %** (5/5) | `0,0 pt` |
| **Latence moyenne / question** | **6,21 s** | 6,48 s | `+0,27 s` |

### Configuration retenue : **Config B (`chunk_size=1200`, `overlap=200`, `k=8`, prompt `v2`)**
Bien que la **Precision@k** diminue logiquement en passant de `k=3` (`88,89 %`) à `k=8` (`75,00 %`) — les 5 passages supplémentaires incluant davantage de sections périphériques —, **Config B** améliore nettement l'**exactitude dans le corpus (+6,67 points, passant de `83,33 %` à `90,00 %`)** pour un surcoût de latence négligeable (`+0,27 s`) et sans aucune dégradation de la fidélité (`100 %`, `0` hallucination).

Exemples concrets d'amélioration entre `k=3` et `k=8` :
- **Q05** (*validations numériques `ge` et `lt` dans `Path()`*) : en `k=3`, les 3 extraits couvraient `ge` mais pas `lt` (`exactitude = 0,5`). En `k=8`, le chunk mentionnant `lt` est inclus et la réponse devient complète (`exactitude = 1,0`).
- **Q12** (*tâches en arrière-plan `BackgroundTasks`*) : en `k=3`, la classe `BackgroundTasks` était citée sans la méthode `add_task` (`exactitude = 0,5`). En `k=8`, l'extrait décrivant `add_task` est récupéré (`exactitude = 1,0`).

---

## 4. Analyse des hallucinations, erreurs et questions hors corpus

### 4.1 Hallucinations et faux négatifs constatés (causes)
- **Hallucinations stricto sensu** : **0 / 20** sur les deux configurations. Le durcissement du prompt (`system_v2.md` + `generation_v2.md`) empêche efficacement le modèle d'inventer ou de mobiliser sa mémoire paramétrique hors du bloc `<contexte>`.
- **Contrepartie observée (erreurs de couverture / faux négatifs)** :
  1. **Q09 (`HTTPException` 404 avec en-têtes personnalisés)** — `exactitude = 0,0` (Config A et Config B), `fidélité = 1,0` : l'assistant refuse de répondre (*« Je ne dispose pas de cette information… »*), d'où le taux de citation de `14/15` (`93,33 %`).
     - **Cause racine** : dans le dépôt officiel FastAPI, les extraits de code illustrant `headers={"X-Error": ...}` ne sont pas écrits en dur dans le fichier `.md`, mais inclus dynamiquement par MkDocs via des directives `{* ../../docs_src/handling_errors/... *}`. Comme `download_docs.py` supprime ces directives lors du nettoyage, le texte conservé mentionne la section *« Add custom headers »* sans le code exact, et le prompt strict `v2` conduit le modèle à refuser plutôt qu'à extrapoler.
  2. **Q13 (organisation d'une grande application avec `APIRouter`)** — `exactitude = 0,5` (Config A et Config B), `fidélité = 1,0` : la réponse reste fidèle aux extraits d'introduction de `tutorial/bigger-applications.md`, mais omet `APIRouter` et `app.include_router()` pour la même raison (exemples de code externalisés dans `docs_src/` et sections techniques plus bas dans la page).

### 4.2 Comportement sur les questions hors corpus (`Q16` à `Q20`)
- **Résultat** : **5 / 5 refus corrects (`100 %`)** dans les deux configurations, aucune invention sur le tarif FastAPI Enterprise (`Q16`), Django ORM (`Q17`), Helm/EKS/ArgoCD (`Q18`), le numéro d'astreinte interne (`Q19`) ou le plugin fictif QuantumCache (`Q20`).
- **Observation sur les scores de similarité** :
  - Questions dans le corpus (`Q01`–`Q15`) : top-1 généralement entre **`0,71` et `0,84`**.
  - Questions hors corpus (`Q16`–`Q20`) : top-1 systématiquement plus bas, entre **`0,57` et `0,68`**.
  - Sur `Q18` en Config A, le modèle a correctement refusé tout en listant en fin de message les fichiers consultés (`Sources : tutorial/first-steps.md`), comportement corrigé par une lecture plus riche en Config B.

---

## 5. Limites identifiées et pistes d'amélioration

1. **Inclusions de code MkDocs (`docs_src/*.py`)** : résoudre et injecter les fichiers Python référencés par `{* ../../docs_src/... *}` lors du téléchargement du corpus éliminerait directement les manques constatés sur `Q09` et `Q13`.
2. **Absence de seuil de similarité minimale** : ajouter un seuil cosinus (par ex. `score < 0,68`) avant l'appel LLM permettrait de court-circuiter la génération sur les questions hors corpus (gain de latence et de coût, et réduction du risque de faux positif).
3. **Recherche purement dense (vectorielle)** : sur des identifiants exacts (`HTTPException`, `APIRouter`, `add_task`, `lt`), une **recherche hybride** (BM25 lexical + embeddings denses + reranking) améliorerait encore la précision sur les termes techniques précis.
4. **Évaluation par juge LLM unique** : le recours au même fournisseur pour la génération et le juge introduit un biais potentiel ; une validation croisée avec un second modèle juge ou une revue humaine systématique renforcerait la robustesse du protocole.
