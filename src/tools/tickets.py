"""Outil de gestion des tickets de support stockés dans une base locale SQLite."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

VALID_PRIORITIES = {"basse", "normale", "haute", "critique"}
VALID_STATUSES = {"ouvert", "en_cours", "resolu", "ferme"}


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    titre TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priorite TEXT NOT NULL,
                    statut TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )


def creer_ticket(
    titre: str,
    description: str,
    priorite: str = "normale",
    statut: str = "ouvert",
    db_path: Path = Path("data/tickets.db"),
) -> dict[str, object]:
    """Enregistre un nouveau ticket de support dans SQLite et retourne ses détails."""
    titre_clean = titre.strip()
    desc_clean = description.strip()
    prio_clean = priorite.strip().lower()
    statut_clean = statut.strip().lower()

    if not titre_clean:
        raise ValueError("Le titre du ticket ne peut pas être vide.")
    if not desc_clean:
        raise ValueError("La description du ticket ne peut pas être vide.")
    if prio_clean not in VALID_PRIORITIES:
        raise ValueError(
            f"Priorité invalide '{priorite}'. Valeurs autorisées : {sorted(VALID_PRIORITIES)}"
        )
    if statut_clean not in VALID_STATUSES:
        raise ValueError(
            f"Statut invalide '{statut}'. Valeurs autorisées : {sorted(VALID_STATUSES)}"
        )

    _init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO tickets (titre, description, priorite, statut, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (titre_clean, desc_clean, prio_clean, statut_clean, created_at),
            )
            ticket_id = cursor.lastrowid

    return {
        "id": ticket_id,
        "titre": titre_clean,
        "description": desc_clean,
        "priorite": prio_clean,
        "statut": statut_clean,
        "created_at": created_at,
    }


def lister_tickets(db_path: Path = Path("data/tickets.db")) -> list[dict[str, object]]:
    """Retourne tous les tickets enregistrés dans la base SQLite."""
    if not db_path.exists():
        return []
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, titre, description, priorite, statut, created_at FROM tickets ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]

