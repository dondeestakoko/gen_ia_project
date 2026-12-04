"""Tests unitaires pour l'outil SQLite creer_ticket / lister_tickets."""

from pathlib import Path

import pytest

from src.tools.tickets import creer_ticket, lister_tickets


def test_creer_et_lister_tickets(tmp_path: Path) -> None:
    db_path = tmp_path / "tickets.db"

    created = creer_ticket(
        titre="Erreur 422",
        description="Champ price manquant sur POST /items",
        priorite="haute",
        statut="ouvert",
        db_path=db_path,
    )

    assert created["id"] == 1
    assert created["priorite"] == "haute"
    assert created["statut"] == "ouvert"

    tickets = lister_tickets(db_path=db_path)
    assert len(tickets) == 1
    assert tickets[0]["titre"] == "Erreur 422"


def test_creer_ticket_rejette_arguments_invalides(tmp_path: Path) -> None:
    db_path = tmp_path / "tickets.db"

    with pytest.raises(ValueError, match="titre"):
        creer_ticket(titre="   ", description="desc", db_path=db_path)

    with pytest.raises(ValueError, match="Priorité"):
        creer_ticket(titre="Bug", description="desc", priorite="urgente", db_path=db_path)

    with pytest.raises(ValueError, match="Statut"):
        creer_ticket(titre="Bug", description="desc", statut="inconnu", db_path=db_path)


def test_lister_tickets_sans_base_retourne_liste_vide(tmp_path: Path) -> None:
    assert lister_tickets(db_path=tmp_path / "absent.db") == []
