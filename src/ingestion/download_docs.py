"""Téléchargement du corpus officiel FastAPI (Markdown) depuis GitHub."""

from __future__ import annotations

import re
from pathlib import Path

import httpx

BASE_RAW_URL = "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs"

FASTAPI_PAGES: list[str] = [
    "tutorial/index.md",
    "tutorial/first-steps.md",
    "tutorial/path-params.md",
    "tutorial/query-params.md",
    "tutorial/body.md",
    "tutorial/query-params-str-validations.md",
    "tutorial/path-params-numeric-validations.md",
    "tutorial/query-param-models.md",
    "tutorial/body-multiple-params.md",
    "tutorial/body-fields.md",
    "tutorial/body-nested-models.md",
    "tutorial/schema-extra-example.md",
    "tutorial/extra-data-types.md",
    "tutorial/cookie-params.md",
    "tutorial/header-params.md",
    "tutorial/response-model.md",
    "tutorial/extra-models.md",
    "tutorial/response-status-code.md",
    "tutorial/request-forms.md",
    "tutorial/request-files.md",
    "tutorial/handling-errors.md",
    "tutorial/path-operation-configuration.md",
    "tutorial/encoder.md",
    "tutorial/body-updates.md",
    "tutorial/dependencies/index.md",
    "tutorial/dependencies/classes-as-dependencies.md",
    "tutorial/dependencies/sub-dependencies.md",
    "tutorial/dependencies/dependencies-in-path-operation-decorators.md",
    "tutorial/dependencies/global-dependencies.md",
    "tutorial/dependencies/dependencies-with-yield.md",
    "tutorial/security/index.md",
    "tutorial/security/first-steps.md",
    "tutorial/security/get-current-user.md",
    "tutorial/security/simple-oauth2.md",
    "tutorial/security/oauth2-jwt.md",
    "tutorial/middleware.md",
    "tutorial/cors.md",
    "tutorial/sql-databases.md",
    "tutorial/bigger-applications.md",
    "tutorial/background-tasks.md",
    "tutorial/metadata.md",
    "tutorial/static-files.md",
    "tutorial/testing.md",
    "tutorial/debugging.md",
    "advanced/events.md",
    "advanced/websockets.md",
]

_MKDOCS_INCLUDE_RE = re.compile(r"\{\*.*?\*\}", re.DOTALL)
_LEGACY_INCLUDE_RE = re.compile(r"\{!.*?\.py!\}", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_markdown(raw_text: str) -> str:
    """Nettoie les balises spécifiques à MkDocs tout en conservant le texte et les titres."""
    text = _MKDOCS_INCLUDE_RE.sub("", raw_text)
    text = _LEGACY_INCLUDE_RE.sub("", text)
    text = _HTML_COMMENT_RE.sub("", text)
    lines = [
        line
        for line in text.splitlines()
        if not line.strip().startswith("///")
    ]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip() + "\n"


def download_fastapi_corpus(output_dir: Path = Path("data/corpus")) -> dict[str, object]:
    """Télécharge les pages FastAPI dans `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    failed: list[dict[str, str]] = []

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for rel_path in FASTAPI_PAGES:
            url = f"{BASE_RAW_URL}/{rel_path}"
            try:
                resp = client.get(url)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                failed.append({"page": rel_path, "error": str(exc)})
                continue

            dest = output_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(clean_markdown(resp.text), encoding="utf-8")
            downloaded.append(rel_path)

    return {
        "pages_downloaded": len(downloaded),
        "pages_failed": len(failed),
        "errors": failed,
    }


if __name__ == "__main__":
    result = download_fastapi_corpus()
    print(
        f"Téléchargement terminé : {result['pages_downloaded']} pages sauvegardées "
        f"({result['pages_failed']} échecs)."
    )
