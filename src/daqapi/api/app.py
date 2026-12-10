"""The FastAPI application."""

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from fastapi import FastAPI

from daqapi.api.routes import generate, report, reviews
from daqapi.api.settings import Settings
from daqapi.api.workspace import Workspace

DESCRIPTION = """
Checks the quality of annotated data: agreement, spammers, bad actors,
disputed items, and the review that settles them.

| Endpoint | Does |
|---|---|
| `POST /report` | agreement report for an uploaded file |
| `POST /report-dispute` | finds disputed items and starts a review |
| `PUT /reviews/{review_id}/files/to_review.csv` | uploads the reviewer's decisions |
| `POST /reviews/{review_id}/adjudicate` | applies them: final labels and gold list |
| `POST /generate` | synthetic annotation file |

Errors have the body `{"detail": {"error": "<code>", "message": "..."}}`.
"""


def _version() -> str:
    try:
        return version("daqapi")
    except PackageNotFoundError:
        return "unknown"


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Builds the app. Without settings, they come from the environment
    (DAQAPI_WORKSPACE, DAQAPI_MAX_UPLOAD_MB).
    """
    settings = settings or Settings.from_env()
    app = FastAPI(title="daqapi", version=_version(), description=DESCRIPTION)
    app.state.settings = settings
    app.state.workspace = Workspace(settings.workspace)

    @app.get("/health", tags=["meta"], summary="Liveness check")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": _version()}

    app.include_router(report.router)
    app.include_router(reviews.router)
    app.include_router(generate.router)
    return app
