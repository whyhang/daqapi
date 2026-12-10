"""
daqapi: an HTTP API for checking the quality of annotated data.

Run it with `uvicorn daqapi:app`. The web layer is in daqapi.api; the
analysis it serves (agreement metrics, annotator checks, disputes and
adjudication) is in the other subpackages.
"""

from daqapi.api.app import create_app

app = create_app()

__all__ = ["app", "create_app"]
