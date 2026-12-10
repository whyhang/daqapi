"""
Every error the API raises has the same body:

    {"detail": {"error": "<code>", "message": "<what went wrong>", ...}}

Request validation errors (a missing file, a parameter out of range) keep
FastAPI's own 422 body: {"detail": [{"loc": [...], "msg": "...", ...}]}.
"""

from typing import Any

from fastapi import HTTPException


def api_error(status_code: int, code: str, message: str, **extra: Any) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"error": code, "message": message, **extra},
    )
