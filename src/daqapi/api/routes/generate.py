"""POST /generate: a synthetic annotation file, returned as a download."""

import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Response

from daqapi.api.errors import api_error
from daqapi.synth.generator import generate_synthetic_data

router = APIRouter(tags=["generate"])

_MEDIA_TYPES = {"csv": "text/csv; charset=utf-8", "json": "application/json"}


def _labels(value: str) -> list[str]:
    """At least 2 distinct, non-empty, comma-separated labels."""
    labels = [part.strip() for part in value.split(",")]
    problem = None
    if any(not label for label in labels):
        problem = f"labels must not be empty, got '{value}'"
    elif len(set(labels)) != len(labels):
        problem = f"labels must be unique, got '{value}'"
    elif len(labels) < 2:
        problem = f"need at least 2 comma-separated labels, got '{value}'"
    if problem is not None:
        raise api_error(422, "invalid_labels", problem)
    return labels


@router.post(
    "/generate",
    summary="Synthetic annotation file",
    response_description="annotations.csv or annotations.json, as a download",
    responses={
        200: {
            "content": {"text/csv": {}, "application/json": {}},
            "description": "annotations.csv or annotations.json",
        }
    },
    response_class=Response,
)
def generate(
    format: Annotated[
        Literal["csv", "json"], Query(description="File format of the result")
    ] = "csv",
    items: Annotated[int, Query(ge=1, description="Number of items")] = 50,
    annotators: Annotated[
        int, Query(ge=1, description="Number of annotators; each rates every item")
    ] = 3,
    labels: Annotated[
        str, Query(description="Comma-separated labels, at least 2")
    ] = "positive,negative,neutral",
    accuracy: Annotated[
        float,
        Query(ge=0, le=1, description="Chance a normal annotator picks the true label"),
    ] = 0.8,
    spammer_share: Annotated[
        float,
        Query(ge=0, le=1, description="Share of annotators who always pick one label"),
    ] = 0.0,
    skip_rate: Annotated[
        float, Query(ge=0, le=1, description="Share of annotations randomly dropped")
    ] = 0.0,
    seed: Annotated[int, Query(description="Random seed")] = 42,
) -> Response:
    label_list = _labels(labels)
    folder = Path(tempfile.mkdtemp(prefix="daqapi-generate-"))
    try:
        path = folder / f"annotations.{format}"
        generate_synthetic_data(
            num_items=items,
            num_annotators=annotators,
            labels=label_list,
            accuracy=accuracy,
            spammer_share=spammer_share,
            skip_rate=skip_rate,
            seed=seed,
            output_csv=path if format == "csv" else None,
            output_json=path if format == "json" else None,
        )
        content = path.read_bytes()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return Response(
        content=content,
        media_type=_MEDIA_TYPES[format],
        headers={"Content-Disposition": f'attachment; filename="annotations.{format}"'},
    )
