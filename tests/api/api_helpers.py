"""Shared by the API tests (imported by name, like the test modules)."""

import csv
import io
from pathlib import Path

DATA = Path(__file__).parents[1] / "data"
SAMPLE_CSV = DATA / "sample.csv"
OUTLIERS_CSV = DATA / "outliers.csv"
SPAM_KNOWN_CSV = DATA / "spam_known.csv"


def upload(path: Path, name: str | None = None) -> dict:
    """The `files=` argument for posting path as the multipart field "file"."""
    return {"file": (name or path.name, path.read_bytes(), "application/octet-stream")}


def csv_upload(text: str, name: str = "to_review.csv") -> dict:
    return {"file": (name, text.encode("utf-8"), "text/csv")}


def fill_in(to_review: str, decisions: dict[str, dict[str, str]]) -> str:
    """to_review.csv's text with some rows' cells filled in, by item id."""
    rows = list(csv.DictReader(io.StringIO(to_review)))
    for row in rows:
        row.update(decisions.get(row["Item ID"], {}))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def library_report(path: Path, **options) -> dict:
    """What the library computes for the report, as JSON."""
    from daqapi.io.readers import load_annotations
    from daqapi.workflows.report import build_report, report_to_json

    return report_to_json(build_report(load_annotations(path), **options))
