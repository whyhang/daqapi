"""Uploaded annotation files: saved to a temporary file the loaders can read."""

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException, UploadFile, status

_CHUNK = 1024 * 1024


def upload_suffix(upload: UploadFile) -> str:
    """
    .json for a file named *.json (any case), otherwise .csv.
    """
    name = upload.filename or ""
    return ".json" if Path(name).suffix.lower() == ".json" else ".csv"


def save_upload(upload: UploadFile, path: Path, max_bytes: int) -> None:
    """Copies the upload to path, refusing anything over max_bytes (HTTP 413)."""
    written = 0
    with path.open("wb") as out:
        while chunk := upload.file.read(_CHUNK):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail={
                        "error": "file_too_large",
                        "message": f"The upload is over the limit of {max_bytes} bytes.",
                    },
                )
            out.write(chunk)


@contextmanager
def uploaded_file(upload: UploadFile, max_bytes: int) -> Iterator[Path]:
    """The upload as a temporary file (input.csv or input.json), removed after."""
    folder = Path(tempfile.mkdtemp(prefix="daqapi-upload-"))
    try:
        path = folder / f"input{upload_suffix(upload)}"
        save_upload(upload, path, max_bytes)
        yield path
    finally:
        shutil.rmtree(folder, ignore_errors=True)
