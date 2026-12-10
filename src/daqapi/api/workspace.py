"""
Where the API keeps review folders between requests.

POST /report-dispute creates one folder per review under the workspace root,
named by a random id. It holds the review files (agreed.csv, disputed.csv,
to_review.csv) and, once adjudicated, the adjudication/ and
adjudication_test/ folders.
"""

import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from daqapi.disputes.adjudication import (
    ADJUDICATED_FILE,
    ADJUDICATION_DIR,
    AUDIT_FILE,
    GOLD_FILE,
    TEST_ADJUDICATION_DIR,
)
from daqapi.disputes.review_files import AGREED_FILE, DISPUTED_FILE, TO_REVIEW_FILE

# The review files, in the order report-dispute describes them.
REVIEW_FILES = (TO_REVIEW_FILE, DISPUTED_FILE, AGREED_FILE)
ADJUDICATION_FILES = (ADJUDICATED_FILE, GOLD_FILE, AUDIT_FILE)

_REVIEW_ID = re.compile(r"^[0-9a-f]{32}$")


def default_root() -> Path:
    """The workspace used when none is configured: a folder in the temp dir."""
    return Path(tempfile.gettempdir()) / "daqapi"


class ReviewNotFoundError(Exception):
    def __init__(self, review_id: str):
        self.review_id = review_id
        super().__init__(f"No review with id '{review_id}'.")


class Workspace:
    """Review folders under one root, with one lock per review."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def new_review(self) -> tuple[str, Path]:
        """Creates an empty review folder and returns its id and path."""
        self.root.mkdir(parents=True, exist_ok=True)
        review_id = uuid.uuid4().hex
        path = self.root / review_id
        path.mkdir()
        return review_id, path

    def review_dir(self, review_id: str) -> Path:
        """The folder of an existing review. Ids are checked, never joined raw."""
        if not _REVIEW_ID.fullmatch(review_id):
            raise ReviewNotFoundError(review_id)
        path = self.root / review_id
        if not path.is_dir():
            raise ReviewNotFoundError(review_id)
        return path

    def review_ids(self) -> list[str]:
        """Every review in the workspace, by id."""
        if not self.root.is_dir():
            return []
        return sorted(
            p.name
            for p in self.root.iterdir()
            if p.is_dir() and _REVIEW_ID.fullmatch(p.name)
        )

    def delete(self, review_id: str) -> None:
        path = self.review_dir(review_id)
        with self.lock(review_id):
            shutil.rmtree(path)

    @contextmanager
    def lock(self, review_id: str) -> Iterator[None]:
        """Serialises requests that read or write the same review."""
        with self._locks_guard:
            lock = self._locks.setdefault(review_id, threading.Lock())
        with lock:
            yield


def adjudication_folder(test: bool) -> str:
    return TEST_ADJUDICATION_DIR if test else ADJUDICATION_DIR
