"""
Adjudication: applies the reviewer's decisions in to_review.csv.

run_adjudication() reads a review folder, adjudicates it (optionally as a test
run or an update) and writes adjudicated.csv, gold.csv and audit.csv.
adjudication_to_json() gives the run as JSON.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daqapi.disputes.adjudication import (
    ADJUDICATED_FILE,
    ADJUDICATION_DIR,
    AUDIT_FILE,
    MODE_FORCE,
    MODE_NEW,
    MODE_UPDATE,
    TEST_ADJUDICATION_DIR,
    AdjudicatedItem,
    Adjudication,
    AdjudicationFiles,
    ReviewFolder,
    SimulatedReview,
    UpdateResult,
    adjudicate,
    build_audit,
    current_time,
    format_timestamp,
    load_review_dir,
    read_adjudicated,
    read_audit,
    simulate_review,
    update_adjudication,
    write_adjudication_files,
)


class ReviewFolderNotFoundError(Exception):
    """The review folder doesn't exist (or isn't a folder)."""

    def __init__(self, review_dir: Path):
        self.review_dir = review_dir
        super().__init__(f"Folder not found: {review_dir}")


class NothingToUpdateError(Exception):
    """update, but there is no adjudicated.csv from an earlier run."""

    def __init__(self, earlier: Path):
        self.earlier = earlier
        super().__init__(f"Nothing to update: {earlier} doesn't exist.")


class MissingAuditError(Exception):
    """update, but audit.csv is missing, so the changes can't be worked out."""

    def __init__(self, audit: Path):
        self.audit = audit
        super().__init__(
            f"Can't update: {audit} doesn't exist, so the changes since the "
            "last run can't be worked out."
        )


class ReviewReadError(Exception):
    """An OSError while reading the review files."""

    def __init__(self, cause: OSError):
        self.cause = cause
        super().__init__(f"Could not read the review files: {cause}")


class AdjudicationWriteError(Exception):
    """An OSError while writing the adjudication files."""

    def __init__(self, folder: Path, cause: OSError):
        self.folder = folder
        self.cause = cause
        super().__init__(f"Could not write the adjudication files in {folder}: {cause}")


@dataclass(frozen=True)
class AdjudicationRun:
    """One adjudicate run: what was decided, and where it was written."""

    review_dir: Path
    result: Adjudication
    files: AdjudicationFiles
    # The review folder as adjudicated (simulated as filled in for a test run).
    folder: ReviewFolder
    # The earlier adjudicated.csv, and what update changed in it.
    earlier: Path
    update: UpdateResult | None
    earlier_rows: int
    simulation: SimulatedReview | None


def adjudication_paths(
    review_dir: Path, output_dir: Path | None = None, test: bool = False
) -> tuple[Path, str]:
    """The folder adjudication/ (or adjudication_test/) goes in, and its name."""
    target = output_dir if output_dir is not None else review_dir
    return target, TEST_ADJUDICATION_DIR if test else ADJUDICATION_DIR


def run_adjudication(
    review_dir: Path,
    output_dir: Path | None = None,
    allow_undecided: bool = False,
    force: bool = False,
    update: bool = False,
    test: bool = False,
) -> AdjudicationRun:
    """
    Reads agreed.csv, disputed.csv and the filled-in to_review.csv from
    review_dir, writes adjudicated.csv (one final label per item), audit.csv
    and, if nothing is undecided, gold.csv into output_dir/adjudication.

    update: merge into the existing adjudicated.csv instead, replacing only
    the rows whose to_review.csv Timestamp is newer (no force needed).
    test: simulate to_review.csv as filled in (blank cells get KEEP, the
    reviewer "test-run" and the run's time; every note gets "test-run" or
    "test-run-update"), writing to output_dir/adjudication_test instead.

    Raises ReviewFolderNotFoundError, NothingToUpdateError, MissingAuditError,
    AdjudicationError (every problem in the folder), ReviewReadError,
    AdjudicationFilesExistError or AdjudicationWriteError. Nothing is
    written unless it succeeds.
    """
    target, folder_name = adjudication_paths(review_dir, output_dir, test)
    earlier = target / folder_name / ADJUDICATED_FILE
    audit_path = target / folder_name / AUDIT_FILE
    simulation: SimulatedReview | None = None
    merged: UpdateResult | None = None
    earlier_rows = 0
    run_at = current_time()
    try:
        if not review_dir.is_dir():
            raise ReviewFolderNotFoundError(review_dir)
        if update and not earlier.is_file():
            raise NothingToUpdateError(earlier)
        if update and not audit_path.is_file():
            raise MissingAuditError(audit_path)
        folder = load_review_dir(review_dir)
        if test:
            # From here on, exactly as if a reviewer had filled these in.
            simulation = simulate_review(folder, run_at, update=update)
            folder = simulation.folder
        current = adjudicate(folder, allow_undecided=allow_undecided)
        result = current
        if update:
            rows = read_adjudicated(earlier)
            earlier_rows = len(rows)
            merged = update_adjudication(current, rows)
            result = merged.adjudication
            audit = build_audit(
                current, result, MODE_UPDATE, run_at, read_audit(audit_path)
            )
        else:
            # A first run, or force: the trail starts again at run 1.
            audit = build_audit(
                current, result, MODE_FORCE if force else MODE_NEW, run_at
            )
    except OSError as e:
        raise ReviewReadError(e) from e

    try:
        # update rewrites the files on purpose: it needs no force.
        files = write_adjudication_files(
            result, target, force=force or update, audit=audit, folder_name=folder_name
        )
    except OSError as e:
        raise AdjudicationWriteError(target / folder_name, e) from e

    return AdjudicationRun(
        review_dir=review_dir,
        result=result,
        files=files,
        folder=folder,
        earlier=earlier,
        update=merged,
        earlier_rows=earlier_rows,
        simulation=simulation,
    )


def adjudication_to_json(run: AdjudicationRun) -> dict[str, Any]:
    """The run as JSON (paths as written on disk)."""
    result, files, update, simulation = (
        run.result,
        run.files,
        run.update,
        run.simulation,
    )

    def ids(items: list[AdjudicatedItem]) -> list[str]:
        return [it.item_id for it in items]

    return {
        "review_dir": str(run.review_dir),
        "test_run": None
        if simulation is None
        else {"note": simulation.note, "filled": simulation.filled},
        "items": len(result.items),
        "agreed_items": len(result.agreed),
        "reviewed_items": len(result.reviewed),
        "kept": len(result.kept),
        "changed": len(result.changed),
        "dropped": len(result.dropped),
        "undecided": len(result.undecided),
        "tag_counts": {
            tag: {"reviewed": c.reviewed, "changed": c.changed, "dropped": c.dropped}
            for tag, c in result.tag_counts.items()
        },
        "changed_items": ids(result.changed),
        "dropped_items": ids(result.dropped),
        "undecided_without_label": ids(result.undecided_without_label),
        "against_gold": ids(result.against_gold),
        "to_review_edited_at": format_timestamp(run.folder.edited_at),
        "blank_timestamps": ids(result.timestamps_from_file),
        "update": None
        if update is None
        else {
            "earlier_rows": run.earlier_rows,
            "updated": update.updated,
            "removed": update.removed,
            "added": update.added,
            "unchanged": len(update.unchanged),
            "not_applied": update.not_applied,
        },
        "files": {
            "folder": str(files.folder),
            "adjudicated": {
                "path": str(files.adjudicated.path),
                "items": files.adjudicated.rows,
            },
            "gold": {
                "path": str(files.gold_path),
                "written": files.gold is not None,
                "items": files.gold.rows if files.gold is not None else None,
                "removed_old_file": files.removed_old_gold,
            },
            "audit": None
            if files.audit is None
            else {
                "path": str(files.audit_path),
                "run": files.audit.run,
                "mode": files.audit.mode,
                "changed_items": files.audit.changed_items,
                "not_applied": files.audit.not_applied,
                "changes": files.audit.changes,
            },
        },
    }
