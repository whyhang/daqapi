"""
The review workflow: find the disputed items, review them, adjudicate.

POST /report-dispute finds the disputes in an uploaded file and keeps the
three review files in a new review folder on the server. The reviewer
downloads to_review.csv, fills it in, uploads it back, and
POST /reviews/{id}/adjudicate writes adjudicated.csv, gold.csv and audit.csv,
which can then be downloaded.
"""

import os
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)

from daqapi.api.errors import api_error
from daqapi.api.settings import Settings, get_settings, get_workspace
from daqapi.api.uploads import save_upload, uploaded_file
from daqapi.api.workspace import (
    ADJUDICATION_FILES,
    REVIEW_FILES,
    ReviewNotFoundError,
    Workspace,
    adjudication_folder,
)
from daqapi.disputes.adjudication import (
    AdjudicationError,
    AdjudicationFilesExistError,
    file_edited_at,
    format_timestamp,
)
from daqapi.disputes.detect import DEFAULT_WEAK_MAJORITY_CUTOFF, format_fraction
from daqapi.disputes.review_files import (
    TO_REVIEW_FILE,
    ReviewFilesExistError,
    write_review_files,
)
from daqapi.io.readers import DataValidationError, load_with_rows
from daqapi.workflows.adjudicate import (
    AdjudicationWriteError,
    MissingAuditError,
    NothingToUpdateError,
    ReviewFolderNotFoundError,
    ReviewReadError,
    adjudication_to_json,
    run_adjudication,
)
from daqapi.workflows.dispute import (
    build_dispute_report,
    dispute_report_to_json,
    review_files_to_json,
)
from daqapi.workflows.report import DEFAULT_OUTLIER_THRESHOLD

router = APIRouter(tags=["review"])

ReviewFileName = Literal["to_review.csv", "disputed.csv", "agreed.csv"]
AdjudicationFileName = Literal["adjudicated.csv", "gold.csv", "audit.csv"]
WorkspaceDep = Annotated[Workspace, Depends(get_workspace)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
TestRun = Annotated[
    bool,
    Query(
        description="The test-run folder (adjudication_test/) instead of adjudication/"
    ),
]

_CSV = "text/csv; charset=utf-8"


def _cutoff(value: str) -> Fraction:
    """An exact fraction above 1/2 and at most 1 ("2/3", "0.75")."""
    try:
        cutoff = Fraction(value.strip())
    except (ValueError, ZeroDivisionError):
        cutoff = None
    if cutoff is None or not Fraction(1, 2) < cutoff <= 1:
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_cutoff",
            "weak_majority_cutoff must be a number or fraction above 1/2 and at "
            f"most 1, such as 0.75 or 2/3, got '{value}'",
        )
    return cutoff


def _review_dir(workspace: Workspace, review_id: str) -> Path:
    try:
        return workspace.review_dir(review_id)
    except ReviewNotFoundError as e:
        raise api_error(status.HTTP_404_NOT_FOUND, "review_not_found", str(e)) from e


def _file_url(request: Request, review_id: str, name: str) -> str:
    return request.url_for("download_review_file", review_id=review_id, name=name).path


def _result_url(request: Request, review_id: str, name: str, test: bool) -> str:
    path = request.url_for(
        "download_adjudication_file", review_id=review_id, name=name
    ).path
    return path + ("?test=true" if test else "")


def _summary(request: Request, review_id: str, folder: Path) -> dict[str, Any]:
    """What a review folder holds, with a download URL for every file."""
    to_review = folder / TO_REVIEW_FILE
    summary: dict[str, Any] = {
        "review_id": review_id,
        "to_review_edited_at": (
            format_timestamp(file_edited_at(to_review)) if to_review.is_file() else None
        ),
        "files": {
            name: _file_url(request, review_id, name)
            for name in REVIEW_FILES
            if (folder / name).is_file()
        },
    }
    for test in (False, True):
        sub = adjudication_folder(test)
        summary[sub] = {
            name: _result_url(request, review_id, name, test)
            for name in ADJUDICATION_FILES
            if (folder / sub / name).is_file()
        }
    return summary


@router.post(
    "/report-dispute",
    status_code=status.HTTP_201_CREATED,
    summary="Find disputed items and start a review",
    response_description=(
        "The review_id, the disputed items with their tags and reasons, and "
        "the review files with download URLs"
    ),
)
def report_dispute(
    request: Request,
    response: Response,
    file: Annotated[
        UploadFile,
        File(description="Annotations as CSV, or JSON if the file name ends in .json"),
    ],
    workspace: WorkspaceDep,
    settings: SettingsDep,
    use_bad_actors: Annotated[
        bool,
        Query(
            description="Leave bad actors' labels out of the votes, and add the "
            "BAD_ACTOR_FLIP and BAD_ACTOR_NOISE tags"
        ),
    ] = False,
    weak_majority_cutoff: Annotated[
        str,
        Query(
            description="WEAK_MAJORITY below this share of the votes: a fraction "
            "(2/3) or decimal, above 1/2 and at most 1"
        ),
    ] = format_fraction(DEFAULT_WEAK_MAJORITY_CUTOFF),
    outlier_threshold: Annotated[
        float,
        Query(gt=0, description="With use_bad_actors: the leave-one-out outlier bar"),
    ] = DEFAULT_OUTLIER_THRESHOLD,
) -> dict[str, Any]:
    cutoff = _cutoff(weak_majority_cutoff)
    with uploaded_file(file, settings.max_upload_bytes) as path:
        try:
            # The raw rows too, so agreed.csv / disputed.csv keep them unchanged.
            collection, source = load_with_rows(path)
            report = build_dispute_report(
                collection,
                use_bad_actors=use_bad_actors,
                weak_majority_cutoff=cutoff,
                outlier_threshold=outlier_threshold,
            )
        except (DataValidationError, ValueError, TypeError) as e:
            raise api_error(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "data_error", str(e)
            ) from e

        review_id, folder = workspace.new_review()
        try:
            files = write_review_files(
                collection, source, report, folder, input_path=path
            )
        except (ReviewFilesExistError, ValueError, OSError) as e:
            shutil.rmtree(folder, ignore_errors=True)
            raise api_error(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "write_error",
                f"Could not write the review files: {e}",
            ) from e

    output = dispute_report_to_json(report)
    file_info = review_files_to_json(files)
    for info in file_info.values():
        name = Path(info["path"]).name
        info["path"] = name
        info["url"] = _file_url(request, review_id, name)
    output["files"] = file_info
    response.headers["Location"] = request.url_for(
        "get_review", review_id=review_id
    ).path
    return {"review_id": review_id, **output}


@router.get("/reviews", summary="List the reviews in the workspace")
def list_reviews(request: Request, workspace: WorkspaceDep) -> dict[str, Any]:
    reviews = []
    for review_id in workspace.review_ids():
        try:
            folder = workspace.review_dir(review_id)
        except ReviewNotFoundError:
            continue  # deleted meanwhile
        reviews.append(_summary(request, review_id, folder))
    return {"reviews": reviews}


@router.get("/reviews/{review_id}", summary="What a review folder holds")
def get_review(
    request: Request, review_id: str, workspace: WorkspaceDep
) -> dict[str, Any]:
    folder = _review_dir(workspace, review_id)
    with workspace.lock(review_id):
        return _summary(request, review_id, folder)


@router.get(
    "/reviews/{review_id}/files/{name}",
    summary="Download a review file",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}}},
)
def download_review_file(
    review_id: str, name: ReviewFileName, workspace: WorkspaceDep
) -> Response:
    folder = _review_dir(workspace, review_id)
    with workspace.lock(review_id):
        return _csv_download(folder / name)


@router.put(
    "/reviews/{review_id}/files/to_review.csv",
    summary="Upload the reviewer's filled-in to_review.csv",
    response_description="The review folder, as GET /reviews/{review_id} shows it",
)
def upload_to_review(
    request: Request,
    review_id: str,
    file: Annotated[UploadFile, File(description="The filled-in to_review.csv")],
    workspace: WorkspaceDep,
    settings: SettingsDep,
) -> dict[str, Any]:
    folder = _review_dir(workspace, review_id)
    with workspace.lock(review_id):
        # Write next to it, then swap, so a failed upload leaves the old file.
        partial = folder / f".{TO_REVIEW_FILE}.upload"
        try:
            save_upload(file, partial, settings.max_upload_bytes)
            os.replace(partial, folder / TO_REVIEW_FILE)
        finally:
            partial.unlink(missing_ok=True)
        return _summary(request, review_id, folder)


@router.post(
    "/reviews/{review_id}/adjudicate",
    summary="Apply the reviewer's decisions",
    response_description=(
        "Where every item's label came from, and the adjudication files; "
        "paths are relative to the review, with download URLs"
    ),
)
def adjudicate_review(
    request: Request,
    review_id: str,
    workspace: WorkspaceDep,
    allow_undecided: Annotated[
        bool,
        Query(description="A blank Decision keeps the Current Label (no gold.csv)"),
    ] = False,
    force: Annotated[
        bool,
        Query(description="Rebuild the files from scratch; the audit trail restarts"),
    ] = False,
    update: Annotated[
        bool,
        Query(
            description="Replace only rows whose Timestamp is newer; can't be "
            "combined with force"
        ),
    ] = False,
    test: Annotated[
        bool,
        Query(
            description="Test run: simulate to_review.csv as filled in, and write "
            "to adjudication_test/"
        ),
    ] = False,
) -> dict[str, Any]:
    if force and update:
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_options",
            "force and update can't be combined.",
        )
    folder = _review_dir(workspace, review_id)
    sub = adjudication_folder(test)
    with workspace.lock(review_id):
        try:
            run = run_adjudication(
                folder,
                allow_undecided=allow_undecided,
                force=force,
                update=update,
                test=test,
            )
        except ReviewFolderNotFoundError as e:
            raise api_error(
                status.HTTP_404_NOT_FOUND,
                "review_not_found",
                f"No review with id '{review_id}'.",
            ) from e
        except NothingToUpdateError as e:
            raise api_error(
                status.HTTP_409_CONFLICT,
                "nothing_to_update",
                f"Nothing to update: {sub}/adjudicated.csv doesn't exist. Adjudicate "
                "once without update first, then use update after editing "
                "to_review.csv.",
            ) from e
        except MissingAuditError as e:
            raise api_error(
                status.HTTP_409_CONFLICT,
                "missing_audit",
                f"Can't update: {sub}/audit.csv doesn't exist, so the changes since "
                "the last run can't be worked out. Rebuild with force=true.",
            ) from e
        except AdjudicationError as e:
            n = len(e.problems)
            raise api_error(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "adjudication_error",
                f"The review can't be adjudicated ({n} problem{'' if n == 1 else 's'}).",
                problems=list(e.problems),
            ) from e
        except AdjudicationFilesExistError as e:
            raise api_error(
                status.HTTP_409_CONFLICT,
                "adjudication_exists",
                f"{sub}/ already holds adjudicated.csv, gold.csv or audit.csv. "
                "Pass force=true to rebuild them, or update=true to fold in newer "
                "decisions.",
            ) from e
        except (ReviewReadError, AdjudicationWriteError) as e:
            raise api_error(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "read_error" if isinstance(e, ReviewReadError) else "write_error",
                f"{type(e.cause).__name__}: {e.cause.strerror or e.cause}",
            ) from e

    output = adjudication_to_json(run)
    del output["review_dir"]
    files = output["files"]
    files["folder"] = sub
    for name, key in (
        ("adjudicated.csv", "adjudicated"),
        ("gold.csv", "gold"),
        ("audit.csv", "audit"),
    ):
        info = files[key]
        if info is None:
            continue
        info["path"] = f"{sub}/{name}"
        exists = (folder / sub / name).is_file()
        info["url"] = _result_url(request, review_id, name, test) if exists else None
    return {"review_id": review_id, **output}


@router.get(
    "/reviews/{review_id}/adjudication/{name}",
    summary="Download an adjudication file",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}}},
)
def download_adjudication_file(
    review_id: str,
    name: AdjudicationFileName,
    workspace: WorkspaceDep,
    test: TestRun = False,
) -> Response:
    folder = _review_dir(workspace, review_id)
    with workspace.lock(review_id):
        return _csv_download(folder / adjudication_folder(test) / name)


@router.delete(
    "/reviews/{review_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a review folder and everything in it",
)
def delete_review(review_id: str, workspace: WorkspaceDep) -> Response:
    _review_dir(workspace, review_id)
    workspace.delete(review_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _csv_download(path: Path) -> Response:
    if not path.is_file():
        raise api_error(
            status.HTTP_404_NOT_FOUND,
            "file_not_found",
            f"{path.parent.name}/{path.name} doesn't exist (yet)."
            if path.parent.name.startswith("adjudication")
            else f"{path.name} doesn't exist.",
        )
    return Response(
        content=path.read_bytes(),
        media_type=_CSV,
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )
