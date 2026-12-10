"""POST /report: the agreement report for an uploaded file."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Query, UploadFile, status

from daqapi.api.errors import api_error
from daqapi.api.settings import Settings, get_settings
from daqapi.api.uploads import uploaded_file
from daqapi.io.readers import DataValidationError, load_annotations
from daqapi.workflows.report import (
    DEFAULT_OUTLIER_THRESHOLD,
    NothingLeftError,
    build_report,
    report_to_json,
)

router = APIRouter(tags=["report"])

AnnotationFile = Annotated[
    UploadFile,
    File(description="Annotations as CSV, or JSON if the file name ends in .json"),
]
OutlierThreshold = Annotated[
    float,
    Query(
        gt=0, description="Score above which an annotator is a leave-one-out outlier"
    ),
]


@router.post(
    "/report",
    summary="Agreement report for an annotation file",
    response_description="Summary, kappas, and the sections asked for",
)
def report(
    file: AnnotationFile,
    settings: Annotated[Settings, Depends(get_settings)],
    leave_one_out: Annotated[
        bool,
        Query(description="Recompute Fleiss' kappa with each annotator left out"),
    ] = False,
    leave_one_out_ci: Annotated[
        bool,
        Query(
            description="As leave_one_out, plus a bootstrap CI per annotator (slower)"
        ),
    ] = False,
    outlier_threshold: OutlierThreshold = DEFAULT_OUTLIER_THRESHOLD,
    spam_check: Annotated[
        bool, Query(description="Mark likely spammers, with a confidence")
    ] = False,
    spam_base_rate: Annotated[
        float | None,
        Query(gt=0, lt=1, description="Expected share of spammers, for the confidence"),
    ] = None,
    list_bad_actors: Annotated[
        bool, Query(description="List spam-check and leave-one-out bad actors")
    ] = False,
    exclude_bad_actors: Annotated[
        bool, Query(description="Report on the data without the bad actors")
    ] = False,
) -> dict[str, Any]:
    with uploaded_file(file, settings.max_upload_bytes) as path:
        try:
            collection = load_annotations(path)
            result = build_report(
                collection,
                leave_one_out=leave_one_out,
                leave_one_out_ci=leave_one_out_ci,
                outlier_threshold=outlier_threshold,
                spam_check=spam_check,
                spam_base_rate=spam_base_rate,
                list_bad_actors=list_bad_actors,
                exclude_bad_actors=exclude_bad_actors,
            )
        except NothingLeftError as e:
            raise api_error(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "nothing_left",
                str(e),
                bad_actors=[bad.annotator_id for bad in e.bad_actors],
            ) from e
        except (DataValidationError, ValueError, TypeError) as e:
            raise api_error(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "data_error", str(e)
            ) from e
    return report_to_json(result)
