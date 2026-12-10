"""
Disputed items, and the JSON for them and for the review files.

build_dispute_report() finds the disputes; the review files are written with
daqapi.disputes.review_files.write_review_files.
"""

from fractions import Fraction
from typing import Any

from daqapi.annotators.bad_actors import find_bad_actors
from daqapi.disputes.detect import (
    DEFAULT_WEAK_MAJORITY_CUTOFF,
    DisputeReport,
    find_disputes,
)
from daqapi.disputes.review_files import ReviewFiles
from daqapi.models import AnnotationCollection
from daqapi.workflows.report import DEFAULT_OUTLIER_THRESHOLD


def build_dispute_report(
    collection: AnnotationCollection,
    use_bad_actors: bool = False,
    weak_majority_cutoff: Fraction = DEFAULT_WEAK_MAJORITY_CUTOFF,
    outlier_threshold: float = DEFAULT_OUTLIER_THRESHOLD,
) -> DisputeReport:
    """
    Finds the disputed items. With use_bad_actors, bad actors are found on the
    whole dataset first and their labels are left out of the votes.
    """
    bad_actor_ids = None
    if use_bad_actors:
        bad_actor_ids = {
            bad.annotator_id
            for bad in find_bad_actors(collection, outlier_threshold=outlier_threshold)
        }
    return find_disputes(
        collection,
        weak_majority_cutoff=weak_majority_cutoff,
        bad_actor_ids=bad_actor_ids,
    )


def review_files_to_json(files: ReviewFiles) -> dict[str, Any]:
    """JSON-ready dict for the three review files."""
    return {
        "agreed": {
            "path": str(files.agreed.path),
            "annotations": files.agreed.rows,
            "items": files.agreed.items,
        },
        "disputed": {
            "path": str(files.disputed.path),
            "annotations": files.disputed.rows,
            "items": files.disputed.items,
        },
        "to_review": {
            "path": str(files.to_review.path),
            "rows": files.to_review.rows,
            "items": files.to_review.items,
            "disputed_items": files.disputed_items,
            "too_few_votes_items": files.too_few_votes_items,
        },
    }


def dispute_report_to_json(report: DisputeReport) -> dict[str, Any]:
    """JSON-ready dict for the dispute report (without the "files" block)."""
    return {
        "items": report.items_checked,
        "disputed_items": len(report.items),
        "weak_majority_cutoff": float(report.weak_majority_cutoff),
        "weak_majority_cutoff_exact": str(report.weak_majority_cutoff),
        "used_bad_actors": report.used_bad_actors,
        "bad_actor_ids": list(report.bad_actor_ids),
        # The tags this run could produce, most severe first.
        "tag_order": list(report.tag_counts),
        "tag_counts": report.tag_counts,
        "not_assessable": list(report.not_assessable),
        "disputes": [
            {
                "item_id": item.item_id,
                "severity": item.severity,
                "tags": [
                    {"tag": tag, "reason": reason}
                    for tag, reason in zip(item.tags, item.reasons, strict=True)
                ],
                "votes": item.votes,
                "all_votes": item.all_votes,
                "winners": list(item.winners),
                "current_label": item.current_label,
                "gold_labels": list(item.gold_labels),
            }
            for item in report.items
        ],
    }
