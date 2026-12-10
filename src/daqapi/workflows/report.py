"""
The report: agreement summary, leave-one-out, spam check and bad actors.

build_report() does the work and report_to_json() gives the JSON that
POST /report returns.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from daqapi.annotators.bad_actors import BadActor, exclude_annotators, find_bad_actors
from daqapi.annotators.influence import (
    _DEFAULT_OUTLIER_THRESHOLD,
    LeaveOneOutReport,
    leave_one_annotator_out,
)
from daqapi.annotators.spam import SpamVerdict, detect_spammers
from daqapi.metrics.agreement import majority_vote, percent_agreement
from daqapi.metrics.fleiss import fleiss_kappa, per_category_kappa
from daqapi.models import AnnotationCollection

DEFAULT_OUTLIER_THRESHOLD = _DEFAULT_OUTLIER_THRESHOLD


class NothingLeftError(Exception):
    """exclude_bad_actors removed every annotator with labels."""

    def __init__(self, bad_actors: list[BadActor]):
        self.bad_actors = bad_actors
        names = ", ".join(bad.annotator_id for bad in bad_actors)
        super().__init__(
            f"every annotator with labels is a bad actor ({names}), so there is "
            "nothing left to report on."
        )


@dataclass(frozen=True)
class Report:
    """Everything the report shows. Sections that were not asked for are None."""

    items: int
    annotators: int
    labels_provided: int
    percent_agreement: float | None
    majority_vote_distribution: dict[str, int]
    fleiss_kappa: float | None
    fleiss_kappa_error: str | None
    per_category_kappa: dict[str, float] | None
    per_category_kappa_error: str | None
    # Bad actors: None unless listed or excluded.
    bad_actors: list[BadActor] | None
    excluded: bool
    # Fleiss' kappa with the bad actors still in (only when they were excluded).
    kappa_before: float | None
    # Leave-one-out: asked for, and its result or why there is none.
    leave_one_out: bool
    loo: LeaveOneOutReport | None
    loo_error: str | None
    spam: list[SpamVerdict] | None


def build_report(
    collection: AnnotationCollection,
    leave_one_out: bool = False,
    leave_one_out_ci: bool = False,
    outlier_threshold: float = DEFAULT_OUTLIER_THRESHOLD,
    spam_check: bool = False,
    spam_base_rate: float | None = None,
    list_bad_actors: bool = False,
    exclude_bad_actors: bool = False,
) -> Report:
    """
    Computes the report. Raises NothingLeftError when excluding the bad
    actors leaves no labels, and ValueError / TypeError for data problems.
    """
    # Bad actors are found on the whole dataset: an annotator can only be
    # judged against their peers while those peers are still in the data.
    bad_actors: list[BadActor] | None = None
    excluded = False
    kappa_before = None
    if list_bad_actors or exclude_bad_actors:
        bad_actors = find_bad_actors(
            collection,
            base_rate=spam_base_rate,
            outlier_threshold=outlier_threshold,
        )

    if exclude_bad_actors and bad_actors:
        remaining = exclude_annotators(
            collection, {bad.annotator_id for bad in bad_actors}
        )
        if not any(a.label is not None for a in remaining.annotations):
            raise NothingLeftError(bad_actors)
        try:
            kappa_before = fleiss_kappa(collection)
        except ValueError:
            kappa_before = None
        # Everything below is about the data without them.
        collection = remaining
        excluded = True

    items_count = len({a.item_id for a in collection.annotations})
    annotators_count = len({a.annotator_id for a in collection.annotations})
    labels_count = sum(1 for a in collection.annotations if a.label is not None)

    try:
        pa = percent_agreement(collection)
    except ValueError:
        pa = None

    mv = majority_vote(collection)
    mv_counts = dict(Counter(mv.values()))

    fk_error = None
    try:
        fk = fleiss_kappa(collection)
    except ValueError as e:
        fk = None
        fk_error = str(e)

    pck_error = None
    try:
        pck = per_category_kappa(collection)
    except ValueError as e:
        pck = None
        pck_error = str(e)

    # Leave-one-annotator-out analysis (opt-in: it runs a bootstrap)
    loo: LeaveOneOutReport | None = None
    loo_error = None
    wants_loo = leave_one_out or leave_one_out_ci
    if wants_loo:
        try:
            loo = leave_one_annotator_out(
                collection,
                calc_ci=leave_one_out_ci,
                outlier_threshold=outlier_threshold,
            )
        except ValueError as e:
            loo_error = str(e)

    # Spam check (opt-in). Works with any design, no constant ratings needed.
    spam = detect_spammers(collection, base_rate=spam_base_rate) if spam_check else None

    return Report(
        items=items_count,
        annotators=annotators_count,
        labels_provided=labels_count,
        percent_agreement=pa,
        majority_vote_distribution=mv_counts,
        fleiss_kappa=fk,
        fleiss_kappa_error=fk_error,
        per_category_kappa=pck,
        per_category_kappa_error=pck_error,
        bad_actors=bad_actors,
        excluded=excluded,
        kappa_before=kappa_before,
        leave_one_out=wants_loo,
        loo=loo,
        loo_error=loo_error,
        spam=spam,
    )


def loo_to_json(loo: LeaveOneOutReport) -> dict[str, Any]:
    """JSON-ready dict for the leave-one-annotator-out result."""
    return {
        "full_kappa": loo.full_kappa,
        "delta_median": loo.delta_median,
        "delta_mad": loo.delta_mad,
        "outlier_threshold": loo.outlier_threshold,
        "mad_is_zero": loo.mad_is_zero,
        "ci_family_alpha": loo.ci_family_alpha,
        "ci_num_comparisons": loo.ci_num_comparisons,
        "annotators": [
            {
                "annotator_id": info.annotator_id,
                "items_rated": info.items_rated,
                "kappa_without": info.kappa_without,
                "delta": info.delta,
                "p_bar_without": info.p_bar_without,
                "p_bar_e_without": info.p_bar_e_without,
                "robust_score": info.robust_score,
                "is_outlier": info.is_outlier,
                "outlier_status": info.outlier_status,
                "delta_ci": (
                    {
                        "lower": info.delta_ci.lower_bound,
                        "upper": info.delta_ci.upper_bound,
                        "alpha": info.delta_ci.alpha,
                        "method": info.delta_ci.method,
                        "skipped_resamples": info.delta_ci.skipped_resamples,
                    }
                    if info.delta_ci is not None
                    else None
                ),
                "effect": info.effect,
                "error": info.error,
            }
            for info in loo.annotators
        ],
    }


def spam_to_json(verdicts: list[SpamVerdict]) -> list[dict[str, Any]]:
    """JSON-ready list for the spam check."""
    return [
        {
            "annotator_id": v.annotator_id,
            "status": v.status,
            "is_spammer": v.is_spammer,
            "score": v.score,
            "confidence": v.confidence,
            "confidence_percent": v.confidence_percent,
            "reasons": v.reasons,
            "suspicion": v.suspicion,
            "signals": {
                "labels": v.signals.labels,
                "agreement": v.signals.agreement,
                "agreement_kappa": v.signals.agreement_kappa,
                "agreement_items": v.signals.agreement_items,
                "speed": v.signals.speed,
                "median_seconds": v.signals.median_seconds,
                "variety": v.signals.variety,
                "entropy_bits": v.signals.entropy_bits,
                "reference_entropy_bits": v.signals.reference_entropy_bits,
                "gold_kappa": v.signals.gold_kappa,
                "gold_accuracy": v.signals.gold_accuracy,
                "gold_items": v.signals.gold_items,
            },
        }
        for v in verdicts
    ]


def bad_actors_to_json(
    bad_actors: list[BadActor],
    excluded: bool,
    kappa_before: float | None,
) -> dict[str, Any]:
    """JSON-ready block for the bad actors."""
    return {
        "excluded": excluded,
        # Only set when they were excluded: the kappa the report would show
        # with them left in.
        "fleiss_kappa_with_bad_actors": kappa_before if excluded else None,
        "annotators": [
            {
                "annotator_id": bad.annotator_id,
                "sources": list(bad.sources),
                "reasons": list(bad.reasons),
                "spam_score": bad.spam.score if bad.spam else None,
                "spam_confidence_percent": (
                    bad.spam.confidence_percent if bad.spam else None
                ),
                "spam_reasons": list(bad.spam.reasons) if bad.spam else [],
                "outlier_score": (
                    bad.influence.robust_score if bad.influence else None
                ),
                "kappa_delta": bad.influence.delta if bad.influence else None,
            }
            for bad in bad_actors
        ],
    }


def report_to_json(report: Report) -> dict[str, Any]:
    """The report as POST /report returns it."""
    output: dict[str, Any] = {
        "items": report.items,
        "annotators": report.annotators,
        "labels_provided": report.labels_provided,
        "percent_agreement": report.percent_agreement,
        "majority_vote_distribution": report.majority_vote_distribution,
        "fleiss_kappa": report.fleiss_kappa,
        "per_category_kappa": report.per_category_kappa,
    }
    if report.bad_actors is not None:
        output["bad_actors"] = bad_actors_to_json(
            report.bad_actors, report.excluded, report.kappa_before
        )
    if report.leave_one_out:
        output["leave_one_annotator_out"] = (
            loo_to_json(report.loo) if report.loo is not None else None
        )
    if report.spam is not None:
        output["spam_check"] = spam_to_json(report.spam)
    return output
