import csv
import os
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from daqapi.annotators.bad_actors import find_bad_actors
from daqapi.disputes.adjudication import (
    ADJUDICATED_COLUMNS,
    ADJUDICATION_DIR,
    AUDIT_COLUMNS,
    GOLD_COLUMNS,
    MODE_FORCE,
    MODE_NEW,
    MODE_UPDATE,
    SOURCE_AGREED,
    SOURCE_DROPPED,
    SOURCE_REVIEWER,
    SOURCE_UNDECIDED,
    TEST_ADJUDICATION_DIR,
    AdjudicationError,
    AdjudicationFilesExistError,
    adjudicate,
    build_audit,
    file_edited_at,
    format_timestamp,
    gold_rows,
    load_review_dir,
    parse_timestamp,
    read_adjudicated,
    read_audit,
    read_to_review,
    simulate_review,
    update_adjudication,
    write_adjudication_files,
)
from daqapi.disputes.detect import find_disputes
from daqapi.disputes.review_files import (
    AGREED_FILE,
    DISPUTED_FILE,
    TO_REVIEW_COLUMNS,
    TO_REVIEW_FILE,
    write_review_files,
)
from daqapi.io.readers import load_csv, load_with_rows

DATA = Path(__file__).parents[1] / "data"
FIXTURES = [DATA / "sample.csv", DATA / "outliers.csv", DATA / "spam_known.csv"]

# A small dataset that hits every kind of to_review.csv row:
#   item_a, item_b  agreed (x x x; x x y is 2/3, not weak)
#   item_c          TIE (x y)
#   item_d          NO_MAJORITY (x x y w): 'w' appears on no other item
#   item_e          TOO_FEW_VOTES, one vote (y)
#   item_f          GOLD_MISMATCH: gold 'z', votes x x z
#   item_g          TOO_FEW_VOTES, no votes at all
SMALL = (
    "item_id,annotator_id,is_gold,label,gold_label\n"
    "item_a,u1,false,x,\n"
    "item_a,u2,false,x,\n"
    "item_a,u3,false,x,\n"
    "item_b,u1,false,x,\n"
    "item_b,u2,false,x,\n"
    "item_b,u3,false,y,\n"
    "item_c,u1,false,x,\n"
    "item_c,u2,false,y,\n"
    "item_d,u1,false,x,\n"
    "item_d,u2,false,x,\n"
    "item_d,u3,false,y,\n"
    "item_d,u4,false,w,\n"
    "item_e,u1,false,y,\n"
    "item_f,u1,true,x,z\n"
    "item_f,u2,true,x,z\n"
    "item_f,u3,true,z,z\n"
    "item_g,u1,false,,\n"
)


def _review_dir(tmp_path: Path, data: Path, use_bad_actors: bool = False) -> Path:
    """Runs report-dispute's file writer on `data` into tmp_path/review."""
    collection, source = load_with_rows(data)
    bad = None
    if use_bad_actors:
        bad = {b.annotator_id for b in find_bad_actors(collection)}
    report = find_disputes(collection, bad_actor_ids=bad)
    out = tmp_path / "review"
    write_review_files(collection, source, report, out)
    return out


def _small_dir(tmp_path: Path) -> Path:
    data = tmp_path / "small.csv"
    data.write_text(SMALL, encoding="utf-8")
    return _review_dir(tmp_path, data)


# When _fill says to_review.csv was last edited.
EDITED = datetime(2026, 1, 10, 18, 0, tzinfo=UTC)


def _local(moment: datetime) -> str:
    """How a moment is written in adjudicated.csv: local time, with offset."""
    return format_timestamp(moment.astimezone())


def _fill(
    review_dir: Path,
    decisions: dict[str, str] | None = None,
    default: str | None = "KEEP",
    reviewer: str = "alice",
    timestamps: dict[str, str] | None = None,
    edited: datetime = EDITED,
    notes: dict[str, str] | None = None,
) -> None:
    """
    Fills in to_review.csv: `decisions` by item id, `default` for the rest
    (None leaves them blank), each decided row signed by `reviewer`, and
    `timestamps` and `notes` by item id. Then sets the file's last edit to
    `edited`.
    """
    path = review_dir / TO_REVIEW_FILE
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        decision = (decisions or {}).get(row["Item ID"], default)
        if decision is not None:
            row["Decision"] = decision
            row["Reviewer"] = reviewer
        if row["Item ID"] in (timestamps or {}):
            row["Timestamp"] = (timestamps or {})[row["Item ID"]]
        if row["Item ID"] in (notes or {}):
            row["Notes"] = (notes or {})[row["Item ID"]]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(TO_REVIEW_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    os.utime(path, (edited.timestamp(), edited.timestamp()))


def _run(review_dir: Path, allow_undecided: bool = False):
    return adjudicate(load_review_dir(review_dir), allow_undecided=allow_undecided)


def _problems(review_dir: Path, allow_undecided: bool = False) -> list[str]:
    with pytest.raises(AdjudicationError) as e:
        _run(review_dir, allow_undecided)
    return e.value.problems


def _by_id(result) -> dict:
    return {it.item_id: it for it in result.items}


# --- Final labels -----------------------------------------------------------


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
@pytest.mark.parametrize("use_bad_actors", [False, True])
def test_agreed_items_keep_the_label_the_dispute_rules_agreed_on(
    path, use_bad_actors, tmp_path
):
    """
    An agreed item's majority vote over all labels is the single winner of the
    votes the rules used, so adjudicate needs no bad actors.
    """
    collection = load_csv(path)
    bad = None
    if use_bad_actors:
        bad = {b.annotator_id for b in find_bad_actors(collection)}
    report = find_disputes(collection, bad_actor_ids=bad)
    # The trusted votes' winner, per item, computed independently.
    trusted: dict[str, dict[str, int]] = {}
    for ann in collection.annotations:
        if ann.label is not None and (bad is None or ann.annotator_id not in bad):
            votes = trusted.setdefault(ann.item_id, {})
            votes[ann.label] = votes.get(ann.label, 0) + 1

    review_dir = _review_dir(tmp_path, path, use_bad_actors)
    _fill(review_dir)
    result = _run(review_dir)

    assert len(result.agreed) == report.items_checked - len(result.reviewed)
    for item in result.agreed:
        votes = trusted[item.item_id]
        winners = [k for k, n in votes.items() if n == max(votes.values())]
        assert winners == [item.final_label]


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_keeping_everything_gives_every_item_its_majority_vote(path, tmp_path):
    from daqapi.metrics.agreement import majority_vote

    review_dir = _review_dir(tmp_path, path)
    _fill(review_dir)
    result = _run(review_dir)
    expected = majority_vote(load_csv(path))
    assert {it.item_id: it.final_label for it in result.items} == expected
    assert not result.changed
    assert len(result.kept) == len(result.reviewed)


def test_decisions_give_the_final_labels(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(
        review_dir,
        {
            "item_c": "y",  # change
            "item_d": "x",  # same as the current label
            "item_e": "keep",  # keyword, any case
            "item_f": "z",  # the gold label
            "item_g": "DROP",
        },
    )
    result = _run(review_dir)
    items = _by_id(result)

    assert [it.item_id for it in result.items] == sorted(items)
    assert items["item_a"].source == SOURCE_AGREED
    assert items["item_a"].final_label == "x"
    assert items["item_b"].final_label == "x"

    assert (items["item_c"].final_label, items["item_c"].changed) == ("y", True)
    assert items["item_c"].previous_label == "x"
    assert (items["item_d"].final_label, items["item_d"].changed) == ("x", False)
    assert (items["item_e"].final_label, items["item_e"].changed) == ("y", False)
    assert items["item_f"].final_label == "z"
    assert items["item_f"].changed and not items["item_f"].against_gold
    assert items["item_g"].source == SOURCE_DROPPED
    assert not items["item_g"].written

    assert {it.source for it in result.reviewed} == {SOURCE_REVIEWER, SOURCE_DROPPED}
    assert [it.item_id for it in result.changed] == ["item_c", "item_f"]
    assert [it.item_id for it in result.kept] == ["item_d", "item_e"]
    assert [it.item_id for it in result.dropped] == ["item_g"]
    assert [it.item_id for it in result.written] == [f"item_{c}" for c in "abcdef"]


def test_a_label_seen_only_in_disputed_csv_can_be_chosen(tmp_path):
    """
    'w' is only on item_d, so only in disputed.csv. The labels come from the
    rows themselves, not from Label Counts (which leaves out bad actors).
    """
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_d": "w", "item_g": "DROP"})
    _rewrite_to_review(
        review_dir,
        lambda rows: [
            rows[0],
            *([*r[:4], "-", *r[5:]] for r in rows[1:]),  # blank Label Counts
        ],
    )
    result = _run(review_dir)
    assert _by_id(result)["item_d"].final_label == "w"
    assert result.labels == ("w", "x", "y", "z")


def test_a_label_only_a_bad_actor_used_can_be_chosen(tmp_path):
    """
    With bad actors left out, Label Counts leaves out their labels. A label
    only a bad actor gave is still a label in the data, found in disputed.csv.
    """
    data = tmp_path / "data.csv"
    data.write_text(
        "item_id,annotator_id,is_gold,label\n"
        # Unanimous without u4: BAD_ACTOR_NOISE, so only in disputed.csv.
        "i1,u1,false,x\ni1,u2,false,x\ni1,u3,false,x\ni1,u4,false,junk\n"
        # 2 of 3: agreed.
        "i2,u1,false,y\ni2,u2,false,y\ni2,u3,false,x\n",
        encoding="utf-8",
    )
    collection, source = load_with_rows(data)
    report = find_disputes(collection, bad_actor_ids={"u4"})
    review_dir = tmp_path / "review"
    write_review_files(collection, source, report, review_dir)
    (row,) = read_to_review(review_dir / TO_REVIEW_FILE)
    assert (row.cells["Tag"], row.cells["Label Counts"]) == ("BAD_ACTOR_NOISE", "x 3")
    assert "junk" not in (review_dir / AGREED_FILE).read_text()

    _fill(review_dir, {"i1": "junk"})
    assert _by_id(_run(review_dir))["i1"].final_label == "junk"


def test_keeping_a_non_gold_label_on_a_gold_item_is_against_gold(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    result = _run(review_dir)
    assert [it.item_id for it in result.against_gold] == ["item_f"]


def test_reviewer_and_notes_are_kept(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"}, reviewer="bob")
    item = _by_id(_run(review_dir))["item_c"]
    assert (item.reviewer, item.tag) == ("bob", "TIE")


def test_tag_counts_are_per_tag_most_severe_first(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"})
    counts = _run(review_dir).tag_counts
    assert list(counts) == ["GOLD_MISMATCH", "TIE", "NO_MAJORITY", "TOO_FEW_VOTES"]
    assert (counts["TIE"].reviewed, counts["TIE"].changed) == (1, 1)
    assert counts["TOO_FEW_VOTES"].reviewed == 2
    assert counts["TOO_FEW_VOTES"].dropped == 1


# --- Undecided items --------------------------------------------------------


def test_a_blank_decision_is_an_error_by_default(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y"}, default=None)
    problems = _problems(review_dir)
    # Every blank row is reported, each once.
    assert len(problems) == 4
    assert all("no Decision" in p for p in problems)
    assert not any("item_c" in p for p in problems)


def test_allow_undecided_keeps_the_current_label(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y"}, default=None)
    result = _run(review_dir, allow_undecided=True)
    items = _by_id(result)
    assert items["item_d"].source == SOURCE_UNDECIDED
    assert items["item_d"].final_label == "x"
    assert not items["item_d"].changed
    # No votes, so nothing to keep: left out, and listed.
    assert not items["item_g"].written
    assert [it.item_id for it in result.undecided_without_label] == ["item_g"]
    assert len(result.undecided) == 4
    assert result.kept == []  # undecided items are not counted as kept


def test_an_undecided_row_needs_no_reviewer(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, default=None, reviewer="")
    assert len(_run(review_dir, allow_undecided=True).undecided) == 5


# --- Invalid decisions ------------------------------------------------------


def test_a_decision_must_be_a_label_in_the_data(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "maybe", "item_d": "X", "item_g": "DROP"})
    problems = _problems(review_dir)
    assert len(problems) == 2
    assert "row 3 (item_c): Decision 'maybe' is not a label in the data" in problems[0]
    assert "use one of: w, x, y, z, or KEEP or DROP" in problems[0]
    # Labels are case-sensitive, with a hint.
    assert "Decision 'X' is not a label in the data (did you mean 'x'?)" in problems[1]


def test_a_decision_needs_a_reviewer(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"}, reviewer="  ")
    problems = _problems(review_dir)
    assert len(problems) == 5
    assert all(p.endswith("a Decision needs a Reviewer") for p in problems)


def test_keep_needs_a_current_label(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir)  # item_g has no votes
    (problem,) = _problems(review_dir)
    assert "(item_g): Decision KEEP, but the item has no Current Label" in problem


def test_keep_and_drop_are_ambiguous_when_they_are_labels(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text(
        "item_id,annotator_id,is_gold,label\ni1,u1,false,keep\ni1,u2,false,other\n",
        encoding="utf-8",
    )
    review_dir = _review_dir(tmp_path, data)
    _fill(review_dir, {"i1": "KEEP"})
    (problem,) = _problems(review_dir)
    assert "Decision 'KEEP' is ambiguous: 'keep' is also a label" in problem
    _fill(review_dir, {"i1": "drop"})  # the other keyword is fine
    assert _run(review_dir).dropped


# --- A folder that is not report-dispute's ----------------------------------


def _rewrite_to_review(review_dir: Path, edit) -> None:
    path = review_dir / TO_REVIEW_FILE
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    rows = edit(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def test_every_structural_problem_is_reported_at_once(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})

    def edit(rows):
        header, body = rows[0], rows[1:]
        col = {name: i for i, name in enumerate(header)}
        body[0][col["Tag"]] = "MYSTERY"
        body[1][col["Current Label"]] = "y"  # edited: not the majority vote
        body[1][col["Gold Labels"]] = "y"  # edited: not gold
        body[2][col["Item ID"]] = ""
        body.append(list(body[3]))  # a duplicate
        body.append(list(body[3]))
        body[-1][col["Item ID"]] = "item_a"  # also in agreed.csv
        body[-1][col["Decision"]] = "nonsense"  # not reached: already invalid
        return [header, *body]

    _rewrite_to_review(review_dir, edit)
    problems = _problems(review_dir)
    assert len(problems) == 7
    assert problems[0] == "to_review.csv row 2 (item_f): unknown Tag 'MYSTERY'"
    assert problems[1] == (
        "to_review.csv row 3 (item_c): Current Label 'y' is not the majority "
        "vote in disputed.csv ('x')"
    )
    assert problems[2] == (
        "to_review.csv row 3 (item_c): Gold Labels 'y' don't match disputed.csv ('')"
    )
    assert problems[3] == "to_review.csv row 4: empty Item ID"
    assert "row 7: item 'item_e' is listed again (first on row 5)" in problems[4]
    assert "row 8: item 'item_a' is also in agreed.csv" in problems[5]
    # item_d lost its Item ID, so disputed.csv has an item to_review.csv lacks.
    assert problems[6] == "disputed.csv: 1 item(s) not in to_review.csv: item_d"


def test_an_item_missing_from_disputed_csv_is_an_error(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    path = review_dir / DISPUTED_FILE
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text(
        "".join(line for line in lines if not line.startswith("item_c,")),
        encoding="utf-8",
    )
    (problem,) = _problems(review_dir)
    assert problem == (
        "to_review.csv row 3: item 'item_c' has no rows in disputed.csv; the "
        "files must come from the same report-dispute run"
    )


def test_many_unlisted_items_are_summarised(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text(
        "item_id,annotator_id,is_gold,label\n"
        + "".join(f"i{k:02d},u1,false,a\ni{k:02d},u2,false,b\n" for k in range(12)),
        encoding="utf-8",
    )
    review_dir = _review_dir(tmp_path, data)
    _rewrite_to_review(review_dir, lambda rows: rows[:1])  # every row removed
    (problem,) = _problems(review_dir)
    assert problem == (
        "disputed.csv: 12 item(s) not in to_review.csv: i00, i01, i02, i03, "
        "i04, i05, i06, i07, i08, i09 and 2 more"
    )


def test_agreed_and_disputed_must_share_columns(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    path = review_dir / AGREED_FILE
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(
            [[*r, "b1" if i else "batch_id"] for i, r in enumerate(rows)]
        )
    with pytest.raises(AdjudicationError) as e:
        load_review_dir(review_dir)
    expected = (
        "agreed.csv and disputed.csv have different columns "
        "(item_id, annotator_id, is_gold, label, gold_label, batch_id / "
        "item_id, annotator_id, is_gold, label, gold_label); they must come "
        "from the same input"
    )
    assert e.value.problems == [expected]


def test_a_missing_column_is_an_error(tmp_path):
    review_dir = _small_dir(tmp_path)
    notes = TO_REVIEW_COLUMNS.index("Notes")
    _rewrite_to_review(
        review_dir, lambda rows: [r[:notes] + r[notes + 1 :] for r in rows]
    )
    with pytest.raises(AdjudicationError) as e:
        load_review_dir(review_dir)
    assert e.value.problems == ["to_review.csv: missing columns: Notes"]


def test_missing_files_are_an_error(tmp_path):
    review_dir = _small_dir(tmp_path)
    (review_dir / AGREED_FILE).unlink()
    (review_dir / DISPUTED_FILE).unlink()
    with pytest.raises(AdjudicationError) as e:
        load_review_dir(review_dir)
    assert e.value.problems == [
        f"Not found: {review_dir / AGREED_FILE}",
        f"Not found: {review_dir / DISPUTED_FILE}",
    ]


def test_an_agreed_item_with_too_few_votes_is_an_error(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    with (review_dir / AGREED_FILE).open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["item_z", "u1", "false", "x", ""])
    (problem,) = _problems(review_dir)
    assert problem.startswith("agreed.csv: item 'item_z' has 1 vote(s)")


def test_invalid_agreed_and_disputed_csv_are_both_reported(tmp_path):
    review_dir = _small_dir(tmp_path)
    (review_dir / AGREED_FILE).write_text("item_id,label\nitem_a,x\n")
    (review_dir / DISPUTED_FILE).write_text(
        "item_id,annotator_id,is_gold\nitem_c,u1,maybe\n"
    )
    with pytest.raises(AdjudicationError) as e:
        load_review_dir(review_dir)
    assert len(e.value.problems) == 2
    assert e.value.problems[0].startswith("agreed.csv: Missing required columns")
    assert e.value.problems[1].startswith("disputed.csv: Errors found in data")


def test_a_spreadsheet_saved_to_review_csv_still_reads(tmp_path):
    """A byte order mark, padded cells, an extra column and blank rows."""
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"})
    path = review_dir / TO_REVIEW_FILE
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    rows = [[*r, "extra"] for r in rows]
    rows[0][-1] = "My Column"
    rows[1] = [f"  {cell} " for cell in rows[1]]
    rows.insert(2, [""] * len(rows[0]))  # a blank row in the middle ...
    rows.append([""] * len(rows[0]))  # ... and at the end
    rows[4][rows[0].index("Decision")] = "nonsense"  # item on file row 5
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)

    # Row numbers still count the blank row.
    (problem,) = _problems(review_dir)
    assert problem.startswith("to_review.csv row 5 ")

    rows[4][rows[0].index("Decision")] = "KEEP"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    assert len(_run(review_dir).reviewed) == 5
    assert [row.number for row in read_to_review(path)] == [2, 4, 5, 6, 7]


# --- Writing the adjudication folder ----------------------------------------


def _read(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return tuple(reader.fieldnames or ()), list(reader)


def test_both_files_go_into_an_adjudication_folder(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"}, reviewer="bob")
    before = {p.name: p.read_bytes() for p in review_dir.iterdir()}
    files = write_adjudication_files(_run(review_dir), review_dir)

    folder = review_dir / ADJUDICATION_DIR
    assert files.folder == folder
    assert sorted(p.name for p in folder.iterdir()) == ["adjudicated.csv", "gold.csv"]
    assert files.adjudicated.path == folder / "adjudicated.csv"
    assert files.gold is not None and files.gold.path == folder / "gold.csv"
    assert (files.adjudicated.rows, files.gold.rows) == (6, 6)
    assert not files.removed_old_gold
    # The review files are untouched.
    assert {
        p.name: p.read_bytes() for p in review_dir.iterdir() if p.is_file()
    } == before


def test_adjudicated_csv_has_one_row_per_labelled_item(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"}, reviewer="bob")
    files = write_adjudication_files(_run(review_dir), review_dir)
    columns, rows = _read(files.adjudicated.path)
    assert columns == ADJUDICATED_COLUMNS
    assert [r["Item ID"] for r in rows] == [f"item_{c}" for c in "abcdef"]
    assert rows[0] == {
        "Item ID": "item_a",
        "Final Label": "x",
        "Source": "agreed",
        "Previous Label": "x",
        "Changed": "no",
        "Tag": "",
        "Reviewer": "",
        "Notes": "",
        "Timestamp": "",
    }
    assert rows[2] == {
        "Item ID": "item_c",
        "Final Label": "y",
        "Source": "reviewer",
        "Previous Label": "x",
        "Changed": "yes",
        "Tag": "TIE",
        "Reviewer": "bob",
        "Notes": "",
        "Timestamp": _local(EDITED),
    }


def test_gold_csv_is_the_final_label_of_every_kept_item(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y", "item_f": "z", "item_g": "DROP"})
    files = write_adjudication_files(_run(review_dir), review_dir)
    assert files.gold is not None
    assert files.gold.path.read_bytes() == (
        b"item_id,gold_label\r\n"
        b"item_a,x\r\n"
        b"item_b,x\r\n"
        b"item_c,y\r\n"
        b"item_d,x\r\n"
        b"item_e,y\r\n"
        b"item_f,z\r\n"
    )
    assert GOLD_COLUMNS == ("item_id", "gold_label")


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_gold_csv_loads_as_gold_labels_for_the_data(path, tmp_path):
    """gold.csv's columns are the data's own, so it joins back by item_id."""
    review_dir = _review_dir(tmp_path, path)
    _fill(review_dir)
    files = write_adjudication_files(_run(review_dir), review_dir)
    assert files.gold is not None
    _, rows = _read(files.gold.path)
    gold = {r["item_id"]: r["gold_label"] for r in rows}
    items = {a.item_id for a in load_csv(path).annotations}
    assert set(gold) == items


def test_no_gold_csv_while_items_are_undecided(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"}, default=None)
    result = _run(review_dir, allow_undecided=True)
    assert not result.is_final
    files = write_adjudication_files(result, review_dir)
    assert files.gold is None
    assert files.gold_path == review_dir / ADJUDICATION_DIR / "gold.csv"
    assert not files.gold_path.exists()
    assert files.adjudicated.path.exists()
    with pytest.raises(ValueError, match="3 item\\(s\\) are undecided"):
        gold_rows(result)


def test_allow_undecided_with_everything_decided_still_writes_gold(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    result = _run(review_dir, allow_undecided=True)
    assert result.is_final
    assert write_adjudication_files(result, review_dir).gold is not None


def test_an_undecided_item_without_a_label_also_blocks_gold(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": ""})  # no votes, left blank
    result = _run(review_dir, allow_undecided=True)
    assert [it.item_id for it in result.undecided_without_label] == ["item_g"]
    assert write_adjudication_files(result, review_dir).gold is None


@pytest.mark.parametrize("name", ["adjudicated.csv", "gold.csv"])
def test_existing_files_are_not_overwritten_without_force(name, tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    result = _run(review_dir)
    folder = review_dir / ADJUDICATION_DIR
    folder.mkdir()
    (folder / name).write_text("mine")
    with pytest.raises(AdjudicationFilesExistError, match=name):
        write_adjudication_files(result, review_dir)
    assert [p.name for p in folder.iterdir()] == [name]
    assert (folder / name).read_text() == "mine"
    write_adjudication_files(result, review_dir, force=True)
    assert (folder / name).read_text() != "mine"


def test_force_with_undecided_items_removes_an_old_gold_csv(tmp_path):
    """Otherwise an old gold list would sit next to a newer adjudicated.csv."""
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    write_adjudication_files(_run(review_dir), review_dir)
    _fill(review_dir, {"item_c": "", "item_g": "DROP"})
    files = write_adjudication_files(
        _run(review_dir, allow_undecided=True), review_dir, force=True
    )
    assert files.gold is None and files.removed_old_gold
    assert not files.gold_path.exists()


def test_another_output_folder_and_its_parents_are_created(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    files = write_adjudication_files(_run(review_dir), tmp_path / "a" / "b")
    assert files.folder == tmp_path / "a" / "b" / ADJUDICATION_DIR
    assert files.adjudicated.path.exists()
    assert not (review_dir / ADJUDICATION_DIR).exists()


# --- Timestamps ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-01-15T14:30:00+01:00", datetime(2026, 1, 15, 13, 30, tzinfo=UTC)),
        ("2026-01-15 14:30Z", datetime(2026, 1, 15, 14, 30, tzinfo=UTC)),
        ("2026-01-15T14:30:07.9+00:00", datetime(2026, 1, 15, 14, 30, 7, tzinfo=UTC)),
        # No offset: local time.
        ("2026-01-15 14:30", datetime(2026, 1, 15, 14, 30).astimezone()),
        ("2026-01-15", datetime(2026, 1, 15).astimezone()),
    ],
)
def test_parse_timestamp(text, expected):
    value = parse_timestamp(text)
    assert value == expected
    assert value.tzinfo is not None and value.microsecond == 0


def test_format_timestamp_keeps_the_offset_to_the_second():
    moment = datetime(
        2026, 1, 15, 14, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))
    )
    assert format_timestamp(moment) == "2026-01-15T14:30:00+05:30"


@pytest.mark.parametrize("text", ["yesterday", "15/01/2026", "2026-13-01", "14:30"])
def test_parse_timestamp_rejects_other_text(text):
    with pytest.raises(ValueError):
        parse_timestamp(text)


def test_timestamps_come_from_the_row_or_the_files_last_edit(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(
        review_dir,
        {"item_g": "DROP"},
        timestamps={"item_c": "2026-01-09T08:00:00+00:00"},
    )
    folder = load_review_dir(review_dir)
    assert folder.edited_at == EDITED
    items = _by_id(adjudicate(folder))
    assert items["item_c"].timestamp == datetime(2026, 1, 9, 8, tzinfo=UTC)
    assert not items["item_c"].timestamp_from_file
    assert items["item_d"].timestamp == EDITED
    assert items["item_d"].timestamp_from_file
    assert items["item_a"].timestamp is None  # agreed: not reviewed

    files = write_adjudication_files(adjudicate(folder), review_dir)
    _, rows = _read(files.adjudicated.path)
    stamps = {r["Item ID"]: r["Timestamp"] for r in rows}
    assert stamps["item_a"] == ""
    # A written offset is kept as written.
    assert stamps["item_c"] == "2026-01-09T08:00:00+00:00"
    assert stamps["item_d"] == _local(EDITED)


def test_file_edited_at_is_local_to_the_second(tmp_path):
    path = tmp_path / "f"
    path.write_text("")
    os.utime(path, (EDITED.timestamp() + 0.75, EDITED.timestamp() + 0.75))
    edited = file_edited_at(path)
    assert edited == EDITED and edited.utcoffset() == EDITED.astimezone().utcoffset()


def test_an_unreadable_timestamp_is_an_error(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"}, timestamps={"item_c": "last tuesday"})
    (problem,) = _problems(review_dir)
    assert problem == (
        "to_review.csv row 3 (item_c): Timestamp 'last tuesday' is not an ISO "
        "8601 date and time (e.g. 2026-01-15 14:30)"
    )


def _adjudicate_to_files(review_dir: Path, allow_undecided: bool = False):
    """Runs adjudicate and writes the files (overwriting)."""
    result = _run(review_dir, allow_undecided)
    write_adjudication_files(result, review_dir, force=True)
    return result


def _update(review_dir: Path, allow_undecided: bool = False):
    earlier = read_adjudicated(review_dir / ADJUDICATION_DIR / "adjudicated.csv")
    return update_adjudication(_run(review_dir, allow_undecided), earlier)


T1 = "2026-01-10T09:00:00+00:00"
T0 = "2026-01-09T09:00:00+00:00"  # before T1
T2 = "2026-01-12T09:00:00+00:00"  # after T1 and EDITED


def test_update_replaces_only_newer_rows(tmp_path):
    review_dir = _small_dir(tmp_path)
    stamps = {i: T1 for i in ("item_c", "item_d", "item_e", "item_f", "item_g")}
    _fill(review_dir, {"item_g": "DROP"}, timestamps=stamps)
    _adjudicate_to_files(review_dir)

    # item_c: newer. item_d: edited, same Timestamp. item_e: edited, older.
    _fill(
        review_dir,
        {"item_c": "y", "item_d": "w", "item_e": "x", "item_g": "DROP"},
        timestamps={**stamps, "item_c": T2, "item_e": T0},
    )
    update = _update(review_dir)
    items = _by_id(update.adjudication)
    assert update.updated == ["item_c"]
    assert items["item_c"].final_label == "y"
    assert items["item_c"].timestamp == parse_timestamp(T2)
    assert update.unchanged == ["item_d", "item_e", "item_f"]
    # Kept as they were, though to_review.csv now says otherwise:
    assert (items["item_d"].final_label, items["item_e"].final_label) == ("x", "y")
    assert update.not_applied == ["item_d", "item_e"]
    assert update.added == update.removed == []


def test_update_removes_a_row_that_is_now_dropped(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"}, timestamps={"item_c": T1})
    _adjudicate_to_files(review_dir)
    _fill(review_dir, {"item_c": "DROP", "item_g": "DROP"}, timestamps={"item_c": T2})
    update = _update(review_dir)
    assert update.removed == ["item_c"]
    assert "item_c" not in {it.item_id for it in update.adjudication.written}


def test_update_adds_an_item_that_had_no_row(tmp_path):
    """Dropped before, so there's no earlier Timestamp: the decision applies."""
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "DROP", "item_g": "DROP"}, timestamps={"item_c": T1})
    _adjudicate_to_files(review_dir)
    # Even with an older Timestamp.
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"}, timestamps={"item_c": T0})
    update = _update(review_dir)
    assert update.added == ["item_c"]
    assert _by_id(update.adjudication)["item_c"].final_label == "y"
    # Still dropped, still no row: not "added".
    assert "item_g" not in update.added + update.unchanged


def test_update_counts_blank_timestamps_as_the_files_last_edit(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"}, timestamps={"item_c": T1})
    _adjudicate_to_files(review_dir)
    # Saved again later: every blank row is newer, the stamped one is not.
    later = EDITED + timedelta(days=1)
    _fill(review_dir, {"item_g": "DROP"}, timestamps={"item_c": T1}, edited=later)
    update = _update(review_dir)
    assert update.updated == ["item_d", "item_e", "item_f"]
    assert update.unchanged == ["item_c"]
    assert update.not_applied == []
    # Same edit time: nothing is newer.
    _adjudicate_to_files(review_dir)
    assert _update(review_dir).updated == []


def test_update_of_an_earlier_file_with_no_rows_adds_everything(tmp_path):
    """An earlier run can leave no rows, e.g. when every item was dropped."""
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    update = update_adjudication(_run(review_dir), [])
    assert update.added == ["item_c", "item_d", "item_e", "item_f"]
    assert update.adjudication.items == _run(review_dir).items


def test_update_keeps_earlier_undecided_rows_and_gold_follows(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "", "item_g": "DROP"}, timestamps={"item_c": T1})
    _adjudicate_to_files(review_dir, allow_undecided=True)
    assert not (review_dir / ADJUDICATION_DIR / "gold.csv").exists()

    # Decided now, with a newer Timestamp: the gold list can be written.
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"}, timestamps={"item_c": T2})
    update = _update(review_dir)
    assert update.updated == ["item_c"]
    assert update.adjudication.is_final
    files = write_adjudication_files(update.adjudication, review_dir, force=True)
    assert files.gold is not None
    assert b"item_c,y\r\n" in files.gold.path.read_bytes()


def test_update_recomputes_agreed_items(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    _adjudicate_to_files(review_dir)
    update = _update(review_dir)
    assert [it.item_id for it in update.adjudication.agreed] == ["item_a", "item_b"]


def test_update_refuses_an_earlier_file_from_another_folder(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    _adjudicate_to_files(review_dir)
    path = review_dir / ADJUDICATION_DIR / "adjudicated.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    col = {name: i for i, name in enumerate(rows[0])}
    rows[1][col["Source"]] = "reviewer"  # item_a is agreed now
    rows[3][col["Timestamp"]] = "soon"
    rows[4][col["Final Label"]] = ""
    rows.append(["item_zz", "x", "agreed", "x", "no", "", "", "", ""])
    rows.append(list(rows[2]))
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(AdjudicationError) as e:
        _update(review_dir)
    assert e.value.problems == [
        "adjudicated.csv row 2: item 'item_a' is 'reviewer' here but in agreed.csv now",
        "adjudicated.csv row 4: Timestamp 'soon' can't be read",
        "adjudicated.csv row 5: empty Final Label",
        "adjudicated.csv row 8: item 'item_zz' is not in this review folder",
        "adjudicated.csv row 9: item 'item_b' is listed twice",
        (
            "The earlier adjudicated.csv doesn't fit this review folder; "
            "rebuild it with force=true instead of update=true"
        ),
    ]


# --- The audit trail ----------------------------------------------------------

# When the runs below happen.
RUN1 = datetime(2026, 1, 10, 18, 5, tzinfo=UTC)
RUN2 = datetime(2026, 1, 11, 18, 5, tzinfo=UTC)
RUN3 = datetime(2026, 1, 12, 18, 5, tzinfo=UTC)


def _audited_run(review_dir: Path, mode: str, at: datetime):
    """One full adjudicate run, audit included."""
    current = _run(review_dir)
    folder = review_dir / ADJUDICATION_DIR
    written, earlier = current, None
    if mode == MODE_UPDATE:
        earlier_rows = read_adjudicated(folder / "adjudicated.csv")
        written = update_adjudication(current, earlier_rows).adjudication
        earlier = read_audit(folder / "audit.csv")
    audit = build_audit(current, written, mode, at, earlier)
    write_adjudication_files(written, review_dir, force=mode != MODE_NEW, audit=audit)
    return audit


def _audit_csv(review_dir: Path) -> list[dict[str, str]]:
    columns, rows = _read(review_dir / ADJUDICATION_DIR / "audit.csv")
    assert columns == AUDIT_COLUMNS
    return rows


def _changes(rows: list[dict[str, str]], run: int) -> list[tuple[str, ...]]:
    """A run's rows as (Item ID, Field, Old Value, New Value, Applied, Final Label)."""
    return [
        tuple(
            r[c]
            for c in (
                "Item ID",
                "Field",
                "Old Value",
                "New Value",
                "Applied",
                "Final Label",
            )
        )
        for r in rows
        if r["Run"] == str(run)
    ]


def test_a_first_run_logs_every_filled_cell(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(
        review_dir,
        {"item_c": "y", "item_g": "DROP"},
        timestamps={"item_c": T1},
        notes={"item_g": "no votes"},
    )
    audit = _audited_run(review_dir, MODE_NEW, RUN1)
    assert (audit.run, audit.mode, audit.summary) == (1, "new", "5 items changed")
    # In to_review.csv order (most severe first), fields in a fixed order.
    assert audit.changed_items == ["item_f", "item_c", "item_d", "item_e", "item_g"]

    rows = _audit_csv(review_dir)
    assert rows[0] == {
        "Run": "1",
        "Run At": "2026-01-10T18:05:00+00:00",
        "Mode": "new",
        "Item ID": "",
        "Field": "RUN",
        "Old Value": "",
        "New Value": "5 items changed",
        "Reviewer": "",
        "Decided At": "",
        "Applied": "",
        "Final Label": "",
    }
    assert _changes(rows, 1)[1:] == [
        ("item_f", "Decision", "", "KEEP", "yes", "x"),
        ("item_f", "Reviewer", "", "alice", "yes", "x"),
        ("item_c", "Decision", "", "y", "yes", "y"),
        ("item_c", "Reviewer", "", "alice", "yes", "y"),
        ("item_c", "Timestamp", "", T1, "yes", "y"),
        ("item_d", "Decision", "", "KEEP", "yes", "x"),
        ("item_d", "Reviewer", "", "alice", "yes", "x"),
        ("item_e", "Decision", "", "KEEP", "yes", "y"),
        ("item_e", "Reviewer", "", "alice", "yes", "y"),
        ("item_g", "Decision", "", "DROP", "yes", ""),
        ("item_g", "Reviewer", "", "alice", "yes", ""),
        ("item_g", "Notes", "", "no votes", "yes", ""),
    ]
    assert audit.changes == 12
    decided = {(r["Item ID"], r["Decided At"]) for r in rows[1:]}
    assert ("item_c", T1) in decided  # the row's own Timestamp
    assert ("item_d", _local(EDITED)) in decided  # blank: the file's last edit
    assert all(r["Reviewer"] == "alice" for r in rows[1:])


def test_update_runs_log_changes_since_the_last_run(tmp_path):
    review_dir = _small_dir(tmp_path)
    stamps = {"item_c": T1}
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"}, timestamps=stamps)
    _audited_run(review_dir, MODE_NEW, RUN1)

    # item_c: newer. item_d: blank Timestamp, so newer once the file is saved
    # again. item_e: a note, with an older Timestamp: not applied.
    later = EDITED + timedelta(days=1)
    _fill(
        review_dir,
        {"item_c": "x", "item_d": "w", "item_g": "DROP"},
        timestamps={"item_c": T2, "item_e": T0},
        notes={"item_e": "unsure"},
        edited=later,
    )
    audit = _audited_run(review_dir, MODE_UPDATE, RUN2)
    assert (audit.run, audit.summary) == (2, "3 items changed, 1 not applied")
    assert audit.not_applied == ["item_e"]
    rows = _audit_csv(review_dir)
    assert _changes(rows, 2) == [
        ("", "RUN", "", "3 items changed, 1 not applied", "", ""),
        ("item_c", "Decision", "y", "x", "yes", "x"),
        ("item_c", "Timestamp", T1, T2, "yes", "x"),
        ("item_d", "Decision", "KEEP", "w", "yes", "w"),
        ("item_e", "Notes", "", "unsure", "no", "y"),
        ("item_e", "Timestamp", "", T0, "no", "y"),
    ]
    # Run 1's rows are still there, and the header only once.
    assert len(_changes(rows, 1)) == 12  # RUN row and 11 cells
    text = (review_dir / ADJUDICATION_DIR / "audit.csv").read_text()
    assert text.count("Run,Run At") == 1

    # Old Value is the last value the trail saw: item_c's 'x', not 'y'.
    _fill(
        review_dir,
        {"item_c": "y", "item_d": "w", "item_g": "DROP"},
        timestamps={"item_c": T2, "item_e": T0},
        notes={"item_e": "unsure"},
        edited=later,
    )
    audit = _audited_run(review_dir, MODE_UPDATE, RUN3)
    assert _changes(_audit_csv(review_dir), 3) == [
        ("", "RUN", "", "1 item changed, 1 not applied", "", ""),
        # Same Timestamp as the kept row: not newer, so not applied.
        ("item_c", "Decision", "x", "y", "no", "x"),
    ]


def test_a_run_without_edits_adds_only_its_run_row(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    _audited_run(review_dir, MODE_NEW, RUN1)
    audit = _audited_run(review_dir, MODE_UPDATE, RUN2)
    assert (audit.run, audit.summary, audit.changes) == (2, "no changes", 0)
    assert _changes(_audit_csv(review_dir), 2) == [
        ("", "RUN", "", "no changes", "", "")
    ]


def test_cells_are_compared_as_typed(tmp_path):
    """'keep' to 'KEEP' is an edit, though the decision is the same."""
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "keep", "item_g": "DROP"})
    _audited_run(review_dir, MODE_NEW, RUN1)
    _fill(review_dir, {"item_c": "KEEP", "item_g": "DROP"})
    _audited_run(review_dir, MODE_UPDATE, RUN2)
    assert _changes(_audit_csv(review_dir), 2)[1:] == [
        ("item_c", "Decision", "keep", "KEEP", "yes", "x")
    ]


def test_force_starts_the_trail_again(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "y", "item_g": "DROP"})
    _audited_run(review_dir, MODE_NEW, RUN1)
    _fill(review_dir, {"item_c": "x", "item_g": "DROP"}, timestamps={"item_c": T2})
    _audited_run(review_dir, MODE_UPDATE, RUN2)

    audit = _audited_run(review_dir, MODE_FORCE, RUN3)
    assert (audit.run, audit.mode) == (1, "force")
    rows = _audit_csv(review_dir)
    assert {r["Run"] for r in rows} == {"1"}
    assert {r["Mode"] for r in rows} == {"force"}
    assert {r["Run At"] for r in rows} == {"2026-01-12T18:05:00+00:00"}
    # Compared with blank cells, as on a first run.
    assert ("item_c", "Decision", "", "x", "yes", "x") in _changes(rows, 1)


def test_a_notes_edit_without_a_newer_timestamp_is_not_applied(tmp_path):
    """The audit's Applied and the update's not_applied agree."""
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"}, timestamps={"item_c": T1})
    _audited_run(review_dir, MODE_NEW, RUN1)
    _fill(
        review_dir, {"item_g": "DROP"}, timestamps={"item_c": T1}, notes={"item_c": "?"}
    )
    earlier = read_adjudicated(review_dir / ADJUDICATION_DIR / "adjudicated.csv")
    assert update_adjudication(_run(review_dir), earlier).not_applied == ["item_c"]
    audit = _audited_run(review_dir, MODE_UPDATE, RUN2)
    assert audit.not_applied == ["item_c"]


def test_a_first_run_refuses_an_existing_audit_csv(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    folder = review_dir / ADJUDICATION_DIR
    folder.mkdir()
    (folder / "audit.csv").write_text("history")
    result = _run(review_dir)
    audit = build_audit(result, result, MODE_NEW, RUN1)
    with pytest.raises(AdjudicationFilesExistError, match="audit.csv"):
        write_adjudication_files(result, review_dir, audit=audit)
    assert (folder / "audit.csv").read_text() == "history"
    assert sorted(p.name for p in folder.iterdir()) == ["audit.csv"]


def test_writing_without_an_audit_leaves_audit_csv_alone(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    files = write_adjudication_files(_run(review_dir), review_dir)
    assert files.audit is None and files.audit_path is None
    assert not (review_dir / ADJUDICATION_DIR / "audit.csv").exists()


def test_build_audit_needs_a_known_mode(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    result = _run(review_dir)
    with pytest.raises(ValueError, match="Unknown mode 'sideways'"):
        build_audit(result, result, "sideways", RUN1)


def test_an_earlier_audit_that_doesnt_fit_is_refused(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_g": "DROP"})
    _audited_run(review_dir, MODE_NEW, RUN1)
    path = review_dir / ADJUDICATION_DIR / "audit.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    col = {name: i for i, name in enumerate(rows[0])}

    def row(**cells: str) -> list[str]:
        base = dict.fromkeys(AUDIT_COLUMNS, "")
        base.update({"Run": "2", "Mode": "update", "Field": "RUN"}, **cells)
        return [base[c] for c in AUDIT_COLUMNS]

    rows += [
        row(Run="two"),
        row(),  # a valid run 2
        row(Run="1"),  # after run 2
        row(Mode="sideways"),
        row(**{"Item ID": "item_c"}),  # a RUN row with an item
        row(**{"Item ID": "item_c", "Field": "Colour"}),
        row(**{"Item ID": "item_a", "Field": "Decision"}),  # agreed
    ]
    rows[1][col["Run"]] = "1"
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    result = _run(review_dir)
    with pytest.raises(AdjudicationError) as e:
        build_audit(result, result, MODE_UPDATE, RUN2, read_audit(path))
    first = len(rows) - 7 + 1  # file row number of the first added row
    assert e.value.problems == [
        f"audit.csv row {first}: Run 'two' is not a run number",
        f"audit.csv row {first + 2}: run 1 comes after run 2",
        f"audit.csv row {first + 3}: unknown Mode 'sideways'",
        f"audit.csv row {first + 4}: a RUN row has an Item ID",
        f"audit.csv row {first + 5}: unknown Field 'Colour'",
        f"audit.csv row {first + 6}: item 'item_a' is not in to_review.csv",
        (
            "The earlier audit.csv doesn't fit this review folder; rebuild it "
            "with force=true instead of update=true"
        ),
    ]


# --- Test runs: to_review.csv simulated as filled in ----------------------------


def test_simulate_review_fills_every_blank_cell(tmp_path):
    review_dir = _small_dir(tmp_path)  # to_review.csv as report-dispute wrote it
    folder = load_review_dir(review_dir)
    simulation = simulate_review(folder, RUN1)
    assert simulation.note == "test-run"
    assert simulation.filled == {"Decision": 5, "Reviewer": 5, "Timestamp": 5}
    cells = {r.cells["Item ID"]: r.cells for r in simulation.folder.rows}
    assert cells["item_c"]["Decision"] == "KEEP"
    assert cells["item_g"]["Decision"] == "DROP"  # no votes: nothing to keep
    assert {c["Reviewer"] for c in cells.values()} == {"test-run"}
    assert {c["Notes"] for c in cells.values()} == {"test-run"}
    assert {c["Timestamp"] for c in cells.values()} == {"2026-01-10T18:05:00+00:00"}
    # The loaded folder is not changed, and neither is the file.
    assert all(r.cells["Decision"] == "" for r in folder.rows)
    assert "KEEP" not in (review_dir / TO_REVIEW_FILE).read_text()


def test_simulate_review_keeps_what_the_reviewer_wrote(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(
        review_dir,
        {"item_c": "y"},
        default=None,
        reviewer="bob",
        timestamps={"item_c": T1},
        notes={"item_c": "checked"},
    )
    simulation = simulate_review(load_review_dir(review_dir), RUN2, update=True)
    assert simulation.note == "test-run-update"
    assert simulation.filled == {"Decision": 4, "Reviewer": 4, "Timestamp": 4}
    cells = {r.cells["Item ID"]: r.cells for r in simulation.folder.rows}
    assert cells["item_c"]["Decision"] == "y"
    assert cells["item_c"]["Reviewer"] == "bob"
    assert cells["item_c"]["Timestamp"] == T1
    assert cells["item_c"]["Notes"] == "checked; test-run-update"
    assert cells["item_d"]["Notes"] == "test-run-update"


def test_a_simulated_review_adjudicates_like_a_filled_one(tmp_path):
    review_dir = _small_dir(tmp_path)
    result = adjudicate(simulate_review(load_review_dir(review_dir), RUN1).folder)
    items = _by_id(result)
    assert result.is_final
    assert [it.item_id for it in result.dropped] == ["item_g"]
    assert not result.changed  # KEEP everywhere
    assert items["item_c"].reviewer == "test-run"
    assert items["item_c"].notes == "test-run"
    assert items["item_c"].timestamp == RUN1
    assert not result.timestamps_from_file


def test_a_simulated_review_still_checks_real_cells(tmp_path):
    review_dir = _small_dir(tmp_path)
    _fill(review_dir, {"item_c": "maybe"}, default=None)
    with pytest.raises(AdjudicationError) as e:
        adjudicate(simulate_review(load_review_dir(review_dir), RUN1).folder)
    (problem,) = e.value.problems
    assert "Decision 'maybe' is not a label in the data" in problem


def test_simulated_updates_are_newer_than_the_last_run(tmp_path):
    review_dir = _small_dir(tmp_path)
    first = adjudicate(simulate_review(load_review_dir(review_dir), RUN1).folder)
    write_adjudication_files(first, review_dir, folder_name=TEST_ADJUDICATION_DIR)
    earlier = read_adjudicated(review_dir / TEST_ADJUDICATION_DIR / "adjudicated.csv")
    later = simulate_review(load_review_dir(review_dir), RUN2, update=True)
    update = update_adjudication(adjudicate(later.folder), earlier)
    assert update.updated == ["item_c", "item_d", "item_e", "item_f"]
    assert update.not_applied == []
    assert {it.notes for it in update.adjudication.reviewed} == {"test-run-update"}


def test_test_runs_write_to_their_own_folder(tmp_path):
    review_dir = _small_dir(tmp_path)
    result = adjudicate(simulate_review(load_review_dir(review_dir), RUN1).folder)
    files = write_adjudication_files(
        result, review_dir, folder_name=TEST_ADJUDICATION_DIR
    )
    assert files.folder == review_dir / "adjudication_test"
    assert files.adjudicated.path.exists()
    assert not (review_dir / ADJUDICATION_DIR).exists()
