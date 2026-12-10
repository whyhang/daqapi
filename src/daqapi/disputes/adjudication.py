"""
Reads the reviewer's decisions back in and produces one final label per item.

report-dispute writes a review folder (see daqapi.disputes.review_files). Once the
reviewer has filled in to_review.csv, this module reads all three files:

- agreed.csv     items that needed no review: each keeps its majority vote.
- disputed.csv   the rows of the reviewed items: the labels a decision may
                 use, and the votes to_review.csv is checked against.
- to_review.csv  one row per reviewed item, with the reviewer's Decision.

and writes two files into an "adjudication" folder:

- adjudicated.csv  one row per item with a final label, saying where the
                   label came from and when it was decided.
- gold.csv         the final gold list (item_id, gold_label), only when no
                   item is undecided.
- audit.csv        the trail of the reviewer's edits: every run appends a RUN
                   row, and a row for every reviewer cell (Decision, Reviewer,
                   Notes, Timestamp) that changed since the last run.

Decision, per to_review.csv row (surrounding whitespace ignored):

- a label      that label. It must appear in the data: as a label or gold
               label in agreed.csv or disputed.csv. Labels are case-sensitive.
- KEEP         the item keeps its Current Label (any case: keep, Keep, ...).
- DROP         the item gets no final label and is left out of both files.
- blank        undecided: an error, unless allow_undecided is set, in which
               case the item keeps its Current Label (or, if it has none, is
               left out), and gold.csv is not written.

Every row with a decision needs a Reviewer. If a label in the data is also
spelled keep or drop (in any case), a KEEP / DROP decision would be ambiguous
and is an error.

Timestamp, per to_review.csv row: when the reviewer made the decision, in ISO
8601 (2026-01-15, 2026-01-15 14:30, 2026-01-15T14:30:00+01:00, ...). A time
without an offset is local time. Blank means "as of the file's last edit":
to_review.csv's modification time. It is copied to adjudicated.csv, normalised
to seconds with the offset (2026-01-15T14:30:00+01:00).

Updating (update_adjudication): given the adjudicated.csv of an earlier run,
each reviewed item keeps its earlier row unless its to_review.csv Timestamp is
newer; then the row is replaced (or removed, if the item is now dropped). An
item with no earlier row (dropped, or left out, before) has nothing to compare
with, so its current decision is always used. Agreed items are recomputed.

Test runs (simulate_review): to try the whole flow without filling in
to_review.csv by hand, its rows can be simulated as filled in. Every blank
Decision becomes KEEP (DROP for an item with no votes, which has nothing to
keep), every blank Reviewer "test-run", every blank Timestamp the run's time,
and every Notes gets "test-run" ("test-run-update" for an update) after any
note already there. to_review.csv itself is not changed, and test runs write
to their own folder (adjudication_test), so they never mix with real ones.

The audit (build_audit) compares each to_review.csv row's reviewer cells, as
typed, with their values at the last run: the latest New Value audit.csv has
for that item and field (blank if none). It only sees the file when adjudicate
runs: edits in between show up as one change, and an edit undone before the
next run leaves no trace. A run in force or new mode starts a new trail at
run 1; an update run appends to it.

The three files must come from one report-dispute run: to_review.csv lists
exactly the items of disputed.csv, none of them in agreed.csv, and each row's
Current Label and Gold Labels match disputed.csv (KEEP and the gold check rely
on them).

Why majority vote is right for agreed.csv, even with use_bad_actors: an item
only lands there if no dispute tag fired. Then the trusted votes have a single
winner (no TIE) and the majority vote over all labels is that winner (no
BAD_ACTOR_FLIP). So the bad actors need not be found again.

Nothing is written unless every check passes, and every problem is reported at
once (AdjudicationError.problems).
"""

import csv
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from daqapi.disputes.detect import MIN_VOTES, TAG_ORDER
from daqapi.disputes.review_files import (
    AGREED_FILE,
    CURRENT_LABEL,
    DISPUTED_FILE,
    GOLD_LABELS,
    ITEM_ID,
    TAG,
    TIMESTAMP,
    TO_REVIEW_COLUMNS,
    TO_REVIEW_FILE,
    TOO_FEW_VOTES,
    WrittenFile,
)
from daqapi.io.readers import DataValidationError, load_with_rows
from daqapi.metrics.agreement import majority_vote
from daqapi.models import AnnotationCollection

# The folder (inside the output folder) that gets the files.
ADJUDICATION_DIR = "adjudication"
# ... and the one test runs use instead, so simulated results never mix with
# real ones (a real update would otherwise compare with test timestamps).
TEST_ADJUDICATION_DIR = "adjudication_test"
ADJUDICATED_FILE = "adjudicated.csv"
GOLD_FILE = "gold.csv"
AUDIT_FILE = "audit.csv"

# The reviewer's columns in to_review.csv.
DECISION = "Decision"
REVIEWER = "Reviewer"
NOTES = "Notes"

# Decision keywords, matched in any case.
KEEP = "KEEP"
DROP = "DROP"

# What a test run fills in: the Reviewer, and the note every row gets.
TEST_REVIEWER = "test-run"
TEST_NOTE = "test-run"
TEST_UPDATE_NOTE = "test-run-update"

# Every tag a to_review.csv row can carry, most severe first.
REVIEW_TAGS: tuple[str, ...] = (*TAG_ORDER, TOO_FEW_VOTES)

# Where an item's final label came from.
SOURCE_AGREED = "agreed"  # agreed.csv: its majority vote
SOURCE_REVIEWER = "reviewer"  # a label or KEEP from the reviewer
SOURCE_UNDECIDED = "undecided"  # blank, allowed: its current label
SOURCE_DROPPED = "dropped"  # DROP: no final label

# adjudicated.csv columns.
FINAL_LABEL = "Final Label"
SOURCE = "Source"
PREVIOUS_LABEL = "Previous Label"
CHANGED = "Changed"
ADJUDICATED_COLUMNS = (
    ITEM_ID,
    FINAL_LABEL,
    SOURCE,
    PREVIOUS_LABEL,
    CHANGED,
    TAG,
    REVIEWER,
    NOTES,
    TIMESTAMP,
)
# The Source values an adjudicated.csv row can have.
WRITTEN_SOURCES = (SOURCE_AGREED, SOURCE_REVIEWER, SOURCE_UNDECIDED)

# gold.csv columns: the annotation files' own names, so the list can be joined
# back onto the data by item_id.
GOLD_COLUMNS = ("item_id", "gold_label")

# audit.csv columns. One row per changed reviewer cell, after one RUN row per
# run (Item ID blank, New Value a summary).
RUN = "Run"
RUN_AT = "Run At"
MODE = "Mode"
FIELD = "Field"
OLD_VALUE = "Old Value"
NEW_VALUE = "New Value"
DECIDED_AT = "Decided At"
APPLIED = "Applied"
AUDIT_COLUMNS = (
    RUN,
    RUN_AT,
    MODE,
    ITEM_ID,
    FIELD,
    OLD_VALUE,
    NEW_VALUE,
    REVIEWER,
    DECIDED_AT,
    APPLIED,
    FINAL_LABEL,
)
# The reviewer's cells the audit follows, in the order it lists them.
AUDITED_FIELDS = (DECISION, REVIEWER, NOTES, TIMESTAMP)
# Field of the one row each run starts with.
RUN_FIELD = "RUN"
# Mode: a first run, an update run, or a forced rebuild.
MODE_NEW = "new"
MODE_UPDATE = "update"
MODE_FORCE = "force"
MODES = (MODE_NEW, MODE_UPDATE, MODE_FORCE)

# How many item ids a problem message lists.
_MAX_LISTED = 10


@dataclass(frozen=True)
class ReviewRow:
    """One row of to_review.csv (or of an earlier adjudicated.csv)."""

    # Its row number in the file, counting the header as row 1.
    number: int
    # Column -> cell, stripped. Every expected column is present.
    cells: dict[str, str]


@dataclass(frozen=True)
class ReviewFolder:
    """The three files report-dispute wrote, read back in."""

    agreed: AnnotationCollection
    disputed: AnnotationCollection
    rows: list[ReviewRow]
    # to_review.csv's last modification time: the Timestamp of rows that
    # leave it blank.
    edited_at: datetime


def parse_timestamp(text: str) -> datetime:
    """
    An ISO 8601 date or date and time as an aware datetime, to the second.
    No offset means local time. Raises ValueError for anything else.
    """
    value = datetime.fromisoformat(text.strip())
    if value.tzinfo is None:
        # astimezone() on a naive datetime reads it as local time.
        value = value.astimezone()
    return value.replace(microsecond=0)


def format_timestamp(value: datetime) -> str:
    """2026-01-15T14:30:00+01:00."""
    return value.isoformat(timespec="seconds")


def file_edited_at(path: str | Path) -> datetime:
    """A file's last modification time, local and to the second."""
    mtime = Path(path).stat().st_mtime
    return datetime.fromtimestamp(mtime).astimezone().replace(microsecond=0)


class AdjudicationError(Exception):
    """The review folder can't be adjudicated; `problems` lists every reason."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("\n".join(problems))


class AdjudicationFilesExistError(Exception):
    """adjudicated.csv or gold.csv already exists and force was not given."""


@dataclass(frozen=True)
class AdjudicatedItem:
    item_id: str
    # None when the item is left out of adjudicated.csv: dropped, or
    # undecided with no current label.
    final_label: str | None
    # SOURCE_AGREED, SOURCE_REVIEWER, SOURCE_UNDECIDED or SOURCE_DROPPED.
    source: str
    # The majority vote before review (to_review.csv's Current Label).
    previous_label: str | None
    # to_review.csv's Tag (None for agreed items).
    tag: str | None = None
    reviewer: str = ""
    notes: str = ""
    # The item's distinct gold labels in the data, sorted.
    gold_labels: tuple[str, ...] = ()
    # When it was decided: to_review.csv's Timestamp, or the file's last edit
    # time if blank. None for agreed items.
    timestamp: datetime | None = None
    # The Timestamp was blank, so timestamp is to_review.csv's last edit time.
    timestamp_from_file: bool = False
    # For the audit: the item's row number in to_review.csv, and its reviewer
    # cells as typed (AUDITED_FIELDS). None / empty for agreed items and for
    # rows read back from an earlier adjudicated.csv.
    review_row: int | None = None
    review_cells: dict[str, str] = field(default_factory=dict)

    @property
    def written(self) -> bool:
        """Whether the item has a row in adjudicated.csv (and gold.csv)."""
        return self.final_label is not None

    @property
    def changed(self) -> bool:
        """The reviewer picked a label other than the previous one."""
        return self.written and self.final_label != self.previous_label

    @property
    def against_gold(self) -> bool:
        """A gold item whose final label is not its gold label."""
        return (
            self.written
            and bool(self.gold_labels)
            and self.final_label not in self.gold_labels
        )


@dataclass(frozen=True)
class TagCounts:
    reviewed: int = 0
    changed: int = 0
    dropped: int = 0


@dataclass(frozen=True)
class Adjudication:
    # Every item from agreed.csv and to_review.csv, by item id, including the
    # ones left out of adjudicated.csv.
    items: list[AdjudicatedItem]
    # The labels a decision could use, sorted.
    labels: tuple[str, ...]

    def _with(self, source: str) -> list[AdjudicatedItem]:
        return [it for it in self.items if it.source == source]

    @property
    def written(self) -> list[AdjudicatedItem]:
        return [it for it in self.items if it.written]

    @property
    def agreed(self) -> list[AdjudicatedItem]:
        return self._with(SOURCE_AGREED)

    @property
    def reviewed(self) -> list[AdjudicatedItem]:
        return [it for it in self.items if it.source != SOURCE_AGREED]

    @property
    def kept(self) -> list[AdjudicatedItem]:
        """Reviewer decisions that kept the previous label (KEEP, or the same label)."""
        return [it for it in self._with(SOURCE_REVIEWER) if not it.changed]

    @property
    def changed(self) -> list[AdjudicatedItem]:
        return [it for it in self._with(SOURCE_REVIEWER) if it.changed]

    @property
    def dropped(self) -> list[AdjudicatedItem]:
        return self._with(SOURCE_DROPPED)

    @property
    def undecided(self) -> list[AdjudicatedItem]:
        """Left blank (allowed), whether or not they had a label to keep."""
        return self._with(SOURCE_UNDECIDED)

    @property
    def undecided_without_label(self) -> list[AdjudicatedItem]:
        """Left blank with no current label, so left out of adjudicated.csv."""
        return [it for it in self.undecided if not it.written]

    @property
    def is_final(self) -> bool:
        """Every item is decided, so gold.csv can be written."""
        return not self.undecided

    @property
    def against_gold(self) -> list[AdjudicatedItem]:
        return [it for it in self.items if it.against_gold]

    @property
    def timestamps_from_file(self) -> list[AdjudicatedItem]:
        """Items whose blank Timestamp became to_review.csv's last edit time."""
        return [it for it in self.items if it.timestamp_from_file]

    @property
    def tag_counts(self) -> dict[str, TagCounts]:
        """Reviewed, changed and dropped items per tag, most severe tag first."""
        counts: dict[str, TagCounts] = {}
        for tag in REVIEW_TAGS:
            tagged = [it for it in self.reviewed if it.tag == tag]
            if tagged:
                counts[tag] = TagCounts(
                    reviewed=len(tagged),
                    changed=sum(it.changed for it in tagged),
                    dropped=sum(it.source == SOURCE_DROPPED for it in tagged),
                )
        return counts


def _read_rows(path: Path, columns: tuple[str, ...]) -> list[ReviewRow]:
    """
    A CSV file's rows, every cell stripped, each with every one of `columns`.
    Extra columns are ignored; a missing one raises AdjudicationError. A byte
    order mark, as Excel writes, is ignored, and so are rows with every cell
    empty (spreadsheets can leave them at the end).
    """
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in reader.fieldnames or []]
        missing = [c for c in columns if c not in header]
        if missing:
            raise AdjudicationError(
                [f"{path.name}: missing columns: {', '.join(missing)}"]
            )
        blank = dict.fromkeys(columns, "")  # for rows shorter than the header
        rows = []
        for number, raw in enumerate(reader, start=2):
            cells = {
                (key or "").strip(): (value or "").strip()
                for key, value in raw.items()
                if isinstance(value, str | None)
            }
            if any(cells.values()):
                rows.append(ReviewRow(number, {**blank, **cells}))
        return rows


def read_to_review(path: str | Path) -> list[ReviewRow]:
    """The rows of a filled-in to_review.csv (see _read_rows)."""
    return _read_rows(Path(path), TO_REVIEW_COLUMNS)


def load_review_dir(review_dir: str | Path) -> ReviewFolder:
    """
    agreed.csv, disputed.csv and to_review.csv from a review folder. Raises
    AdjudicationError if any is missing or can't be read, or if agreed.csv
    and disputed.csv don't share their columns (they are one input, split).
    """
    folder = Path(review_dir)
    names = (AGREED_FILE, DISPUTED_FILE, TO_REVIEW_FILE)
    missing = [folder / n for n in names if not (folder / n).is_file()]
    if missing:
        raise AdjudicationError([f"Not found: {p}" for p in missing])

    problems: list[str] = []
    loaded = {}
    for name in (AGREED_FILE, DISPUTED_FILE):
        try:
            loaded[name] = load_with_rows(folder / name)
        except (DataValidationError, ValueError, UnicodeDecodeError) as e:
            problems.append(f"{name}: {e}")
    if len(loaded) == 2:
        agreed_cols = loaded[AGREED_FILE][1].columns
        disputed_cols = loaded[DISPUTED_FILE][1].columns
        if agreed_cols != disputed_cols:
            problems.append(
                f"{AGREED_FILE} and {DISPUTED_FILE} have different columns "
                f"({', '.join(agreed_cols)} / {', '.join(disputed_cols)}); "
                "they must come from the same input"
            )
    try:
        rows = read_to_review(folder / TO_REVIEW_FILE)
    except AdjudicationError as e:
        problems += e.problems
    except (UnicodeDecodeError, csv.Error) as e:
        problems.append(f"{TO_REVIEW_FILE}: can't be read: {e}")
    if problems:
        raise AdjudicationError(problems)
    return ReviewFolder(
        agreed=loaded[AGREED_FILE][0],
        disputed=loaded[DISPUTED_FILE][0],
        rows=rows,
        edited_at=file_edited_at(folder / TO_REVIEW_FILE),
    )


@dataclass(frozen=True)
class SimulatedReview:
    """A review folder with its to_review.csv rows filled in for a test run."""

    # The folder, with the simulated rows (to_review.csv itself is unchanged).
    folder: ReviewFolder
    # The note every row got: TEST_NOTE or TEST_UPDATE_NOTE.
    note: str
    # The time given to blank Timestamps.
    at: datetime
    # How many blank cells were filled, per column (Decision, Reviewer,
    # Timestamp). Notes are not counted: every row gets the note.
    filled: dict[str, int]


def _with_note(notes: str, note: str) -> str:
    """'checked; test-run' after an existing note, or just 'test-run'."""
    return f"{notes}; {note}" if notes else note


def simulate_review(
    folder: ReviewFolder, at: datetime, update: bool = False
) -> SimulatedReview:
    """
    The folder as if a reviewer had filled in to_review.csv (see the module
    docstring): blank cells get a simulated value, cells with a value are
    kept (and still checked), and every row's Notes gets the test note.

    at: the Timestamp for blank ones (the run's time, so that a test update
        sees the rows as newer).
    update: for an update run, the note is TEST_UPDATE_NOTE.
    """
    note = TEST_UPDATE_NOTE if update else TEST_NOTE
    stamp = format_timestamp(at)
    filled = dict.fromkeys((DECISION, REVIEWER, TIMESTAMP), 0)
    rows = []
    for row in folder.rows:
        cells = dict(row.cells)
        simulated = {
            # KEEP needs a label to keep; an item with no votes is dropped.
            DECISION: KEEP if cells[CURRENT_LABEL] else DROP,
            REVIEWER: TEST_REVIEWER,
            TIMESTAMP: stamp,
        }
        for name, value in simulated.items():
            if not cells[name]:
                cells[name] = value
                filled[name] += 1
        cells[NOTES] = _with_note(cells[NOTES], note)
        rows.append(ReviewRow(row.number, cells))
    return SimulatedReview(replace(folder, rows=rows), note, at, filled)


def labels_in_data(folder: ReviewFolder) -> set[str]:
    """Every label a decision may use: labels and gold labels in the data."""
    return {
        x
        for collection in (folder.agreed, folder.disputed)
        for ann in collection.annotations
        for x in (ann.label, ann.gold_label)
        if x is not None
    }


def _gold_by_item(collection: AnnotationCollection) -> dict[str, tuple[str, ...]]:
    """Item -> its distinct gold labels, sorted (empty if none), for every item."""
    gold: dict[str, set[str]] = {}
    for ann in collection.annotations:
        labels = gold.setdefault(ann.item_id, set())
        if ann.gold_label is not None:
            labels.add(ann.gold_label)
    return {item: tuple(sorted(labels)) for item, labels in gold.items()}


def _listed(ids: list[str]) -> str:
    shown = ", ".join(ids[:_MAX_LISTED])
    more = len(ids) - _MAX_LISTED
    return shown + (f" and {more} more" if more > 0 else "")


def _agreed_items(
    agreed: AnnotationCollection, problems: list[str]
) -> list[AdjudicatedItem]:
    """Each agreed.csv item with its majority vote as the final label."""
    votes = Counter(a.item_id for a in agreed.annotations if a.label is not None)
    majority = majority_vote(agreed)
    items = []
    for item_id, gold in sorted(_gold_by_item(agreed).items()):
        if votes[item_id] < MIN_VOTES:
            # report-dispute sends these to review, so this is not its output.
            problems.append(
                f"{AGREED_FILE}: item '{item_id}' has {votes[item_id]} "
                f"vote(s); items with fewer than {MIN_VOTES} belong in "
                f"{TO_REVIEW_FILE}"
            )
            continue
        label = majority[item_id]
        items.append(
            AdjudicatedItem(
                item_id=item_id,
                final_label=label,
                source=SOURCE_AGREED,
                previous_label=label,
                gold_labels=gold,
            )
        )
    return items


def _case_hint(value: str, labels: set[str]) -> str:
    same = sorted(label for label in labels if label.casefold() == value.casefold())
    return f" (did you mean '{same[0]}'?)" if same else ""


def _reviewed_item(
    review_row: ReviewRow,
    labels: set[str],
    current: str | None,
    gold: tuple[str, ...],
    edited_at: datetime,
    allow_undecided: bool,
    problems: list[str],
) -> AdjudicatedItem | None:
    """
    One to_review.csv row as an item, or None after adding its problems.
    current and gold are the item's majority vote and gold labels in
    disputed.csv; edited_at is the Timestamp if the row leaves it blank.
    """
    row = review_row.cells
    found: list[str] = []
    tag = row[TAG]
    decision = row[DECISION]
    reviewer = row[REVIEWER]

    if tag not in REVIEW_TAGS:
        found.append(f"unknown Tag '{tag}'")
    if row[CURRENT_LABEL] != (current or ""):
        found.append(
            f"Current Label '{row[CURRENT_LABEL]}' is not the majority vote in "
            f"{DISPUTED_FILE} ('{current or ''}')"
        )
    if row[GOLD_LABELS] != ", ".join(gold):
        found.append(
            f"Gold Labels '{row[GOLD_LABELS]}' don't match {DISPUTED_FILE} "
            f"('{', '.join(gold)}')"
        )

    final: str | None = None
    source = SOURCE_REVIEWER
    keyword = decision.upper()
    if decision == "":
        if not allow_undecided:
            found.append(
                "no Decision (use allow_undecided=true to keep the current label)"
            )
        source, final = SOURCE_UNDECIDED, current
    elif keyword in (KEEP, DROP):
        clash = sorted(label for label in labels if label.upper() == keyword)
        if clash:
            found.append(
                f"Decision '{decision}' is ambiguous: '{clash[0]}' is also a "
                "label in the data"
            )
        elif keyword == DROP:
            source = SOURCE_DROPPED
        elif current is None:
            found.append(
                "Decision KEEP, but the item has no Current Label to keep; "
                f"write a label or {DROP}"
            )
        else:
            final = current
    elif decision in labels:
        final = decision
    else:
        found.append(
            f"Decision '{decision}' is not a label in the data"
            f"{_case_hint(decision, labels)}; use one of: "
            f"{', '.join(sorted(labels))}, or {KEEP} or {DROP}"
        )

    if decision != "" and reviewer == "":
        found.append("a Decision needs a Reviewer")

    timestamp = edited_at
    if row[TIMESTAMP]:
        try:
            timestamp = parse_timestamp(row[TIMESTAMP])
        except ValueError:
            found.append(
                f"Timestamp '{row[TIMESTAMP]}' is not an ISO 8601 date and time "
                "(e.g. 2026-01-15 14:30)"
            )

    if found:
        where = f"{TO_REVIEW_FILE} row {review_row.number} ({row[ITEM_ID]})"
        problems += [f"{where}: {p}" for p in found]
        return None
    return AdjudicatedItem(
        item_id=row[ITEM_ID],
        final_label=final,
        source=source,
        previous_label=current,
        tag=tag,
        reviewer=reviewer,
        notes=row[NOTES],
        gold_labels=gold,
        timestamp=timestamp,
        timestamp_from_file=not row[TIMESTAMP],
        review_row=review_row.number,
        review_cells={name: row[name] for name in AUDITED_FIELDS},
    )


def adjudicate(folder: ReviewFolder, allow_undecided: bool = False) -> Adjudication:
    """
    The final label of every item: agreed items keep their majority vote,
    reviewed items take the reviewer's Decision (see the module docstring).

    folder: the review folder, loaded (load_review_dir).
    allow_undecided: a blank Decision keeps the Current Label instead of
        being an error.

    Raises AdjudicationError listing every problem found.
    """
    problems: list[str] = []
    labels = labels_in_data(folder)
    agreed_ids = {a.item_id for a in folder.agreed.annotations}
    disputed_gold = _gold_by_item(folder.disputed)
    disputed_majority = majority_vote(folder.disputed)

    seen: dict[str, int] = {}
    reviewed: list[AdjudicatedItem] = []
    for row in folder.rows:
        line, item_id = row.number, row.cells[ITEM_ID]
        if item_id == "":
            problems.append(f"{TO_REVIEW_FILE} row {line}: empty Item ID")
            continue
        if item_id in seen:
            problems.append(
                f"{TO_REVIEW_FILE} row {line}: item '{item_id}' is listed "
                f"again (first on row {seen[item_id]})"
            )
            continue
        seen[item_id] = line
        if item_id in agreed_ids:
            problems.append(
                f"{TO_REVIEW_FILE} row {line}: item '{item_id}' is also in "
                f"{AGREED_FILE}; the files must come from the same "
                "report-dispute run"
            )
            continue
        if item_id not in disputed_gold:
            problems.append(
                f"{TO_REVIEW_FILE} row {line}: item '{item_id}' has no rows in "
                f"{DISPUTED_FILE}; the files must come from the same "
                "report-dispute run"
            )
            continue
        item = _reviewed_item(
            row,
            labels,
            disputed_majority.get(item_id),
            disputed_gold[item_id],
            folder.edited_at,
            allow_undecided,
            problems,
        )
        if item is not None:
            reviewed.append(item)

    unlisted = sorted(set(disputed_gold) - set(seen))
    if unlisted:
        problems.append(
            f"{DISPUTED_FILE}: {len(unlisted)} item(s) not in {TO_REVIEW_FILE}: "
            f"{_listed(unlisted)}"
        )

    items = _agreed_items(folder.agreed, problems) + reviewed
    if problems:
        raise AdjudicationError(problems)
    items.sort(key=lambda it: it.item_id)
    return Adjudication(items=items, labels=tuple(sorted(labels)))


def adjudicated_rows(adjudication: Adjudication) -> list[dict[str, str]]:
    """The adjudicated.csv rows: every item with a final label, by item id."""
    return [
        {
            ITEM_ID: it.item_id,
            FINAL_LABEL: it.final_label or "",
            SOURCE: it.source,
            PREVIOUS_LABEL: it.previous_label or "",
            CHANGED: "yes" if it.changed else "no",
            TAG: it.tag or "",
            REVIEWER: it.reviewer,
            NOTES: it.notes,
            TIMESTAMP: format_timestamp(it.timestamp) if it.timestamp else "",
        }
        for it in adjudication.written
    ]


def read_adjudicated(path: str | Path) -> list[ReviewRow]:
    """
    The rows of an earlier adjudicated.csv, for update_adjudication. Raises
    AdjudicationError if a column is missing.
    """
    try:
        return _read_rows(Path(path), ADJUDICATED_COLUMNS)
    except (UnicodeDecodeError, csv.Error) as e:
        raise AdjudicationError([f"{ADJUDICATED_FILE}: can't be read: {e}"]) from e


@dataclass(frozen=True)
class UpdateResult:
    """How update_adjudication changed an earlier adjudicated.csv."""

    # The merged result: what the files now hold.
    adjudication: Adjudication
    # Reviewed items whose to_review.csv Timestamp is newer than their row,
    # which was replaced,
    updated: list[str]
    # ... or removed, because the item is now dropped or undecided with no label.
    removed: list[str]
    # Items that had no row (dropped or left out before) and now get one.
    added: list[str]
    # Reviewed items whose row was kept as it was: not newer.
    unchanged: list[str]
    # Those of them whose current row differs from the kept one (same_row):
    # edited in to_review.csv without a newer Timestamp, so not applied.
    not_applied: list[str]


def _earlier_items(
    rows: list[ReviewRow], current: dict[str, AdjudicatedItem]
) -> dict[str, AdjudicatedItem]:
    """
    An earlier adjudicated.csv's rows as items. Raises AdjudicationError if it
    doesn't fit the current review folder.
    """
    problems: list[str] = []
    items: dict[str, AdjudicatedItem] = {}
    for row in rows:
        cells = row.cells
        where = f"{ADJUDICATED_FILE} row {row.number}"
        item_id, source = cells[ITEM_ID], cells[SOURCE]
        now = current.get(item_id)
        found = []
        if item_id in items:
            found.append(f"item '{item_id}' is listed twice")
        elif now is None:
            found.append(f"item '{item_id}' is not in this review folder")
        elif source not in WRITTEN_SOURCES:
            found.append(f"unknown Source '{source}'")
        elif (source == SOURCE_AGREED) != (now.source == SOURCE_AGREED):
            place = AGREED_FILE if now.source == SOURCE_AGREED else TO_REVIEW_FILE
            found.append(f"item '{item_id}' is '{source}' here but in {place} now")
        if found:
            # Not this folder's row: its other cells don't matter.
            problems += [f"{where}: {p}" for p in found]
            continue
        if not cells[FINAL_LABEL]:
            found.append("empty Final Label")
        timestamp = None
        if source != SOURCE_AGREED:
            try:
                timestamp = parse_timestamp(cells[TIMESTAMP])
            except ValueError:
                found.append(f"Timestamp '{cells[TIMESTAMP]}' can't be read")
        if found:
            problems += [f"{where}: {p}" for p in found]
            continue
        assert now is not None
        items[item_id] = AdjudicatedItem(
            item_id=item_id,
            final_label=cells[FINAL_LABEL],
            source=source,
            previous_label=cells[PREVIOUS_LABEL] or None,
            tag=cells[TAG] or None,
            reviewer=cells[REVIEWER],
            notes=cells[NOTES],
            gold_labels=now.gold_labels,
            timestamp=timestamp,
        )
    if problems:
        hint = (
            f"The earlier {ADJUDICATED_FILE} doesn't fit this review folder; "
            "rebuild it with force=true instead of update=true"
        )
        raise AdjudicationError([*problems, hint])
    return items


def same_row(a: AdjudicatedItem, b: AdjudicatedItem) -> bool:
    """
    Whether two versions of an item give the same adjudicated.csv row (or
    both none): the same final label, source, reviewer, notes and timestamp.
    """
    return (a.final_label, a.source, a.reviewer, a.notes, a.timestamp) == (
        b.final_label,
        b.source,
        b.reviewer,
        b.notes,
        b.timestamp,
    )


def update_adjudication(
    current: Adjudication, earlier_rows: list[ReviewRow]
) -> UpdateResult:
    """
    Merges the current decisions into an earlier adjudicated.csv (its rows,
    from read_adjudicated): each reviewed item keeps its earlier row unless
    its current Timestamp is newer. Items with no earlier row take their
    current decision; agreed items are recomputed. See the module docstring.

    Raises AdjudicationError if the earlier file doesn't fit the folder.
    """
    now = {it.item_id: it for it in current.items}
    earlier = _earlier_items(earlier_rows, now)
    merged: list[AdjudicatedItem] = []
    updated: list[str] = []
    removed: list[str] = []
    added: list[str] = []
    unchanged: list[str] = []
    not_applied: list[str] = []
    for item in current.items:
        old = earlier.get(item.item_id)
        if item.source == SOURCE_AGREED:
            merged.append(item)
        elif old is None:
            merged.append(item)
            if item.written:
                added.append(item.item_id)
        elif (
            item.timestamp is not None
            and old.timestamp is not None
            and item.timestamp > old.timestamp
        ):
            merged.append(item)
            (updated if item.written else removed).append(item.item_id)
        else:
            merged.append(old)
            unchanged.append(item.item_id)
            if not same_row(item, old):
                not_applied.append(item.item_id)
    return UpdateResult(
        adjudication=Adjudication(items=merged, labels=current.labels),
        updated=updated,
        removed=removed,
        added=added,
        unchanged=unchanged,
        not_applied=not_applied,
    )


def current_time() -> datetime:
    """Now, local and to the second: a run's Run At."""
    return datetime.now().astimezone().replace(microsecond=0)


def read_audit(path: str | Path) -> list[ReviewRow]:
    """The rows of an earlier audit.csv, for build_audit."""
    try:
        return _read_rows(Path(path), AUDIT_COLUMNS)
    except (UnicodeDecodeError, csv.Error) as e:
        raise AdjudicationError([f"{AUDIT_FILE}: can't be read: {e}"]) from e


def _audit_state(
    rows: list[ReviewRow], items: set[str]
) -> tuple[int, dict[tuple[str, str], str]]:
    """
    The last run number in an earlier audit.csv, and each (item, field)'s
    latest New Value. Raises AdjudicationError if it doesn't fit the folder.
    """
    problems: list[str] = []
    last_run = 0
    state: dict[tuple[str, str], str] = {}
    for row in rows:
        cells = row.cells
        where = f"{AUDIT_FILE} row {row.number}"
        item_id, name = cells[ITEM_ID], cells[FIELD]
        found = []
        try:
            run = int(cells[RUN])
        except ValueError:
            run = 0
        if run < 1:
            found.append(f"Run '{cells[RUN]}' is not a run number")
        elif run < last_run:
            found.append(f"run {run} comes after run {last_run}")
        if cells[MODE] not in MODES:
            found.append(f"unknown Mode '{cells[MODE]}'")
        if name == RUN_FIELD:
            if item_id:
                found.append(f"a {RUN_FIELD} row has an Item ID")
        elif name not in AUDITED_FIELDS:
            found.append(f"unknown Field '{name}'")
        elif item_id not in items:
            found.append(f"item '{item_id}' is not in {TO_REVIEW_FILE}")
        if found:
            problems += [f"{where}: {p}" for p in found]
            continue
        last_run = max(last_run, run)
        if name != RUN_FIELD:
            state[(item_id, name)] = cells[NEW_VALUE]
    if problems:
        hint = (
            f"The earlier {AUDIT_FILE} doesn't fit this review folder; "
            "rebuild it with force=true instead of update=true"
        )
        raise AdjudicationError([*problems, hint])
    return last_run, state


@dataclass(frozen=True)
class AuditRun:
    """What one adjudicate run adds to audit.csv."""

    run: int
    run_at: datetime
    # MODE_NEW or MODE_FORCE start a new audit.csv; MODE_UPDATE appends.
    mode: str
    # The rows to write: the RUN row first, then one per changed cell.
    rows: list[dict[str, str]]
    # Items with at least one changed cell, in to_review.csv order,
    changed_items: list[str]
    # ... those of them whose current row is not what adjudicated.csv holds,
    not_applied: list[str]
    # ... and how many cells changed.
    changes: int

    @property
    def summary(self) -> str:
        """The RUN row's New Value: '2 items changed, 1 not applied'."""
        return _audit_summary(len(self.changed_items), len(self.not_applied))


def _audit_summary(changed: int, not_applied: int) -> str:
    if changed == 0:
        return "no changes"
    text = f"{changed} item{'' if changed == 1 else 's'} changed"
    return text + (f", {not_applied} not applied" if not_applied else "")


def build_audit(
    current: Adjudication,
    written: Adjudication,
    mode: str,
    run_at: datetime,
    earlier_rows: list[ReviewRow] | None = None,
) -> AuditRun:
    """
    This run's audit rows: every reviewer cell of to_review.csv that differs
    from its value at the last run (see the module docstring).

    current: adjudicate's result for to_review.csv as it is now.
    written: what the files will hold: current, or update_adjudication's
        merged result.
    mode: MODE_NEW, MODE_UPDATE or MODE_FORCE.
    earlier_rows: with MODE_UPDATE, the earlier audit.csv (read_audit). The
        other modes start a new trail, comparing with blank cells.

    Raises AdjudicationError if the earlier audit.csv doesn't fit the folder.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    reviewed = sorted(
        (it for it in current.items if it.review_row is not None),
        key=lambda it: it.review_row or 0,
    )
    last_run = 0
    state: dict[tuple[str, str], str] = {}
    if mode == MODE_UPDATE:
        last_run, state = _audit_state(
            earlier_rows or [], {it.item_id for it in reviewed}
        )
    run = last_run + 1
    stamp = format_timestamp(run_at)
    now_written = {it.item_id: it for it in written.items}

    rows: list[dict[str, str]] = []
    changed: list[str] = []
    not_applied: list[str] = []
    for item in reviewed:
        kept = now_written[item.item_id]
        applied = same_row(item, kept)
        for name in AUDITED_FIELDS:
            old = state.get((item.item_id, name), "")
            new = item.review_cells.get(name, "")
            if old == new:
                continue
            rows.append(
                {
                    RUN: str(run),
                    RUN_AT: stamp,
                    MODE: mode,
                    ITEM_ID: item.item_id,
                    FIELD: name,
                    OLD_VALUE: old,
                    NEW_VALUE: new,
                    REVIEWER: item.review_cells.get(REVIEWER, ""),
                    DECIDED_AT: format_timestamp(item.timestamp)
                    if item.timestamp
                    else "",
                    APPLIED: "yes" if applied else "no",
                    FINAL_LABEL: kept.final_label or "",
                }
            )
            if not changed or changed[-1] != item.item_id:
                changed.append(item.item_id)
                if not applied:
                    not_applied.append(item.item_id)

    run_row = dict.fromkeys(AUDIT_COLUMNS, "")
    run_row.update(
        {
            RUN: str(run),
            RUN_AT: stamp,
            MODE: mode,
            FIELD: RUN_FIELD,
            NEW_VALUE: _audit_summary(len(changed), len(not_applied)),
        }
    )
    return AuditRun(
        run=run,
        run_at=run_at,
        mode=mode,
        rows=[run_row, *rows],
        changed_items=changed,
        not_applied=not_applied,
        changes=len(rows),
    )


def gold_rows(adjudication: Adjudication) -> list[dict[str, str]]:
    """
    The gold.csv rows: item_id and its final label, by item id. Raises
    ValueError if some item is undecided: the list would not be final.
    """
    if not adjudication.is_final:
        raise ValueError(
            f"{len(adjudication.undecided)} item(s) are undecided; "
            "a gold list needs every item decided"
        )
    return [
        {"item_id": it.item_id, "gold_label": it.final_label or ""}
        for it in adjudication.written
    ]


@dataclass(frozen=True)
class AdjudicationFiles:
    folder: Path
    adjudicated: WrittenFile
    # Where gold.csv goes, and what was written there: None when some item is
    # undecided.
    gold_path: Path
    gold: WrittenFile | None
    # gold.csv from an earlier run was deleted (force, with undecided items),
    # so the folder never holds a gold list that disagrees with adjudicated.csv.
    removed_old_gold: bool = False
    # audit.csv, and this run's part of it. None only if written without one.
    audit_path: Path | None = None
    audit: AuditRun | None = None


def _write_csv(
    path: Path,
    columns: tuple[str, ...],
    rows: list[dict[str, str]],
    append: bool = False,
):
    """Writes rows under a header, or (append) adds them to the end of path."""
    with path.open("a" if append else "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not append:
            writer.writerow(columns)
        for row in rows:
            writer.writerow([row[col] for col in columns])


def write_adjudication_files(
    adjudication: Adjudication,
    output_dir: str | Path,
    force: bool = False,
    audit: AuditRun | None = None,
    folder_name: str = ADJUDICATION_DIR,
) -> AdjudicationFiles:
    """
    Writes adjudicated.csv, gold.csv if no item is undecided, and audit.csv
    into output_dir/adjudication (created if missing).

    folder_name: the folder inside output_dir: ADJUDICATION_DIR, or
        TEST_ADJUDICATION_DIR for a test run.

    audit: this run's audit rows (build_audit). MODE_UPDATE appends them to
        audit.csv; the other modes start it afresh. None leaves audit.csv
        alone (for callers that keep no trail).

    Raises AdjudicationFilesExistError, before writing anything, if any of
    the three exists and force is False (an old gold.csv or audit.csv would
    otherwise sit next to a new adjudicated.csv). With force and undecided
    items, an old gold.csv is deleted. Raises OSError if the files can't be
    written.
    """
    folder = Path(output_dir) / folder_name
    adjudicated_path, gold_path = folder / ADJUDICATED_FILE, folder / GOLD_FILE
    audit_path = folder / AUDIT_FILE
    if not force:
        paths = (adjudicated_path, gold_path, audit_path)
        existing = [str(p) for p in paths if p.exists()]
        if existing:
            raise AdjudicationFilesExistError(
                f"Already exists: {', '.join(existing)} (use force=true to overwrite)"
            )

    folder.mkdir(parents=True, exist_ok=True)
    rows = adjudicated_rows(adjudication)
    _write_csv(adjudicated_path, ADJUDICATED_COLUMNS, rows)
    adjudicated = WrittenFile(adjudicated_path, len(rows), len(rows))

    gold: WrittenFile | None = None
    removed = False
    if adjudication.is_final:
        golds = gold_rows(adjudication)
        _write_csv(gold_path, GOLD_COLUMNS, golds)
        gold = WrittenFile(gold_path, len(golds), len(golds))
    elif gold_path.exists():
        gold_path.unlink()
        removed = True

    if audit is not None:
        append = audit.mode == MODE_UPDATE and audit_path.exists()
        _write_csv(audit_path, AUDIT_COLUMNS, audit.rows, append=append)
    return AdjudicationFiles(
        folder,
        adjudicated,
        gold_path,
        gold,
        removed,
        audit_path if audit is not None else None,
        audit,
    )
