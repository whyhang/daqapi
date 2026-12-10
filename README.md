# daqapi

An HTTP API for checking the quality of annotated data, built with FastAPI. You upload CSV or JSON annotations, and it:
- measures inter-rater agreement (percent agreement, Fleiss' kappa and per-category kappa);
- finds spammers and other bad actors;
- lists disputed items;
- runs the review that settles them into a final gold list.

| Endpoint | Does |
|---|---|
| `POST /report` | agreement report for an uploaded file |
| `POST /report-dispute` | finds the disputed items and starts a review |
| `GET /reviews/{review_id}/files/to_review.csv` | the sheet the reviewer fills in |
| `PUT /reviews/{review_id}/files/to_review.csv` | uploads the reviewer's decisions |
| `POST /reviews/{review_id}/adjudicate` | applies them: final labels, gold list and audit trail |
| `POST /generate` | synthetic annotation file |

## Setup

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From the project folder:

    uv sync

This creates `.venv/` and installs daqapi with its dependencies (FastAPI, Uvicorn and python-multipart), plus the development tools (pytest, ruff, mypy and httpx2). The versions are pinned in `uv.lock`.

## Running it

    uv run uvicorn daqapi:app                                   # http://127.0.0.1:8000
    uv run uvicorn daqapi:app --host 0.0.0.0 --port 8080        # reachable from other machines

Settings come from environment variables:

    # Linux / macOS
    DAQAPI_WORKSPACE=/var/lib/daqapi uv run uvicorn daqapi:app

    # Windows PowerShell
    $env:DAQAPI_WORKSPACE = "D:\daqapi-workspace"; uv run uvicorn daqapi:app

| Environment variable | Default | Meaning |
|---|---|---|
| `DAQAPI_WORKSPACE` | `daqapi/` in the system temp folder | where review folders are kept (see [Reviews](#reviews)) |
| `DAQAPI_MAX_UPLOAD_MB` | `100` | the largest file accepted; anything bigger gets `413` |

Once it's running, the interactive docs are at `/docs` (Swagger UI) and `/redoc`, and the OpenAPI schema is at `/openapi.json`.

- **Set `DAQAPI_WORKSPACE` on a server.** The default lives in the temp folder, which many systems empty on reboot, so reviews would be lost.
- **There is no authentication.** Keep it on `127.0.0.1`, or put it behind a reverse proxy that handles authentication and TLS.
- **Run one worker process.** Requests for the same review are serialised by a lock that lives in one process. Several workers sharing a workspace could adjudicate the same review at the same time.

To build the app in code, for example with different settings in tests:

    from pathlib import Path
    from daqapi import create_app
    from daqapi.api.settings import Settings

    app = create_app(Settings(workspace=Path("/var/lib/daqapi"), max_upload_bytes=50 * 1024 * 1024))

## Project layout

    src/daqapi/
      __init__.py        app = create_app(), for `uvicorn daqapi:app`
      api/               the web layer
        app.py           create_app(): the FastAPI app and GET /health
        routes/          report.py (POST /report), reviews.py (disputes, review files, adjudication), generate.py
        settings.py      DAQAPI_WORKSPACE and DAQAPI_MAX_UPLOAD_MB
        workspace.py     the review folders, one lock per review
        uploads.py       uploads saved to temporary files, with the size limit
        errors.py        the common error body
      workflows/         each endpoint's logic and JSON: report.py, dispute.py, adjudicate.py
      models.py          Annotation and AnnotationCollection
      io/                CSV / JSON loading and validation
      metrics/           percent agreement, Cohen's kappa, majority vote, Fleiss' kappa
      annotators/        leave-one-out influence, spam check, bad actors
      disputes/          dispute tags, review files, adjudication and audit trail
      synth/             the synthetic data generator
    tests/               one folder per package, api/ for the endpoints; data/ holds the fixtures

## Conventions

- **Uploads** are `multipart/form-data` with the file in the field `file`. A file whose name ends in `.json` (any case) is read as JSON, and anything else as CSV.
- **Options** are query parameters. Booleans default to `false`.
- **Errors** share one body:

      {"detail": {"error": "<code>", "message": "<what went wrong>", ...}}

  A missing file, or a parameter of the wrong type or out of range, gets FastAPI's own `422` body instead: `{"detail": [{"loc": [...], "msg": "...", ...}]}`.

### Annotation files

The file has one row per annotation.
- **Required columns:** `item_id`, `annotator_id` and `is_gold`.
- **Optional columns:**
  - `label`: blank means no label.
  - `gold_label`: required on gold items.
  - `confidence` (0 to 1): used by the `CONFIDENT_DISSENT` tag.
  - `duration_sec`: used by the spam check's speed signal.
  - `annotated_at` and `batch_id`.

JSON files are a list of objects with the same keys. Generate an example with `POST /generate`.

## Endpoints

### `GET /health`

    {"status": "ok", "version": "0.1.0"}

### `POST /report`

This is the agreement report for an uploaded file: items, annotators, percent agreement, the majority vote distribution, Fleiss' kappa and per-category kappa. Each option adds a section.

| Parameter | Type | Default | Adds |
|---|---|---|---|
| `leave_one_out` | bool | `false` | `leave_one_annotator_out`: kappa without each annotator, with outliers flagged by a robust z-score |
| `leave_one_out_ci` | bool | `false` | the same, plus a Bonferroni-adjusted bootstrap CI per annotator (slower) |
| `outlier_threshold` | number > 0 | `3.5` | the score above which an annotator is an outlier |
| `spam_check` | bool | `false` | `spam_check`: a verdict per annotator from agreement, speed, label variety and gold accuracy, with a calibrated confidence |
| `spam_base_rate` | number, 0 < p < 1 | calibration rate | the share of annotators you expect to be spammers; adjusts the confidence |
| `list_bad_actors` | bool | `false` | `bad_actors`: everyone flagged by the spam check or as an outlier, and why |
| `exclude_bad_actors` | bool | `false` | the whole report on the data without the bad actors, plus `bad_actors` |

    curl -X POST "http://127.0.0.1:8000/report?spam_check=true&exclude_bad_actors=true" \
         -F "file=@annotations.csv"

    {
      "items": 150,
      "annotators": 9,
      "labels_provided": 1350,
      "percent_agreement": ...,
      "majority_vote_distribution": {"negative": ..., "neutral": ..., "positive": ...},
      "fleiss_kappa": ...,
      "per_category_kappa": {...},
      "bad_actors": {"excluded": true, "fleiss_kappa_with_bad_actors": 0.1077, "annotators": [...]},
      "spam_check": [...]
    }

A value that can't be computed is `null`: for example, Fleiss' kappa when items have different numbers of ratings.

Errors:

| Status | `error` | When |
|---|---|---|
| 422 | `data_error` | the file doesn't load (bad columns or values); the message names the row |
| 422 | `nothing_left` | `exclude_bad_actors` would remove every annotator with labels; `bad_actors` lists them |
| 413 | `file_too_large` | the file is over the upload limit |

### `POST /generate`

This returns a synthetic annotation file as a download (`Content-Disposition: attachment; filename="annotations.csv"`). Nothing is kept on the server.

| Parameter | Type | Default |
|---|---|---|
| `format` | `csv` or `json` | `csv` |
| `items` / `annotators` | int ≥ 1 | `50` / `3`; every annotator rates every item |
| `labels` | comma-separated, at least 2 distinct | `positive,negative,neutral` |
| `accuracy` | number from 0 to 1 | `0.8`: the chance a normal annotator picks the true label |
| `spammer_share` | number from 0 to 1 | `0.0`: the share of annotators who always pick one label |
| `skip_rate` | number from 0 to 1 | `0.0`: the share of annotations dropped (over 0, Fleiss' kappa is `null`) |
| `seed` | int | `42` |

    curl -X POST "http://127.0.0.1:8000/generate?format=json&items=200&labels=cat,dog,bird&seed=7" -o data.json

Bad labels get `422` with `invalid_labels`.

## Reviews

Settling disputed items takes several steps, so the API keeps one review folder per dispute report in its workspace:

    1. POST /report-dispute                              -> review_id, and three review files
    2. GET  /reviews/{id}/files/to_review.csv            the reviewer fills it in
    3. PUT  /reviews/{id}/files/to_review.csv            upload it back
    4. POST /reviews/{id}/adjudicate                     adjudicated.csv, gold.csv, audit.csv
    5. GET  /reviews/{id}/adjudication/gold.csv          the final gold list
       ... edit, upload, POST /reviews/{id}/adjudicate?update=true, as often as needed

### `POST /report-dispute`

This lists the items whose labels conflict and starts a review. It returns `201 Created`, with a `Location: /reviews/{review_id}` header.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `use_bad_actors` | bool | `false` | leave bad actors' labels out of the votes, and add the `BAD_ACTOR_FLIP` and `BAD_ACTOR_NOISE` tags |
| `weak_majority_cutoff` | fraction (`2/3`) or decimal, above 1/2 and at most 1, taken exactly | `2/3` | the share of the votes below which a majority is weak |
| `outlier_threshold` | number > 0 | `3.5` | with `use_bad_actors`: the outlier bar |

    curl -X POST "http://127.0.0.1:8000/report-dispute?use_bad_actors=true" -F "file=@annotations.csv"

    {
      "review_id": "9eb00dd1de4a4d3085ffa45351bb6e95",
      "items": 150,
      "disputed_items": 63,
      "weak_majority_cutoff": 0.6666666666666666,
      "weak_majority_cutoff_exact": "2/3",
      "used_bad_actors": true,
      "bad_actor_ids": ["biased_clicker", "constant_spammer", "random_clicker_fast"],
      "tag_order": [...],
      "tag_counts": {"GOLD_KEY_CONFLICT": 0, "GOLD_MISMATCH": 1, "TIE": 3, ...},
      "not_assessable": [],
      "disputes": [
        {"item_id": "item_0134", "severity": 2,
         "tags": [{"tag": "GOLD_MISMATCH", "reason": "gold is 'negative' (4 of 9 votes), votes favour 'neutral'"}, ...],
         "votes": {"neutral": 5, "negative": 4}, "all_votes": {...}, "winners": ["neutral"],
         "current_label": "neutral", "gold_labels": ["negative"]},
        ...
      ],
      "files": {
        "agreed":    {"path": "agreed.csv",    "annotations": 1044, "items": 87, "url": "/reviews/9eb0.../files/agreed.csv"},
        "disputed":  {"path": "disputed.csv",  "annotations": 756,  "items": 63, "url": "..."},
        "to_review": {"path": "to_review.csv", "rows": 63, "items": 63, "disputed_items": 63, "too_few_votes_items": 0, "url": "..."}
      }
    }

The tags, from most to least severe:

| # | Tag | Fires when |
|---|---|---|
| 1 | `GOLD_KEY_CONFLICT` | the item's rows disagree on the gold answer |
| 2 | `GOLD_MISMATCH` | a gold item whose gold label is not a winner |
| 3 | `TIE` | two or more labels share the most votes |
| 4 | `BAD_ACTOR_FLIP` | the majority vote with bad actors is not a winner without them |
| 5 | `NO_MAJORITY` | one winner, with half the votes or fewer |
| 6 | `WEAK_MAJORITY` | one winner, with over half the votes but under the cutoff |
| 7 | `CONFIDENT_DISSENT` | on an item with 6+ votes, 2+ annotators chose the same losing label with `confidence` >= 0.8 |
| 8 | `BAD_ACTOR_NOISE` | the votes are unanimous without bad actors, but not with them |

The three review files:

| File | Contents |
|---|---|
| `to_review.csv` | one row per item to review, most severe first, with empty `Decision`, `Reviewer`, `Notes` and `Timestamp` columns for the reviewer. Items with fewer than 2 votes come last, tagged `TOO_FEW_VOTES` |
| `disputed.csv` | the uploaded rows of every item in `to_review.csv`, exactly as uploaded |
| `agreed.csv` | the uploaded rows of every other item |

A bad cutoff gets `422` with `invalid_cutoff`, and a file that doesn't load gets `422` with `data_error`. No review is created in either case.

### Filling in `to_review.csv`

| Column | What the reviewer writes |
|---|---|
| `Decision` | a label from the data, `KEEP` (the `Current Label`) or `DROP` (no final label). Blank is an error unless `allow_undecided=true` |
| `Reviewer` | who decided; required for every decision |
| `Notes` | anything |
| `Timestamp` | when the decision was made, in ISO 8601 (`2026-01-15 14:30`). Blank means the upload time |

### `GET /reviews` and `GET /reviews/{review_id}`

These show what each review holds, with a download URL for every file that exists:

    {
      "review_id": "9eb0...",
      "to_review_edited_at": "2026-12-09T14:55:46+05:30",
      "files": {"to_review.csv": "/reviews/9eb0.../files/to_review.csv", "disputed.csv": "...", "agreed.csv": "..."},
      "adjudication": {"adjudicated.csv": "...", "gold.csv": "...", "audit.csv": "..."},
      "adjudication_test": {}
    }

`GET /reviews` returns `{"reviews": [...]}` with one such entry per review.

### `GET /reviews/{review_id}/files/{name}`

This downloads `to_review.csv`, `disputed.csv` or `agreed.csv` as `text/csv`.

### `PUT /reviews/{review_id}/files/to_review.csv`

This uploads the filled-in `to_review.csv` in the multipart field `file` and replaces the one in the review. It returns the review's summary, as `GET /reviews/{review_id}` does.

    curl -X PUT "http://127.0.0.1:8000/reviews/$ID/files/to_review.csv" -F "file=@to_review.csv"

- **A blank `Timestamp` counts as the upload time.** So uploading again makes every blank row newer for the next `update`. Fill in `Timestamp` to control this.
- **The file is checked when you adjudicate, not when you upload.**
- **A failed upload leaves the earlier file in place**, for example one over the size limit.

### `POST /reviews/{review_id}/adjudicate`

This applies the reviewer's decisions. Agreed items keep their majority vote, and reviewed items get the reviewer's decision. It writes:
- `adjudicated.csv`: one row per item with a final label, and where it came from.
- `audit.csv`: every change to the reviewer's cells, run by run.
- `gold.csv`: the final gold list, written only when no item is undecided.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `allow_undecided` | bool | `false` | a blank `Decision` keeps the `Current Label`; `gold.csv` is then not written |
| `force` | bool | `false` | rebuild the files from scratch; the audit trail restarts |
| `update` | bool | `false` | replace only rows whose `Timestamp` is newer than the earlier run's, and append to the audit trail. Can't be combined with `force` |
| `test` | bool | `false` | a test run: blank cells are simulated as `KEEP` by reviewer `test-run`, `to_review.csv` isn't changed, and everything goes to `adjudication_test/` |

    curl -X POST "http://127.0.0.1:8000/reviews/$ID/adjudicate"
    curl -X POST "http://127.0.0.1:8000/reviews/$ID/adjudicate?update=true"
    curl -X POST "http://127.0.0.1:8000/reviews/$ID/adjudicate?test=true"

    {
      "review_id": "9eb0...",
      "test_run": null,
      "items": 50, "agreed_items": 47, "reviewed_items": 3, "kept": 3, "changed": 0, "dropped": 0, "undecided": 0,
      "tag_counts": {"TIE": {"reviewed": 3, "changed": 0, "dropped": 0}},
      "changed_items": [], "dropped_items": [], "undecided_without_label": [], "against_gold": [],
      "to_review_edited_at": "...", "blank_timestamps": [...],
      "update": null,
      "files": {
        "folder": "adjudication",
        "adjudicated": {"path": "adjudication/adjudicated.csv", "items": 50, "url": "..."},
        "gold":        {"path": "adjudication/gold.csv", "written": true, "items": 50, "removed_old_file": false, "url": "..."},
        "audit":       {"path": "adjudication/audit.csv", "run": 1, "mode": "new", "changed_items": [...], "not_applied": [], "changes": [...], "url": "..."}
      }
    }

With `update=true`, `update` lists the items that were `updated`, `removed` and `added`, and the ones `not_applied` because their `Timestamp` wasn't newer. A `gold.csv` that wasn't written has `"url": null`.

Errors:

| Status | `error` | When |
|---|---|---|
| 422 | `adjudication_error` | the review can't be adjudicated; `problems` lists every problem, each pointing at its row in `to_review.csv` |
| 409 | `adjudication_exists` | the files exist from an earlier run: pass `force=true` or `update=true` |
| 409 | `nothing_to_update` | `update=true`, but there is no earlier run in that folder (test runs and real runs are kept apart) |
| 409 | `missing_audit` | `update=true`, but `audit.csv` is missing: rebuild with `force=true` |
| 422 | `invalid_options` | `force` and `update` together |
| 404 | `review_not_found` | no review with that id |

### `GET /reviews/{review_id}/adjudication/{name}`

This downloads `adjudicated.csv`, `gold.csv` or `audit.csv`. Add `test=true` for the test-run folder. A file that hasn't been written gets `404` with `file_not_found`: for example, `gold.csv` while items are undecided.

### `DELETE /reviews/{review_id}`

This deletes the review folder and everything in it, and returns `204`. Reviews are never deleted automatically.

## Tests and checks

    uv run pytest                 # all tests: the endpoints, and the analysis behind them
    uv run pytest tests/api       # the endpoints only
    uv run ruff check .           # lint
    uv run ruff format --check .  # formatting
    uv run mypy src               # types

The tests use FastAPI's test client, so no server needs to be running.

**Line endings.** The source files use LF line endings and work as they are on Linux, macOS and Windows. The CSV fixtures in `tests/data/` are the exception: they keep CRLF line endings byte for byte, because the tests compare them with what Python's csv module writes, which is CRLF on every system. Don't convert them. If you put the project under git, `.gitattributes` stops git from converting them.

## Limitations

- **Fleiss' and per-category kappa need the same number of ratings on every item**; otherwise they are `null`. Leave-one-out also needs every annotator to have rated every item.
- **Every check measures agreement, not correctness.** An expert who rightly disagrees with a sloppy majority looks like an outlier, and an item everyone gets wrong the same way is not disputed.
- **The spam check's weights and confidence were fitted on simulated annotators**, so treat a flag as a prompt to review someone's work, not as proof.
