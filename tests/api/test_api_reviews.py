import csv
import io
import os

import pytest
from api_helpers import SAMPLE_CSV, SPAM_KNOWN_CSV, csv_upload, fill_in, upload

from daqapi.disputes.review_files import write_review_files
from daqapi.io.readers import load_with_rows
from daqapi.workflows.adjudicate import adjudication_to_json, run_adjudication
from daqapi.workflows.dispute import (
    build_dispute_report,
    dispute_report_to_json,
    review_files_to_json,
)

# sample.csv's three disputed items.
DISPUTED = ("item_33", "item_35", "item_7")


def _start(client, path=SAMPLE_CSV, **params) -> dict:
    response = client.post("/report-dispute", params=params, files=upload(path))
    assert response.status_code == 201, response.text
    return response.json()


def _to_review(client, review_id: str) -> str:
    response = client.get(f"/reviews/{review_id}/files/to_review.csv")
    assert response.status_code == 200
    return response.text


def _decide(client, review_id: str, decisions: dict[str, dict[str, str]]) -> None:
    text = fill_in(_to_review(client, review_id), decisions)
    response = client.put(
        f"/reviews/{review_id}/files/to_review.csv", files=csv_upload(text)
    )
    assert response.status_code == 200, response.text


KEEP_ALL = {item: {"Decision": "KEEP", "Reviewer": "ann"} for item in DISPUTED}


def _without_files(output: dict) -> dict:
    return {k: v for k, v in output.items() if k not in ("files", "review_id")}


# --- report-dispute ----------------------------------------------------------


def test_report_dispute_matches_the_library(client, tmp_path):
    output = _start(client, SPAM_KNOWN_CSV, use_bad_actors="true")

    # What the library finds and writes for the same file.
    collection, source = load_with_rows(SPAM_KNOWN_CSV)
    report = build_dispute_report(collection, use_bad_actors=True)
    files = write_review_files(collection, source, report, tmp_path / "lib")
    expected = dispute_report_to_json(report)
    expected["files"] = review_files_to_json(files)

    assert _without_files(output) == _without_files(expected)
    review_id = output["review_id"]
    for key, name in (
        ("agreed", "agreed.csv"),
        ("disputed", "disputed.csv"),
        ("to_review", "to_review.csv"),
    ):
        info = output["files"][key]
        assert info["path"] == name
        assert info["url"] == f"/reviews/{review_id}/files/{name}"
        expected_info = dict(expected["files"][key], path=name, url=info["url"])
        assert info == expected_info
        # The downloads are the files the library writes, byte for byte.
        download = client.get(info["url"])
        assert download.status_code == 200
        assert download.headers["content-type"].startswith("text/csv")
        assert download.content == (tmp_path / "lib" / name).read_bytes()


def test_report_dispute_location_and_summary(client):
    response = client.post("/report-dispute", files=upload(SAMPLE_CSV))
    review_id = response.json()["review_id"]
    assert response.headers["location"] == f"/reviews/{review_id}"

    summary = client.get(f"/reviews/{review_id}").json()
    assert summary["review_id"] == review_id
    assert list(summary["files"]) == ["to_review.csv", "disputed.csv", "agreed.csv"]
    assert summary["adjudication"] == {}
    assert summary["adjudication_test"] == {}
    assert summary["to_review_edited_at"] is not None

    listed = client.get("/reviews").json()["reviews"]
    assert [r["review_id"] for r in listed] == [review_id]


def test_report_dispute_cutoff_is_exact(client):
    assert _start(client)["disputed_items"] == 3
    output = _start(client, weak_majority_cutoff="0.67")
    assert output["disputed_items"] == 27
    assert output["weak_majority_cutoff_exact"] == "67/100"


@pytest.mark.parametrize("value", ["0.5", "1/2", "0", "1.5", "abc", "1/0"])
def test_report_dispute_rejects_bad_cutoffs(client, value):
    response = client.post(
        "/report-dispute",
        params={"weak_majority_cutoff": value},
        files=upload(SAMPLE_CSV),
    )
    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "invalid_cutoff"


def test_report_dispute_data_error_leaves_no_review(client, tmp_path):
    broken = tmp_path / "broken.csv"
    broken.write_text("item_id,annotator_id,is_gold,label\n1,A,true,yes\n")
    response = client.post("/report-dispute", files=upload(broken))
    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "data_error"
    assert client.get("/reviews").json() == {"reviews": []}


# --- adjudicate --------------------------------------------------------------


def test_adjudicate_a_blank_review_lists_every_problem(client):
    review_id = _start(client)["review_id"]
    response = client.post(f"/reviews/{review_id}/adjudicate")
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "adjudication_error"
    assert len(detail["problems"]) == 3
    # The problems name the API's query parameters.
    assert "allow_undecided=true" in detail["problems"][0]
    assert "--" not in "".join(detail["problems"])


def test_adjudicate_full_flow(client):
    review_id = _start(client)["review_id"]
    _decide(
        client,
        review_id,
        {
            "item_33": {"Decision": "keep", "Reviewer": "ann"},
            "item_35": {"Decision": "neutral", "Reviewer": "ann"},
            "item_7": {"Decision": "DROP", "Reviewer": "ann", "Notes": "ambiguous"},
        },
    )

    response = client.post(f"/reviews/{review_id}/adjudicate")
    assert response.status_code == 200, response.text
    output = response.json()
    assert output["review_id"] == review_id
    assert "review_dir" not in output
    assert (output["items"], output["dropped"], output["undecided"]) == (50, 1, 0)
    files = output["files"]
    assert files["folder"] == "adjudication"
    assert files["adjudicated"]["path"] == "adjudication/adjudicated.csv"
    assert files["gold"]["written"] is True
    assert files["audit"]["run"] == 1
    assert files["audit"]["mode"] == "new"

    gold = client.get(files["gold"]["url"])
    assert gold.status_code == 200
    rows = list(csv.DictReader(io.StringIO(gold.text)))
    assert len(rows) == 49
    assert "item_7" not in {row["item_id"] for row in rows}
    assert client.get(files["audit"]["url"]).text.startswith("Run,Run At,Mode,")

    # A second plain run refuses to overwrite.
    again = client.post(f"/reviews/{review_id}/adjudicate")
    assert again.status_code == 409
    assert again.json()["detail"]["error"] == "adjudication_exists"

    # Change item_33 with a newer Timestamp and fold it in.
    _decide(
        client,
        review_id,
        {"item_33": {"Decision": "positive", "Timestamp": "2099-01-01 10:00"}},
    )
    update = client.post(f"/reviews/{review_id}/adjudicate", params={"update": "true"})
    assert update.status_code == 200, update.text
    merged = update.json()
    assert "item_33" in merged["update"]["updated"]
    assert merged["files"]["audit"]["run"] == 2
    assert merged["files"]["audit"]["mode"] == "update"

    # force rebuilds and restarts the trail.
    forced = client.post(f"/reviews/{review_id}/adjudicate", params={"force": "true"})
    assert forced.status_code == 200
    assert forced.json()["files"]["audit"]["run"] == 1

    summary = client.get(f"/reviews/{review_id}").json()
    assert list(summary["adjudication"]) == ["adjudicated.csv", "gold.csv", "audit.csv"]


def test_adjudicate_matches_the_library(client, tmp_path):
    review_id = _start(client)["review_id"]
    _decide(client, review_id, KEEP_ALL)
    api = client.post(f"/reviews/{review_id}/adjudicate").json()

    # The library on the same three files.
    folder = tmp_path / "lib"
    folder.mkdir()
    for name in ("agreed.csv", "disputed.csv", "to_review.csv"):
        content = client.get(f"/reviews/{review_id}/files/{name}").content
        (folder / name).write_bytes(content)
    workspace_file = client.app.state.workspace.review_dir(review_id) / "to_review.csv"
    os.utime(folder / "to_review.csv", ns=(0, workspace_file.stat().st_mtime_ns))
    expected = adjudication_to_json(run_adjudication(folder))

    def comparable(output: dict) -> dict:
        out = {k: v for k, v in output.items() if k not in ("files", "review_id")}
        out.pop("review_dir", None)
        return out

    assert comparable(api) == comparable(expected)
    # The written files hold the same rows (audit.csv differs only in Run At).
    for name in ("adjudicated.csv", "gold.csv"):
        download = client.get(f"/reviews/{review_id}/adjudication/{name}")
        assert download.content == (folder / "adjudication" / name).read_bytes()


def test_adjudicate_allow_undecided(client):
    review_id = _start(client)["review_id"]
    output = client.post(
        f"/reviews/{review_id}/adjudicate", params={"allow_undecided": "true"}
    ).json()
    assert output["undecided"] == 3
    assert output["files"]["gold"] == {
        "path": "adjudication/gold.csv",
        "written": False,
        "items": None,
        "removed_old_file": False,
        "url": None,
    }
    missing = client.get(f"/reviews/{review_id}/adjudication/gold.csv")
    assert missing.status_code == 404
    assert missing.json()["detail"]["error"] == "file_not_found"


def test_adjudicate_test_runs_stay_apart(client):
    review_id = _start(client)["review_id"]
    first = client.post(f"/reviews/{review_id}/adjudicate", params={"test": "true"})
    assert first.status_code == 200
    output = first.json()
    assert output["test_run"]["note"] == "test-run"
    assert output["files"]["folder"] == "adjudication_test"
    assert output["files"]["gold"]["url"].endswith("/gold.csv?test=true")
    assert client.get(output["files"]["gold"]["url"]).status_code == 200

    update = client.post(
        f"/reviews/{review_id}/adjudicate", params={"test": "true", "update": "true"}
    )
    assert update.status_code == 200
    assert update.json()["test_run"]["note"] == "test-run-update"

    # The real folder is untouched, and the real update has nothing to update.
    assert client.get(f"/reviews/{review_id}").json()["adjudication"] == {}
    real_update = client.post(
        f"/reviews/{review_id}/adjudicate", params={"update": "true"}
    )
    assert real_update.status_code == 409
    assert real_update.json()["detail"]["error"] == "nothing_to_update"


def test_adjudicate_update_needs_the_audit(client):
    review_id = _start(client)["review_id"]
    _decide(client, review_id, KEEP_ALL)
    assert client.post(f"/reviews/{review_id}/adjudicate").status_code == 200
    folder = client.app.state.workspace.review_dir(review_id)
    (folder / "adjudication" / "audit.csv").unlink()

    response = client.post(
        f"/reviews/{review_id}/adjudicate", params={"update": "true"}
    )
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["error"] == "missing_audit"
    assert "force=true" in detail["message"]


def test_adjudicate_force_and_update_dont_mix(client):
    review_id = _start(client)["review_id"]
    response = client.post(
        f"/reviews/{review_id}/adjudicate", params={"force": "true", "update": "true"}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "invalid_options"


# --- files, ids and deleting -------------------------------------------------


def test_upload_replaces_to_review(client):
    review_id = _start(client)["review_id"]
    text = fill_in(_to_review(client, review_id), KEEP_ALL)
    response = client.put(
        f"/reviews/{review_id}/files/to_review.csv", files=csv_upload(text)
    )
    assert response.status_code == 200
    assert response.json()["review_id"] == review_id
    assert _to_review(client, review_id) == text


def test_upload_over_the_limit_keeps_the_old_file(make_client):
    limit = SAMPLE_CSV.stat().st_size
    client = make_client(max_upload_bytes=limit)
    review_id = _start(client)["review_id"]
    before = _to_review(client, review_id)
    response = client.put(
        f"/reviews/{review_id}/files/to_review.csv", files=csv_upload("x" * (limit + 1))
    )
    assert response.status_code == 413
    assert _to_review(client, review_id) == before
    folder = client.app.state.workspace.review_dir(review_id)
    assert sorted(p.name for p in folder.iterdir()) == [
        "agreed.csv",
        "disputed.csv",
        "to_review.csv",
    ]


@pytest.mark.parametrize(
    "path",
    [
        "/reviews/0123456789abcdef0123456789abcdef",
        "/reviews/not-an-id",
        "/reviews/..%2F..%2Fetc/files/agreed.csv",
        "/reviews/0123456789abcdef0123456789abcdef/files/agreed.csv",
        "/reviews/0123456789abcdef0123456789abcdef/adjudication/gold.csv",
    ],
)
def test_unknown_reviews_are_not_found(client, path):
    response = client.get(path)
    assert response.status_code == 404


def test_only_known_file_names_are_served(client):
    review_id = _start(client)["review_id"]
    assert client.get(f"/reviews/{review_id}/files/input.csv").status_code == 422
    assert (
        client.get(f"/reviews/{review_id}/adjudication/agreed.csv").status_code == 422
    )


def test_delete_review(client):
    review_id = _start(client)["review_id"]
    assert client.delete(f"/reviews/{review_id}").status_code == 204
    assert client.get(f"/reviews/{review_id}").status_code == 404
    assert client.delete(f"/reviews/{review_id}").status_code == 404
    assert client.get("/reviews").json() == {"reviews": []}
