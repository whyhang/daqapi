import pytest
from api_helpers import (
    OUTLIERS_CSV,
    SAMPLE_CSV,
    SPAM_KNOWN_CSV,
    library_report,
    upload,
)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_report_matches_the_library(client):
    response = client.post("/report", files=upload(SAMPLE_CSV))
    assert response.status_code == 200
    assert response.json() == library_report(SAMPLE_CSV)


@pytest.mark.parametrize(
    ("path", "params", "options"),
    [
        (OUTLIERS_CSV, {"leave_one_out": "true"}, {"leave_one_out": True}),
        (
            SPAM_KNOWN_CSV,
            {"spam_check": "true", "spam_base_rate": "0.02"},
            {"spam_check": True, "spam_base_rate": 0.02},
        ),
        (
            OUTLIERS_CSV,
            {"exclude_bad_actors": "true", "outlier_threshold": "5"},
            {"exclude_bad_actors": True, "outlier_threshold": 5.0},
        ),
        (
            SPAM_KNOWN_CSV,
            {"list_bad_actors": "true", "leave_one_out": "true"},
            {"list_bad_actors": True, "leave_one_out": True},
        ),
    ],
)
def test_report_options_match_the_library(client, path, params, options):
    response = client.post("/report", params=params, files=upload(path))
    assert response.status_code == 200
    assert response.json() == library_report(path, **options)


def test_report_leave_one_out_ci(client):
    response = client.post(
        "/report", params={"leave_one_out_ci": "true"}, files=upload(OUTLIERS_CSV)
    )
    loo = response.json()["leave_one_annotator_out"]
    assert loo["ci_num_comparisons"] == 10
    assert all(a["delta_ci"] is not None for a in loo["annotators"])


def test_report_reads_json_by_file_name(client, tmp_path):
    json_file = tmp_path / "data.json"
    json_file.write_bytes(client.post("/generate", params={"format": "json"}).content)

    response = client.post("/report", files=upload(json_file, "ANNOTATIONS.JSON"))
    assert response.status_code == 200
    # The same data as sample.csv, so the same report.
    assert response.json() == library_report(SAMPLE_CSV)


def test_report_data_error(client, tmp_path):
    broken = tmp_path / "broken.csv"
    broken.write_text("item_id,annotator_id,is_gold,label\n1,A,true,yes\n")
    response = client.post("/report", files=upload(broken))
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "data_error"
    assert "gold_label is required" in detail["message"]


def test_report_excluding_everyone_is_an_error(client, tmp_path):
    rows = ["item_id,annotator_id,is_gold,label"]
    for i in range(40):
        for annotator, label in (("A", "x"), ("B", "y"), ("C", "z")):
            rows.append(f"i{i},{annotator},false,{label}")
    csv_file = tmp_path / "allbad.csv"
    csv_file.write_text("\n".join(rows) + "\n")

    response = client.post(
        "/report", params={"exclude_bad_actors": "true"}, files=upload(csv_file)
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "nothing_left"
    assert detail["bad_actors"] == ["A", "B", "C"]


@pytest.mark.parametrize(
    "params",
    [
        {"spam_base_rate": "0"},
        {"spam_base_rate": "1"},
        {"outlier_threshold": "0"},
        {"leave_one_out": "maybe"},
    ],
)
def test_report_rejects_bad_parameters(client, params):
    response = client.post("/report", params=params, files=upload(SAMPLE_CSV))
    assert response.status_code == 422


def test_report_needs_a_file(client):
    assert client.post("/report").status_code == 422


def test_report_refuses_files_over_the_limit(make_client):
    response = make_client(max_upload_bytes=100).post(
        "/report", files=upload(SAMPLE_CSV)
    )
    assert response.status_code == 413
    assert response.json()["detail"]["error"] == "file_too_large"
