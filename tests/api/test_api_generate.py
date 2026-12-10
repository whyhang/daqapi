import json

import pytest
from api_helpers import SAMPLE_CSV

from daqapi.synth.generator import generate_synthetic_data


def test_generate_defaults_recreate_the_sample_file(client):
    response = client.post("/generate")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert (
        response.headers["content-disposition"]
        == 'attachment; filename="annotations.csv"'
    )
    assert response.content == SAMPLE_CSV.read_bytes()


def test_generate_json_matches_the_library(client, tmp_path):
    params = {
        "format": "json",
        "items": 20,
        "annotators": 4,
        "labels": "cat, dog,bird",
        "accuracy": 0.7,
        "spammer_share": 0.25,
        "skip_rate": 0.1,
        "seed": 7,
    }
    response = client.post("/generate", params=params)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"

    expected = tmp_path / "expected.json"
    generate_synthetic_data(
        num_items=20,
        num_annotators=4,
        labels=["cat", "dog", "bird"],
        accuracy=0.7,
        spammer_share=0.25,
        skip_rate=0.1,
        seed=7,
        output_json=expected,
    )
    assert response.content == expected.read_bytes()
    assert {row["label"] for row in json.loads(response.content)} <= {
        "cat",
        "dog",
        "bird",
    }


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"labels": "a,a"}, "invalid_labels"),
        ({"labels": "a"}, "invalid_labels"),
        ({"labels": "a,,b"}, "invalid_labels"),
        ({"items": 0}, None),
        ({"annotators": -1}, None),
        ({"accuracy": 1.5}, None),
        ({"format": "xml"}, None),
    ],
)
def test_generate_rejects_bad_parameters(client, params, error):
    response = client.post("/generate", params=params)
    assert response.status_code == 422
    if error is not None:
        assert response.json()["detail"]["error"] == error
