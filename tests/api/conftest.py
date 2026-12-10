from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from daqapi import create_app
from daqapi.api.settings import Settings


@pytest.fixture
def workspace(tmp_path) -> Path:
    return tmp_path / "workspace"


@pytest.fixture
def make_client(workspace):
    """make_client(max_upload_bytes=...): the API on a fresh workspace."""

    def make(max_upload_bytes: int = 10 * 1024 * 1024) -> TestClient:
        settings = Settings(workspace=workspace, max_upload_bytes=max_upload_bytes)
        return TestClient(create_app(settings))

    return make


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()
