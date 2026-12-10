import pytest

from daqapi.api.settings import MAX_UPLOAD_ENV, WORKSPACE_ENV, Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Unset both variables, and restore them after."""
    for name in (WORKSPACE_ENV, MAX_UPLOAD_ENV):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)


def test_settings_defaults():
    settings = Settings.from_env()
    assert settings.workspace.name == "daqapi"
    assert settings.max_upload_bytes == 100 * 1024 * 1024


def test_settings_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path))
    monkeypatch.setenv(MAX_UPLOAD_ENV, "2.5")
    settings = Settings.from_env()
    assert settings.workspace == tmp_path
    assert settings.max_upload_bytes == int(2.5 * 1024 * 1024)
