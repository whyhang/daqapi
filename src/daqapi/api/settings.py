"""API settings, read from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from fastapi import Request

from daqapi.api.workspace import Workspace, default_root

WORKSPACE_ENV = "DAQAPI_WORKSPACE"
MAX_UPLOAD_ENV = "DAQAPI_MAX_UPLOAD_MB"
DEFAULT_MAX_UPLOAD_MB = 100


@dataclass(frozen=True)
class Settings:
    # Folder holding one sub-folder per review (see daqapi.api.workspace).
    workspace: Path
    # Largest accepted upload, in bytes.
    max_upload_bytes: int

    @classmethod
    def from_env(cls) -> "Settings":
        root = os.environ.get(WORKSPACE_ENV)
        megabytes = float(os.environ.get(MAX_UPLOAD_ENV, DEFAULT_MAX_UPLOAD_MB))
        return cls(
            workspace=Path(root) if root else default_root(),
            max_upload_bytes=int(megabytes * 1024 * 1024),
        )


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_workspace(request: Request) -> Workspace:
    workspace: Workspace = request.app.state.workspace
    return workspace
