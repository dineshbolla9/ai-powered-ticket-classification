"""Per-workspace file layout.

{data_dir}/orgs/{org_id}/{workspace_id}/
    uploads/{dataset_id}{ext}   original files, never modified (read-only on disk)
    models/{model_id}.joblib    model bundles written by the worker (never accepted from users)
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path


class WorkspaceFiles:
    def __init__(self, data_dir: Path, org_id: uuid.UUID, workspace_id: uuid.UUID) -> None:
        self.root = data_dir / "orgs" / str(org_id) / str(workspace_id)
        self.uploads = self.root / "uploads"
        self.models = self.root / "models"

    def _inside(self, base: Path, name: str) -> Path:
        path = (base / name).resolve()
        if base.resolve() not in path.parents:
            raise ValueError("invalid stored file name")
        return path

    def upload_path(self, stored_name: str) -> Path:
        return self._inside(self.uploads, stored_name)

    def model_path(self, artifact_name: str) -> Path:
        return self._inside(self.models, artifact_name)

    def ensure(self) -> None:
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.models.mkdir(parents=True, exist_ok=True)

    def purge(self) -> None:
        if self.root.exists():
            for p in self.root.rglob("*"):
                if p.is_file():
                    p.chmod(0o600)
            shutil.rmtree(self.root)


def org_root(data_dir: Path, org_id: uuid.UUID) -> Path:
    return data_dir / "orgs" / str(org_id)
