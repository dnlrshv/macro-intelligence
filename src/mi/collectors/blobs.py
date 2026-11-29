"""Content-addressed raw blob store under the guarded data root.

Blobs live at ``<MI_DATA_ROOT>/blobs/<sha[:2]>/<sha>``; the ``blobs`` row stores that path
relative to the data root as its ``uri``. The data root is validated when the store is
created, so a missing or unmounted volume stops a run before any request is made.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.core.guard import data_dir
from mi.core.ids import sha256_bytes
from mi.core.settings import Settings
from mi.db.models import Blob


class BlobStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.root: Path = data_dir("blobs", settings=settings)
        self.data_root: Path = self.root.parent

    def path_for(self, sha256: str) -> Path:
        return self.root / sha256[:2] / sha256

    def put(self, session: Session, content: bytes, mime: str | None) -> str:
        """Write ``content`` (once per hash) and register its ``blobs`` row; returns the sha256."""
        sha = sha256_bytes(content)
        path = self.path_for(sha)
        if not path.is_file() or path.stat().st_size != len(content):
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{sha[:8]}.")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        session.execute(
            insert(Blob)
            .values(
                sha256=sha,
                uri=str(path.relative_to(self.data_root)),
                size_bytes=len(content),
                mime=mime,
            )
            .on_conflict_do_nothing(index_elements=["sha256"])
        )
        return sha

    def read(self, sha256: str) -> bytes:
        return self.path_for(sha256).read_bytes()
