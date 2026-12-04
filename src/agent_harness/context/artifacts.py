import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from agent_harness.context.errors import (
    ArtifactError,
)


class ArtifactRef(BaseModel):
    artifact_id: str
    size_bytes: int = Field(ge=0)
    media_type: str = "text/plain; charset=utf-8"


class ArtifactStore(Protocol):
    def put(self, content: str) -> ArtifactRef: ...

    def read(
        self,
        artifact_id: str,
        offset: int = 0,
        limit: int = 4096,
    ) -> str: ...


class LocalArtifactStore:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._root.mkdir(
            parents=True,
            exist_ok=True,
            mode=0o700,
        )

    def _path(self, artifact_id: str) -> Path:

        if not re.fullmatch(
            r"[a-f0-9]{64}",
            artifact_id,
        ):
            raise ArtifactError("Invalid artifact identifier")

        return self._root / artifact_id

    def put(self, content: str) -> ArtifactRef:

        data = content.encode("utf-8")

        artifact_id = hashlib.sha256(data).hexdigest()

        path = self._path(artifact_id)

        if not path.exists():
            temporary_path: Path | None = None

            try:
                with tempfile.NamedTemporaryFile(
                    dir=self._root,
                    delete=False,
                ) as file:
                    temporary_path = Path(file.name)

                    file.write(data)

                os.replace(
                    temporary_path,
                    path,
                )

            except OSError as exc:
                raise ArtifactError("Could not store artifact") from exc

            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

        return ArtifactRef(
            artifact_id=artifact_id,
            size_bytes=len(data),
        )

    def read(
        self,
        artifact_id: str,
        offset: int = 0,
        limit: int = 4096,
    ) -> str:

        if offset < 0 or not 1 <= limit <= 8192:
            raise ArtifactError("Invalid artifact read range")

        path = self._path(artifact_id)

        try:
            with path.open("rb") as file:
                file.seek(offset)

                data = file.read(limit)

        except OSError as exc:
            raise ArtifactError("Artifact unavailable") from exc

        return data.decode(
            "utf-8",
            errors="replace",
        )
