from pydantic import BaseModel, ConfigDict, Field

from agent_harness.context.artifacts import (
    ArtifactStore,
)


class ReadArtifactArguments(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
    )

    artifact_id: str = Field(pattern=r"^[a-f0-9]{64}$")

    offset: int = Field(
        default=0,
        ge=0,
    )

    limit: int = Field(
        default=2048,
        ge=1,
        le=2048,
    )


class ArtifactReader:
    def __init__(
        self,
        store: ArtifactStore,
    ) -> None:

        self._store = store

    async def read_artifact(
        self,
        artifact_id: str,
        offset: int = 0,
        limit: int = 2048,
    ) -> str:

        import asyncio

        arguments = ReadArtifactArguments(
            artifact_id=artifact_id,
            offset=offset,
            limit=limit,
        )

        return await asyncio.to_thread(
            self._store.read,
            arguments.artifact_id,
            arguments.offset,
            arguments.limit,
        )
