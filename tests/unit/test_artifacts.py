from pathlib import Path

import pytest

from agent_harness.context.artifacts import (
    LocalArtifactStore,
)
from agent_harness.context.errors import (
    ArtifactError,
)


def test_artifact_round_trip(
    tmp_path: Path,
) -> None:

    store = LocalArtifactStore(tmp_path)

    ref = store.put("Hello artifact")

    assert store.read(ref.artifact_id) == "Hello artifact"

    assert ref.size_bytes == 14


def test_identical_content_is_deduplicated(
    tmp_path: Path,
) -> None:

    store = LocalArtifactStore(tmp_path)

    first = store.put("Same content")

    second = store.put("Same content")

    assert first.artifact_id == second.artifact_id

    assert len(list(tmp_path.iterdir())) == 1


def test_partial_artifact_read(
    tmp_path: Path,
) -> None:

    store = LocalArtifactStore(tmp_path)

    ref = store.put("ABCDEFGHIJ")

    result = store.read(
        ref.artifact_id,
        offset=2,
        limit=4,
    )

    assert result == "CDEF"


def test_path_traversal_rejected(
    tmp_path: Path,
) -> None:

    store = LocalArtifactStore(tmp_path)

    with pytest.raises(ArtifactError):
        store.read("../../etc/passwd")


def test_missing_artifact(
    tmp_path: Path,
) -> None:

    store = LocalArtifactStore(tmp_path)

    with pytest.raises(ArtifactError):
        store.read("a" * 64)


@pytest.mark.parametrize(
    "offset,limit",
    [(-1, 100), (0, 0), (0, 9000)],
)
def test_invalid_read_range(
    tmp_path: Path,
    offset: int,
    limit: int,
) -> None:

    store = LocalArtifactStore(tmp_path)

    ref = store.put("Test")

    with pytest.raises(ArtifactError):
        store.read(
            ref.artifact_id,
            offset=offset,
            limit=limit,
        )
