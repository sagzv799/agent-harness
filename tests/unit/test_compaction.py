import json
from pathlib import Path

from agent_harness.context.artifacts import (
    LocalArtifactStore,
)
from agent_harness.context.compaction import (
    ToolOutputCompactor,
)
from agent_harness.models.schemas import (
    Message,
    Role,
)


def test_small_output_unchanged(
    tmp_path: Path,
) -> None:

    store = LocalArtifactStore(tmp_path)

    compactor = ToolOutputCompactor(
        store,
        max_output_bytes=512,
    )

    message = Message(
        role=Role.TOOL,
        content="15",
        tool_call_id="call-1",
        tool_name="multiply",
    )

    result, changed = compactor.compact(message)

    assert not changed

    assert result == message

    assert not list(tmp_path.iterdir())


def test_large_output_externalized(
    tmp_path: Path,
) -> None:

    store = LocalArtifactStore(tmp_path)

    compactor = ToolOutputCompactor(
        store,
        max_output_bytes=1024,
    )

    original = "Large log output\n" * 500

    message = Message(
        role=Role.TOOL,
        content=original,
        tool_call_id="call-1",
        tool_name="read_logs",
    )

    result, changed = compactor.compact(message)

    assert changed

    payload = json.loads(result.content)

    assert payload["compacted"] is True

    assert len(result.content.encode("utf-8")) <= 1024

    assert (
        store.read(
            payload["artifact_id"],
            limit=100,
        )
        == original[:100]
    )

    assert message.content == original

    assert result.tool_call_id == "call-1"

    assert result.tool_name == "read_logs"


def test_json_escaping_respects_byte_limit(
    tmp_path: Path,
) -> None:

    compactor = ToolOutputCompactor(
        LocalArtifactStore(tmp_path),
        max_output_bytes=512,
    )

    message = Message(
        role=Role.TOOL,
        content='"\n\\🚀' * 2000,
        tool_call_id="call-1",
        tool_name="read_logs",
    )

    result, changed = compactor.compact(message)

    assert changed

    assert len(result.content.encode("utf-8")) <= 512

    assert json.loads(result.content)["compacted"]


def test_assistant_message_not_compacted(
    tmp_path: Path,
) -> None:

    compactor = ToolOutputCompactor(
        LocalArtifactStore(tmp_path),
        max_output_bytes=512,
    )

    message = Message(
        role=Role.ASSISTANT,
        content="Reasoning output " * 500,
    )

    result, changed = compactor.compact(message)

    assert not changed

    assert result == message
