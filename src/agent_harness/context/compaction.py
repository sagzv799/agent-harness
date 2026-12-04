import json

from agent_harness.context.artifacts import (
    ArtifactStore,
)
from agent_harness.context.grouping import (
    MessageGroup,
)
from agent_harness.models.schemas import (
    Message,
    Role,
)


class ToolOutputCompactor:
    def __init__(
        self,
        store: ArtifactStore,
        max_output_bytes: int = 4096,
    ) -> None:

        if max_output_bytes < 512:
            raise ValueError("Output limit must be at least 512")

        self._store = store
        self._max_output_bytes = max_output_bytes

    def compact(
        self,
        message: Message,
    ) -> tuple[Message, bool]:

        if message.role != Role.TOOL:
            return message, False

        original = message.content

        data = original.encode("utf-8")

        if len(data) <= self._max_output_bytes:
            return message, False

        artifact = self._store.put(original)

        preview_size = min(
            512,
            self._max_output_bytes // 4,
        )

        while True:
            head = data[:preview_size].decode(
                "utf-8",
                errors="ignore",
            )

            tail = (
                data[-preview_size:].decode(
                    "utf-8",
                    errors="ignore",
                )
                if preview_size
                else ""
            )

            compacted = json.dumps(
                {
                    "compacted": True,
                    "artifact_id": artifact.artifact_id,
                    "original_size_bytes": (artifact.size_bytes),
                    "head": head,
                    "tail": tail,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )

            if len(compacted.encode("utf-8")) <= self._max_output_bytes:
                break

            preview_size //= 2

        return (
            message.model_copy(update={"content": compacted}),
            True,
        )

    def compact_group(
        self,
        group: MessageGroup,
    ) -> tuple[MessageGroup, int]:

        messages: list[Message] = []

        count = 0

        for message in group.messages:
            compacted, changed = self.compact(message)

            messages.append(compacted)

            count += int(changed)

        return (
            MessageGroup(tuple(messages)),
            count,
        )
