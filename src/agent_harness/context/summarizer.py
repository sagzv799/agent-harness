from typing import Protocol

from agent_harness.context.grouping import (
    MessageGroup,
)
from agent_harness.models.schemas import Role


class Summarizer(Protocol):
    def summarize(
        self,
        groups: list[MessageGroup],
        max_chars: int,
    ) -> str: ...


class ExtractiveSummarizer:
    def summarize(
        self,
        groups: list[MessageGroup],
        max_chars: int,
    ) -> str:

        if max_chars <= 0:
            return ""

        entries: list[str] = []

        for group in groups:
            for message in group.messages:
                if message.role == Role.ASSISTANT:
                    for call in message.tool_calls:
                        entries.append(f"Requested {call.name}: {call.arguments}")

                    if message.content.strip():
                        entries.append("Assistant: " + message.content)

                elif message.role == Role.TOOL:
                    entries.append(
                        f"Result from {message.tool_name}: {message.content}"
                    )

                elif message.role == Role.USER:
                    entries.append("User: " + message.content)

        selected: list[str] = []

        remaining = max_chars

        # Prefer the most recent older observations.
        for entry in reversed(entries):
            if remaining <= 1:
                break

            limit = min(
                300,
                remaining - 1,
            )

            excerpt = entry[:limit]

            if len(entry) > limit >= 3:
                excerpt = excerpt[:-3] + "..."

            selected.append(excerpt)

            remaining -= len(excerpt) + 1

        return "\n".join(reversed(selected))
