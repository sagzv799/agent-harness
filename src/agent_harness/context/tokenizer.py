import json
import math
from typing import Protocol

from agent_harness.models.schemas import (
    Message,
    ToolDefinition,
)


class TokenEstimator(Protocol):
    def estimate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
    ) -> int: ...


class HeuristicTokenEstimator:
    def __init__(
        self,
        bytes_per_token: float = 3.0,
        message_overhead: int = 8,
        request_overhead: int = 32,
    ) -> None:

        if not math.isfinite(bytes_per_token) or bytes_per_token <= 0:
            raise ValueError("bytes_per_token must be positive")

        if message_overhead < 0 or request_overhead < 0:
            raise ValueError("Overhead cannot be negative")

        self._bytes_per_token = bytes_per_token
        self._message_overhead = message_overhead
        self._request_overhead = request_overhead

    def estimate_text(self, text: str) -> int:

        size = len(text.encode("utf-8"))

        return math.ceil(size / self._bytes_per_token)

    def estimate_message(
        self,
        message: Message,
    ) -> int:

        serialized = message.model_dump_json(
            exclude_none=True,
            exclude_defaults=True,
        )

        return self.estimate_text(serialized) + self._message_overhead

    def estimate_tools(
        self,
        tools: list[ToolDefinition],
    ) -> int:

        if not tools:
            return 0

        serialized = json.dumps(
            [
                {
                    "type": "function",
                    "function": tool.model_dump(mode="json"),
                }
                for tool in tools
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return self.estimate_text(serialized)

    def estimate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
    ) -> int:

        return (
            self._request_overhead
            + sum(self.estimate_message(message) for message in messages)
            + self.estimate_tools(tools)
        )
