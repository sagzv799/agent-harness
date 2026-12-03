from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agent_harness.models.schemas import ToolDefinition
from agent_harness.tools.schemas import (
    ToolArguments,
    ToolExecutionContext,
)


@dataclass(frozen=True, slots=True)
class ToolSpec[ArgsT: ToolArguments]:
    name: str
    description: str

    arguments_model: type[ArgsT]

    handler: Callable[
        [ArgsT, ToolExecutionContext],
        Awaitable[object],
    ]

    permission: str | None = None
    timeout_seconds: float = 10.0

    def definition(self) -> ToolDefinition:

        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=(self.arguments_model.model_json_schema()),
        )

    async def invoke(
        self,
        arguments: dict[str, object],
        context: ToolExecutionContext,
    ) -> object:

        validated = self.arguments_model.model_validate(arguments)

        return await self.handler(validated, context)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec[Any]] = {}

    def register(
        self,
        tool: ToolSpec[Any],
    ) -> None:

        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool: {tool.name}")

        if not tool.name.strip():
            raise ValueError("Tool name cannot be empty")

        if tool.timeout_seconds <= 0:
            raise ValueError("Tool timeout must be positive")

        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolSpec[Any] | None:
        return self._tools.get(name)

    def definitions(
        self,
        context: ToolExecutionContext,
    ) -> list[ToolDefinition]:

        return [
            tool.definition()
            for tool in self._tools.values()
            if (tool.permission is None or tool.permission in context.permissions)
        ]
