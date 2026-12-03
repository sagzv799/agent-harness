import asyncio
import json
import logging
import time

from pydantic import JsonValue, TypeAdapter, ValidationError

from agent_harness.models.schemas import ToolCall
from agent_harness.tools.registry import ToolRegistry
from agent_harness.tools.schemas import (
    ToolError,
    ToolErrorCode,
    ToolExecutionContext,
    ToolResult,
)

logger = logging.getLogger(__name__)

JSON_ADAPTER = TypeAdapter(JsonValue)


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        max_result_bytes: int = 64_000,
    ) -> None:

        if max_result_bytes <= 0:
            raise ValueError("max_result_bytes must be positive")

        self._registry = registry
        self._max_result_bytes = max_result_bytes

    async def execute(
        self,
        call: ToolCall,
        context: ToolExecutionContext,
    ) -> ToolResult:

        start = time.perf_counter()

        def failure(
            code: ToolErrorCode,
            message: str,
        ) -> ToolResult:

            return ToolResult(
                call_id=call.id,
                tool_name=call.name,
                success=False,
                error=ToolError(
                    code=code,
                    message=message,
                ),
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        # 1. Resolve tool

        tool = self._registry.get(call.name)

        if tool is None:
            return failure(
                ToolErrorCode.UNKNOWN_TOOL,
                "Requested tool is not registered.",
            )

        # 2. Authorization

        if tool.permission is not None and tool.permission not in context.permissions:
            return failure(
                ToolErrorCode.PERMISSION_DENIED,
                "Permission denied for requested tool.",
            )

        try:
            arguments = tool.arguments_model.model_validate(call.arguments)

        except ValidationError as exc:
            details = [
                {
                    "field": ".".join(str(part) for part in error["loc"]),
                    "type": error["type"],
                }
                for error in exc.errors(
                    include_input=False,
                    include_context=False,
                    include_url=False,
                )
            ]

            return failure(
                ToolErrorCode.INVALID_ARGUMENTS,
                json.dumps(details),
            )

        try:
            async with asyncio.timeout(tool.timeout_seconds):
                output = await tool.handler(
                    arguments,
                    context,
                )

        except TimeoutError:
            return failure(
                ToolErrorCode.TIMEOUT,
                "Tool execution exceeded its timeout.",
            )

        except Exception:
            logger.exception(
                "Tool execution failed",
                extra={
                    "run_id": context.run_id,
                    "tool_name": call.name,
                    "call_id": call.id,
                },
            )

            return failure(
                ToolErrorCode.EXECUTION_FAILED,
                "Tool execution failed.",
            )

        try:
            validated_output = JSON_ADAPTER.validate_python(
                output,
                strict=True,
            )

            serialized = json.dumps(
                validated_output,
                allow_nan=False,
            ).encode("utf-8")

            if len(serialized) > self._max_result_bytes:
                return failure(
                    ToolErrorCode.INVALID_RESULT,
                    "Tool result exceeds the size limit.",
                )

        except (ValidationError, ValueError, TypeError):
            return failure(
                ToolErrorCode.INVALID_RESULT,
                "Tool returned an invalid JSON result.",
            )

        return ToolResult(
            call_id=call.id,
            tool_name=call.name,
            success=True,
            output=validated_output,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
