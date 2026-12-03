import asyncio

import pytest

from agent_harness.models.schemas import (
    Role,
    ToolCall,
)
from agent_harness.tools.calculator import (
    register_calculator_tools,
)
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.inventory import (
    register_inventory_tools,
)
from agent_harness.tools.registry import (
    ToolRegistry,
    ToolSpec,
)
from agent_harness.tools.schemas import (
    ToolArguments,
    ToolErrorCode,
    ToolExecutionContext,
)


@pytest.fixture
def registry() -> ToolRegistry:

    registry = ToolRegistry()

    register_calculator_tools(registry)
    register_inventory_tools(registry)

    return registry


@pytest.fixture
def context() -> ToolExecutionContext:

    return ToolExecutionContext(
        run_id="test-run",
        user_id="test-user",
        permissions=frozenset(
            {
                "inventory:read",
            }
        ),
    )


async def test_successful_execution(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    executor = ToolExecutor(registry)

    call = ToolCall(
        id="call-001",
        name="multiply",
        arguments={"a": 347, "b": 829},
    )

    result = await executor.execute(call, context)

    assert result.success
    assert result.output == 287663
    assert result.call_id == "call-001"
    assert result.error is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"a": "347", "b": 829},
        {"a": 347},
        {"a": 347, "b": 829, "extra": True},
        {"a": True, "b": 829},
        {"a": 10**12, "b": 829},
    ],
)
async def test_invalid_arguments(
    registry: ToolRegistry,
    context: ToolExecutionContext,
    arguments: dict[str, object],
) -> None:

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="call-002",
            name="multiply",
            arguments=arguments,
        ),
        context,
    )

    assert not result.success
    assert result.error is not None

    assert result.error.code == ToolErrorCode.INVALID_ARGUMENTS


async def test_unknown_tool(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="call-003",
            name="nonexistent_tool",
            arguments={},
        ),
        context,
    )

    assert not result.success
    assert result.error is not None

    assert result.error.code == ToolErrorCode.UNKNOWN_TOOL


async def test_permission_denied(
    registry: ToolRegistry,
) -> None:

    executor = ToolExecutor(registry)

    context = ToolExecutionContext(
        run_id="test-run",
        user_id="unauthorized-user",
    )

    result = await executor.execute(
        ToolCall(
            id="call-004",
            name="get_inventory",
            arguments={"sku": "LAPTOP-001"},
        ),
        context,
    )

    assert not result.success
    assert result.error is not None

    assert result.error.code == ToolErrorCode.PERMISSION_DENIED


async def test_execution_failure(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="call-005",
            name="divide",
            arguments={
                "numerator": 10.0,
                "denominator": 0.0,
            },
        ),
        context,
    )

    assert not result.success
    assert result.error is not None

    assert result.error.code == ToolErrorCode.EXECUTION_FAILED


async def test_timeout(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    class SlowArguments(ToolArguments):
        pass

    async def slow_handler(
        args: SlowArguments,
        context: ToolExecutionContext,
    ) -> str:

        await asyncio.sleep(10)
        return "finished"

    registry.register(
        ToolSpec(
            name="slow_tool",
            description="Simulate a slow operation",
            arguments_model=SlowArguments,
            handler=slow_handler,
            timeout_seconds=0.01,
        )
    )

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="call-006",
            name="slow_tool",
            arguments={},
        ),
        context,
    )

    assert not result.success
    assert result.error is not None

    assert result.error.code == ToolErrorCode.TIMEOUT


async def test_result_correlation(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="unique-call-id",
            name="multiply",
            arguments={"a": 3, "b": 5},
        ),
        context,
    )

    message = result.to_message()

    assert message.role == Role.TOOL
    assert message.tool_name == "multiply"

    assert message.tool_call_id == "unique-call-id"


async def test_oversized_result(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    class EmptyArguments(ToolArguments):
        pass

    async def large_handler(
        args: EmptyArguments,
        context: ToolExecutionContext,
    ) -> str:

        return "x" * 1000

    registry.register(
        ToolSpec(
            name="large_tool",
            description="Returns a large result",
            arguments_model=EmptyArguments,
            handler=large_handler,
        )
    )

    executor = ToolExecutor(
        registry,
        max_result_bytes=100,
    )

    result = await executor.execute(
        ToolCall(
            id="large-call",
            name="large_tool",
            arguments={},
        ),
        context,
    )

    assert not result.success
    assert result.error is not None

    assert result.error.code == ToolErrorCode.INVALID_RESULT


async def test_cancellation_propagates(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    class EmptyArguments(ToolArguments):
        pass

    started = asyncio.Event()

    async def waiting_handler(
        args: EmptyArguments,
        context: ToolExecutionContext,
    ) -> str:

        started.set()

        await asyncio.sleep(60)

        return "finished"

    registry.register(
        ToolSpec(
            name="waiting_tool",
            description="Wait for cancellation",
            arguments_model=EmptyArguments,
            handler=waiting_handler,
            timeout_seconds=120,
        )
    )

    executor = ToolExecutor(registry)

    task = asyncio.create_task(
        executor.execute(
            ToolCall(
                id="cancel-call",
                name="waiting_tool",
                arguments={},
            ),
            context,
        )
    )

    await asyncio.wait_for(
        started.wait(),
        timeout=2,
    )

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize(
    "old_value, new_value, expected",
    [
        (50, 75, 50.0),
        (200, 150, -25.0),
        (-100, -50, 50.0),
        (10, 10, 0.0),
    ],
)
async def test_percent_change(
    registry: ToolRegistry,
    context: ToolExecutionContext,
    old_value: float,
    new_value: float,
    expected: float,
) -> None:

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="pc-1",
            name="percent_change",
            arguments={"old_value": old_value, "new_value": new_value},
        ),
        context,
    )

    assert result.success is True
    assert result.output == expected


async def test_percent_change_zero_old_value(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="pc-2",
            name="percent_change",
            arguments={"old_value": 0, "new_value": 10},
        ),
        context,
    )

    assert result.success is False
    assert result.error is not None
    assert result.error.code == ToolErrorCode.EXECUTION_FAILED


async def test_percent_change_rejects_strings(
    registry: ToolRegistry,
    context: ToolExecutionContext,
) -> None:

    executor = ToolExecutor(registry)

    result = await executor.execute(
        ToolCall(
            id="pc-3",
            name="percent_change",
            arguments={"old_value": "50", "new_value": 75},
        ),
        context,
    )

    assert result.success is False
    assert result.error is not None
    assert result.error.code == ToolErrorCode.INVALID_ARGUMENTS
