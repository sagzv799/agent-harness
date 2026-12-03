import pytest

from agent_harness.tools.calculator import (
    register_calculator_tools,
)
from agent_harness.tools.inventory import (
    register_inventory_tools,
)
from agent_harness.tools.registry import ToolRegistry
from agent_harness.tools.schemas import (
    ToolExecutionContext,
)


def test_register_tools() -> None:

    registry = ToolRegistry()

    register_calculator_tools(registry)

    assert registry.get("multiply") is not None
    assert registry.get("divide") is not None
    assert registry.get("percent_change") is not None


def test_unknown_tool() -> None:

    registry = ToolRegistry()

    assert registry.get("unknown") is None


def test_duplicate_registration() -> None:

    registry = ToolRegistry()

    register_calculator_tools(registry)

    with pytest.raises(ValueError):
        register_calculator_tools(registry)


def test_generated_schema() -> None:

    registry = ToolRegistry()

    register_calculator_tools(registry)

    tool = registry.get("multiply")

    assert tool is not None

    schema = tool.definition().parameters

    assert schema["type"] == "object"

    assert schema["additionalProperties"] is False

    assert set(schema["required"]) == {"a", "b"}

    assert schema["properties"]["a"]["type"] == "integer"


@pytest.mark.parametrize(
    "permissions, expected",
    [
        (
            frozenset(),
            {"multiply", "divide", "percent_change"},
        ),
        (
            frozenset({"inventory:read"}),
            {"multiply", "divide", "percent_change", "get_inventory"},
        ),
    ],
)
def test_permission_filtered_definitions(
    permissions: frozenset[str],
    expected: set[str],
) -> None:

    registry = ToolRegistry()

    register_calculator_tools(registry)
    register_inventory_tools(registry)

    context = ToolExecutionContext(
        run_id="test-run",
        user_id="test-user",
        permissions=permissions,
    )

    definitions = registry.definitions(context)

    assert {tool.name for tool in definitions} == expected
