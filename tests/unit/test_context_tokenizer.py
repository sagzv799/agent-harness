import pytest

from agent_harness.context.tokenizer import (
    HeuristicTokenEstimator,
)
from agent_harness.models.schemas import (
    Message,
    Role,
    ToolDefinition,
)


def test_empty_text() -> None:

    estimator = HeuristicTokenEstimator()

    assert estimator.estimate_text("") == 0


def test_utf8_byte_counting() -> None:

    estimator = HeuristicTokenEstimator(bytes_per_token=3)

    assert estimator.estimate_text("你好") == 2

    assert estimator.estimate_text("hello") == 2


def test_longer_message_costs_more() -> None:

    estimator = HeuristicTokenEstimator()

    short = Message(
        role=Role.USER,
        content="Hello",
    )

    long = Message(
        role=Role.USER,
        content="Hello " * 100,
    )

    assert estimator.estimate_message(long) > estimator.estimate_message(short)


def test_tool_definitions_consume_context() -> None:

    estimator = HeuristicTokenEstimator()

    messages = [
        Message(
            role=Role.USER,
            content="Calculate",
        )
    ]

    tool = ToolDefinition(
        name="multiply",
        description="Multiply two integers",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
    )

    assert estimator.estimate(messages, [tool]) > estimator.estimate(messages, [])


@pytest.mark.parametrize(
    "value",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_estimator_configuration(
    value: float,
) -> None:

    with pytest.raises(ValueError):
        HeuristicTokenEstimator(bytes_per_token=value)
