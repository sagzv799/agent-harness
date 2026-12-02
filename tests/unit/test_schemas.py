import pytest
from pydantic import ValidationError

from agent_harness.models.schemas import (
    Message,
    ModelRequest,
    Role,
    TokenUsage,
)


def test_valid_request() -> None:

    request = ModelRequest(
        messages=[
            Message(
                role=Role.USER,
                content="Hello",
            )
        ]
    )

    assert request.temperature == 0.0
    assert request.max_tokens == 2048


def test_invalid_temperature() -> None:

    with pytest.raises(ValidationError):
        ModelRequest(
            messages=[
                Message(
                    role=Role.USER,
                    content="Hello",
                )
            ],
            temperature=2.0,
        )


def test_empty_messages() -> None:

    with pytest.raises(ValidationError):
        ModelRequest(messages=[])


def test_token_usage() -> None:

    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
    )

    assert usage.total_tokens == 150


def test_independent_tool_lists() -> None:

    first = Message(role=Role.USER)
    second = Message(role=Role.USER)

    assert first.tool_calls is not second.tool_calls
