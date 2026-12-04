import pytest

from agent_harness.context.errors import (
    InvalidConversation,
)
from agent_harness.context.grouping import (
    flatten_groups,
    group_history,
)
from agent_harness.models.schemas import (
    Message,
    Role,
    ToolCall,
)


def base_history() -> list[Message]:

    return [
        Message(
            role=Role.SYSTEM,
            content="System instructions",
        ),
        Message(
            role=Role.USER,
            content="Calculate",
        ),
    ]


def assistant_call() -> Message:

    return Message(
        role=Role.ASSISTANT,
        tool_calls=[
            ToolCall(
                id="call-1",
                name="multiply",
                arguments={"a": 3, "b": 5},
            )
        ],
    )


def tool_result(
    call_id: str = "call-1",
    name: str = "multiply",
) -> Message:

    return Message(
        role=Role.TOOL,
        tool_call_id=call_id,
        tool_name=name,
        content="15",
    )


def test_valid_tool_group() -> None:

    history = base_history() + [
        assistant_call(),
        tool_result(),
    ]

    pinned, groups = group_history(history)

    assert len(pinned) == 2

    assert len(groups) == 1

    assert len(groups[0].messages) == 2

    assert pinned + flatten_groups(groups) == history


def test_multiple_calls_in_one_group() -> None:

    assistant = Message(
        role=Role.ASSISTANT,
        tool_calls=[
            ToolCall(
                id="a",
                name="multiply",
                arguments={"a": 2, "b": 3},
            ),
            ToolCall(
                id="b",
                name="multiply",
                arguments={"a": 4, "b": 5},
            ),
        ],
    )

    history = base_history() + [
        assistant,
        tool_result("a"),
        tool_result("b"),
    ]

    _, groups = group_history(history)

    assert len(groups) == 1

    assert len(groups[0].messages) == 3


def test_orphaned_tool_result() -> None:

    with pytest.raises(InvalidConversation):
        group_history(base_history() + [tool_result()])


def test_missing_tool_result() -> None:

    with pytest.raises(InvalidConversation):
        group_history(base_history() + [assistant_call()])


def test_mismatched_tool_call_id() -> None:

    with pytest.raises(InvalidConversation):
        group_history(
            base_history()
            + [
                assistant_call(),
                tool_result("wrong-id"),
            ]
        )


def test_duplicate_tool_result() -> None:

    with pytest.raises(InvalidConversation):
        group_history(
            base_history()
            + [
                assistant_call(),
                tool_result(),
                tool_result(),
            ]
        )


def test_mismatched_tool_name() -> None:

    with pytest.raises(InvalidConversation):
        group_history(
            base_history()
            + [
                assistant_call(),
                tool_result(name="divide"),
            ]
        )


def test_missing_system_message() -> None:

    with pytest.raises(InvalidConversation):
        group_history(
            [
                Message(
                    role=Role.USER,
                    content="Calculate",
                )
            ]
        )
