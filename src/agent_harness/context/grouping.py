from dataclasses import dataclass

from agent_harness.context.errors import (
    InvalidConversation,
)
from agent_harness.models.schemas import (
    Message,
    Role,
)


@dataclass(frozen=True)
class MessageGroup:
    messages: tuple[Message, ...]


def group_history(
    messages: list[Message],
) -> tuple[list[Message], list[MessageGroup]]:

    if len(messages) < 2:
        raise InvalidConversation("System instructions and task required")

    if messages[0].role != Role.SYSTEM:
        raise InvalidConversation("First message must be system")

    if messages[1].role != Role.USER:
        raise InvalidConversation("Second message must be user")

    pinned = list(messages[:2])

    groups: list[MessageGroup] = []

    index = 2

    while index < len(messages):
        message = messages[index]

        if message.role == Role.TOOL:
            raise InvalidConversation("Orphaned tool result")

        if message.role == Role.SYSTEM:
            raise InvalidConversation("Unexpected system message")

        if message.role != Role.ASSISTANT and message.tool_calls:
            raise InvalidConversation("Only assistant can request tools")

        if message.role != Role.ASSISTANT or not message.tool_calls:
            groups.append(MessageGroup((message,)))

            index += 1

            continue

        expected = {call.id: call.name for call in message.tool_calls}

        if len(expected) != len(message.tool_calls) or any(not key for key in expected):
            raise InvalidConversation("Invalid or duplicate tool call IDs")

        group = [message]

        observed: set[str] = set()

        index += 1

        while index < len(messages) and messages[index].role == Role.TOOL:
            result = messages[index]

            call_id = result.tool_call_id

            if call_id is None or call_id not in expected or call_id in observed:
                raise InvalidConversation("Invalid tool result correlation")

            if result.tool_name != expected[call_id]:
                raise InvalidConversation("Tool result name mismatch")

            observed.add(call_id)

            group.append(result)

            index += 1

        if observed != set(expected):
            raise InvalidConversation("Missing tool execution results")

        groups.append(MessageGroup(tuple(group)))

    return pinned, groups


def flatten_groups(
    groups: list[MessageGroup],
) -> list[Message]:

    return [message for group in groups for message in group.messages]
