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


@dataclass(frozen=True)
class Conversation:
    """A run's messages, split for context selection.

    ``earlier_turns`` are previous turns of a multi-turn conversation, each a
    user message with every assistant and tool message that followed it. They
    are dropped whole, oldest first. ``task`` is the current user message,
    which is always kept, and ``groups`` are the current run's messages after
    it, grouped as in group_history().
    """

    system: Message
    earlier_turns: list[MessageGroup]
    task: Message
    groups: list[MessageGroup]

    def assemble(
        self,
        earlier_turns: list[MessageGroup],
        groups: list[MessageGroup],
        task: Message | None = None,
    ) -> list[Message]:
        """Rebuild an ordered message list from a selection of turns and groups."""

        return [
            self.system,
            *flatten_groups(earlier_turns),
            task if task is not None else self.task,
            *flatten_groups(groups),
        ]


def split_conversation(
    messages: list[Message],
) -> Conversation:
    """Validate a run's messages and split them into turns.

    The current task is the last user message: within a run, only assistant
    and tool messages are added after it.
    """

    pinned, groups = group_history(messages)

    task_index = max(
        index for index, message in enumerate(messages) if message.role == Role.USER
    )

    if task_index == 1:
        return Conversation(
            system=pinned[0],
            earlier_turns=[],
            task=pinned[1],
            groups=groups,
        )

    turns: list[list[Message]] = []

    for message in messages[1:task_index]:
        if message.role == Role.USER:
            turns.append([message])
        else:
            turns[-1].append(message)

    _, current_groups = group_history([messages[0], *messages[task_index:]])

    return Conversation(
        system=messages[0],
        earlier_turns=[MessageGroup(tuple(turn)) for turn in turns],
        task=messages[task_index],
        groups=current_groups,
    )
