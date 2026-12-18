"""In-memory chat conversations for the web UI."""

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from uuid import uuid4

from agent_harness.models.schemas import Message


@dataclass
class Conversation:
    """One chat: the messages of its completed turns, oldest first."""

    id: str
    history: list[Message] = field(default_factory=list)
    busy: bool = False
    turns: int = 0
    created_at: float = field(default_factory=time.time)

    def remember(self, messages: list[Message]) -> None:
        """Replace the history with a completed run's messages.

        ``messages`` is everything after the system prompt. The model's
        thinking is dropped: it can be long, and sending it back on every
        later turn would only use up the context window.
        """

        self.history = [
            message.model_copy(update={"thinking": None}, deep=True)
            for message in messages
        ]
        self.turns += 1


class ConversationStore:
    """Keeps the most recent conversations; the oldest is evicted when full."""

    def __init__(self, max_conversations: int = 50) -> None:

        if max_conversations < 1:
            raise ValueError("max_conversations must be at least 1")

        self._max = max_conversations
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()

    def create(self) -> Conversation:

        while len(self._conversations) >= self._max:
            oldest = next(
                (key for key, value in self._conversations.items() if not value.busy),
                None,
            )

            if oldest is None:
                break

            del self._conversations[oldest]

        conversation = Conversation(id=uuid4().hex)

        self._conversations[conversation.id] = conversation

        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        return self._conversations.get(conversation_id)

    def delete(self, conversation_id: str) -> bool:
        return self._conversations.pop(conversation_id, None) is not None

    def __len__(self) -> int:
        return len(self._conversations)
