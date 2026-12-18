import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent_harness.main import _is_loopback
from agent_harness.models.errors import ModelConnectionError
from agent_harness.models.schemas import (
    Message,
    ModelRequest,
    ModelResponse,
    Role,
    TokenUsage,
    ToolCall,
)
from agent_harness.runtime.agent import AgentRuntime
from agent_harness.runtime.events import EventSink, EventType, ExecutionEvent
from agent_harness.server.app import create_app
from agent_harness.server.conversations import ConversationStore
from agent_harness.server.streaming import QueueEventSink, run_with_events
from agent_harness.tools.calculator import register_calculator_tools
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.registry import ToolRegistry

BASE_URL = "http://127.0.0.1"


class ScriptedProvider:
    def __init__(self, responses: list[ModelResponse | Exception]) -> None:
        self._responses = deque(responses)
        self.requests: list[ModelRequest] = []

    def script(self, *responses: ModelResponse | Exception) -> None:
        self._responses.extend(responses)

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request.model_copy(deep=True))

        response = self._responses.popleft()

        if isinstance(response, Exception):
            raise response

        return response


def reply(
    content: str = "",
    calls: list[ToolCall] | None = None,
    thinking: str | None = None,
) -> ModelResponse:
    return ModelResponse(
        provider="fake",
        model="fake-model",
        message=Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=calls or [],
        ),
        usage=TokenUsage(input_tokens=50, output_tokens=10),
        finish_reason="tool_calls" if calls else "stop",
    )


class FakeSource:
    model_name = "fake-model"

    def __init__(self, provider: ScriptedProvider) -> None:
        self.provider = provider
        self.registry = ToolRegistry()
        register_calculator_tools(self.registry)
        self.permissions: frozenset[str] = frozenset()
        self.tool_names = ["multiply", "divide", "percent_change"]
        self.think_values: list[bool | None] = []

    def runtime(
        self,
        event_sink: EventSink,
        think: bool | None = None,
        max_output_tokens: int | None = None,
    ) -> AgentRuntime:
        self.think_values.append(think)

        return AgentRuntime(
            provider=self.provider,
            registry=self.registry,
            executor=ToolExecutor(self.registry),
            event_sink=event_sink,
        )


@pytest.fixture
def provider() -> ScriptedProvider:
    return ScriptedProvider([])


@pytest.fixture
def source(provider: ScriptedProvider) -> FakeSource:
    return FakeSource(provider)


@pytest.fixture
def client(source: FakeSource) -> Iterator[TestClient]:
    @asynccontextmanager
    async def factory() -> AsyncIterator[FakeSource]:
        yield source

    with TestClient(create_app(factory), base_url=BASE_URL) as test_client:
        yield test_client


def new_conversation(client: TestClient) -> str:
    response = client.post("/api/conversations")
    assert response.status_code == 201
    conversation_id: str = response.json()["id"]
    return conversation_id


def send(
    client: TestClient,
    conversation_id: str,
    message: str,
    **extra: Any,
) -> list[tuple[str, Any]]:
    """Send a message and return the server-sent events as (type, data)."""

    response = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"message": message, **extra},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = []

    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))

    return events


def final(events: list[tuple[str, Any]]) -> dict[str, Any]:
    kind, data = events[-1]
    assert kind == "result"
    result: dict[str, Any] = data
    return result


# --- page and info ----------------------------------------------------------------


def test_index_and_static_files_are_served_with_security_headers(
    client: TestClient,
) -> None:

    page = client.get("/")

    assert page.status_code == 200
    assert "<title>agent-harness</title>" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["x-content-type-options"] == "nosniff"

    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_info(client: TestClient) -> None:

    info = client.get("/api/info").json()

    assert info["model"] == "fake-model"
    assert info["tools"] == ["multiply", "divide", "percent_change"]
    assert info["budget"]["max_iterations"] == 10


# --- chatting ---------------------------------------------------------------------


def test_message_streams_events_then_result(
    client: TestClient,
    provider: ScriptedProvider,
    source: FakeSource,
) -> None:

    provider.script(
        reply(calls=[ToolCall(id="c1", name="multiply", arguments={"a": 6, "b": 7})]),
        reply("6 times 7 is 42."),
    )

    conversation_id = new_conversation(client)

    events = send(client, conversation_id, "What is 6 times 7?", think=True)

    types = [data["type"] for kind, data in events if kind == "event"]

    assert types[0] == EventType.STATE_CHANGED
    assert EventType.RUN_STARTED in types
    assert EventType.TOOL_STARTED in types
    assert EventType.TOOL_COMPLETED in types
    assert types[-1] == EventType.RUN_TERMINATED

    result = final(events)

    assert result["result"]["state"] == "completed"
    assert result["result"]["answer"] == "6 times 7 is 42."
    assert result["remembered"] is True

    steps = result["steps"]

    assert steps[0]["tool_calls"][0]["name"] == "multiply"
    assert steps[1] == {
        "role": "tool",
        "content": json.dumps({"success": True, "output": 42}),
        "tool_name": "multiply",
    }
    assert steps[2] == {"role": "assistant", "content": "6 times 7 is 42."}

    assert source.think_values == [True]


def test_follow_up_sees_earlier_turns(
    client: TestClient,
    provider: ScriptedProvider,
) -> None:

    provider.script(
        reply(
            calls=[ToolCall(id="c1", name="multiply", arguments={"a": 6, "b": 7})],
            thinking="I should multiply.",
        ),
        reply("It is 42."),
        reply("Doubled, 84."),
    )

    conversation_id = new_conversation(client)

    send(client, conversation_id, "What is 6 times 7?")
    result = final(send(client, conversation_id, "Double it."))

    assert result["result"]["answer"] == "Doubled, 84."

    sent = provider.requests[-1].messages

    assert [message.role for message in sent] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
        Role.USER,
    ]
    assert sent[1].content == "What is 6 times 7?"
    assert sent[-1].content == "Double it."

    # Thinking from earlier turns isn't sent back to the model.
    assert all(message.thinking is None for message in sent)


def test_conversations_are_separate(
    client: TestClient,
    provider: ScriptedProvider,
) -> None:

    provider.script(reply("First."), reply("Second."))

    send(client, new_conversation(client), "Hello")
    send(client, new_conversation(client), "Hi again")

    assert len(provider.requests[-1].messages) == 2


def test_failed_turn_is_not_remembered(
    client: TestClient,
    provider: ScriptedProvider,
) -> None:

    provider.script(ModelConnectionError("down"), reply("Back now."))

    conversation_id = new_conversation(client)

    failed = final(send(client, conversation_id, "Are you there?"))

    assert failed["result"]["state"] == "failed"
    assert failed["result"]["termination_reason"] == "model_error"
    assert failed["remembered"] is False

    send(client, conversation_id, "Try again")

    sent = provider.requests[-1].messages

    assert [message.content for message in sent][1:] == ["Try again"]


def test_unexpected_error_is_reported_without_details(
    client: TestClient,
    source: FakeSource,
) -> None:

    def broken(*args: object, **kwargs: object) -> AgentRuntime:
        raise RuntimeError("secret internals")

    source.runtime = broken  # type: ignore[method-assign]

    events = send(client, new_conversation(client), "Hello")

    assert events == [("error", {"message": "The run failed unexpectedly"})]


# --- errors and conversation management -------------------------------------------


def test_unknown_conversation(client: TestClient) -> None:

    response = client.post(
        "/api/conversations/nope/messages",
        json={"message": "Hello"},
    )

    assert response.status_code == 404


@pytest.mark.parametrize("message", ["", "   ", "x" * 8001])
def test_invalid_messages_are_rejected(client: TestClient, message: str) -> None:

    response = client.post(
        f"/api/conversations/{new_conversation(client)}/messages",
        json={"message": message},
    )

    assert response.status_code == 422


def test_busy_conversation_rejects_a_second_message(client: TestClient) -> None:

    conversation_id = new_conversation(client)

    store: ConversationStore = client.app.state.conversations  # type: ignore[attr-defined]
    conversation = store.get(conversation_id)
    assert conversation is not None
    conversation.busy = True

    response = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"message": "Hello"},
    )

    assert response.status_code == 409
    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 409


def test_delete_conversation(client: TestClient) -> None:

    conversation_id = new_conversation(client)

    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 204
    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 404


# --- protection from other sites --------------------------------------------------


def test_other_host_names_are_rejected(client: TestClient) -> None:

    response = client.get("/api/info", headers={"host": "attacker.example"})

    assert response.status_code == 400


def test_cross_origin_posts_are_rejected(client: TestClient) -> None:

    blocked = client.post(
        "/api/conversations",
        headers={"origin": "https://attacker.example"},
    )

    assert blocked.status_code == 403

    allowed = client.post(
        "/api/conversations",
        headers={"origin": "http://127.0.0.1:8000"},
    )

    assert allowed.status_code == 201


# --- building blocks --------------------------------------------------------------


async def test_run_with_events_cancels_work_when_consumer_stops() -> None:

    sink = QueueEventSink()
    cancelled = asyncio.Event()

    async def work() -> str:
        sink.emit(ExecutionEvent(run_id="r", sequence=1, type=EventType.RUN_STARTED))

        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

        return "never"

    stream = run_with_events(work(), sink)

    first = await anext(stream)

    assert isinstance(first, ExecutionEvent)

    await stream.aclose()  # type: ignore[attr-defined]

    assert cancelled.is_set()


async def test_run_with_events_yields_result_last() -> None:

    sink = QueueEventSink()

    async def work() -> str:
        for number in (1, 2):
            sink.emit(
                ExecutionEvent(run_id="r", sequence=number, type=EventType.RUN_STARTED)
            )
            await asyncio.sleep(0)

        return "done"

    items = [item async for item in run_with_events(work(), sink)]

    assert [getattr(item, "sequence", item) for item in items] == [1, 2, "done"]


def test_store_evicts_oldest_idle_conversation() -> None:

    store = ConversationStore(max_conversations=2)

    first = store.create()
    first.busy = True
    second = store.create()
    third = store.create()

    assert store.get(first.id) is first
    assert store.get(second.id) is None
    assert store.get(third.id) is third


@pytest.mark.parametrize(
    "host, expected",
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("0.0.0.0", False),
        ("192.168.1.20", False),
        ("example.com", False),
    ],
)
def test_is_loopback(host: str, expected: bool) -> None:
    assert _is_loopback(host) is expected
