"""Local web UI: a chat page plus a small JSON/SSE API around AgentRuntime."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent_harness.models.schemas import Message, Role
from agent_harness.runtime.agent import AgentRuntime
from agent_harness.runtime.events import EventSink, ExecutionEvent
from agent_harness.runtime.schemas import AgentRunResult, AgentState, ExecutionBudget
from agent_harness.server.conversations import Conversation, ConversationStore
from agent_harness.server.streaming import QueueEventSink, run_with_events, sse

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]", "::1")

UI_USER_ID = "local-ui"

# Only same-origin scripts and requests: model output and search results are
# rendered as text, and this stops any injected markup from running.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)


class RuntimeSource(Protocol):
    """What the UI needs from the harness (bootstrap.Harness provides it)."""

    @property
    def permissions(self) -> frozenset[str]: ...

    @property
    def tool_names(self) -> list[str]: ...

    @property
    def model_name(self) -> str: ...

    def runtime(
        self,
        event_sink: EventSink,
        think: bool | None = None,
        max_output_tokens: int | None = None,
    ) -> AgentRuntime: ...


SourceFactory = Callable[[], AbstractAsyncContextManager[RuntimeSource]]


class SendMessage(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    think: bool = False


def _step(message: Message) -> dict[str, Any]:
    """The parts of a run message the page shows as a step."""

    return message.model_dump(
        mode="json",
        include={"role", "content", "thinking", "tool_calls", "tool_name"},
        exclude_defaults=True,
    )


def create_app(
    source_factory: SourceFactory,
    budget: ExecutionBudget | None = None,
    allowed_hosts: tuple[str, ...] = LOCAL_HOSTS,
    max_conversations: int = 50,
) -> FastAPI:
    """Build the web UI app. The harness is opened on startup, closed on exit."""

    run_budget = budget if budget is not None else ExecutionBudget()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with source_factory() as source:
            app.state.source = source
            app.state.conversations = ConversationStore(max_conversations)

            yield

    app = FastAPI(
        title="agent-harness",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    # Reject requests addressed to any other host name (DNS rebinding).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.middleware("http")
    async def same_origin_only(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Block other websites open in the browser from driving the agent."""

        origin = request.headers.get("origin")

        if request.method not in ("GET", "HEAD") and origin is not None:
            host = origin.split("://", 1)[-1].rsplit(":", 1)[0]

            if host not in allowed_hosts:
                return Response("Cross-origin requests are not allowed", 403)

        response = await call_next(request)

        response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"

        return response

    def source_of(request: Request) -> RuntimeSource:
        source: RuntimeSource = request.app.state.source
        return source

    def store_of(request: Request) -> ConversationStore:
        store: ConversationStore = request.app.state.conversations
        return store

    def conversation_of(request: Request, conversation_id: str) -> Conversation:
        conversation = store_of(request).get(conversation_id)

        if conversation is None:
            raise HTTPException(404, "Conversation not found")

        return conversation

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/api/info")
    async def info(request: Request) -> dict[str, Any]:
        source = source_of(request)

        return {
            "model": source.model_name,
            "tools": source.tool_names,
            "budget": run_budget.model_dump(),
        }

    @app.post("/api/conversations", status_code=201)
    async def create_conversation(request: Request) -> dict[str, str]:
        return {"id": store_of(request).create().id}

    @app.delete("/api/conversations/{conversation_id}", status_code=204)
    async def delete_conversation(request: Request, conversation_id: str) -> Response:
        conversation = conversation_of(request, conversation_id)

        if conversation.busy:
            raise HTTPException(409, "A message is still being answered")

        store_of(request).delete(conversation_id)

        return Response(status_code=204)

    @app.post("/api/conversations/{conversation_id}/messages")
    async def send_message(
        request: Request,
        conversation_id: str,
        body: SendMessage,
    ) -> StreamingResponse:
        conversation = conversation_of(request, conversation_id)

        if conversation.busy:
            raise HTTPException(409, "A message is still being answered")

        if not body.message.strip():
            raise HTTPException(422, "Message cannot be empty")

        source = source_of(request)

        async def stream() -> AsyncIterator[str]:
            if conversation.busy:
                yield sse("error", {"message": "A message is still being answered"})
                return

            conversation.busy = True

            try:
                sink = QueueEventSink()
                runtime = source.runtime(event_sink=sink, think=body.think)

                run = runtime.create_run(
                    task=body.message,
                    user_id=UI_USER_ID,
                    budget=run_budget,
                    history=conversation.history,
                )

                first_new = len(conversation.history) + 1

                outcome: AgentRunResult | None = None

                async for item in run_with_events(
                    runtime.execute(run, permissions=source.permissions),
                    sink,
                ):
                    if isinstance(item, ExecutionEvent):
                        yield sse("event", item.model_dump(mode="json"))
                    else:
                        outcome = item

                assert outcome is not None

                remembered = outcome.state == AgentState.COMPLETED

                if remembered:
                    conversation.remember(run.messages[1:])

                steps = [
                    _step(message)
                    for message in run.messages[first_new + 1 :]
                    if message.role in (Role.ASSISTANT, Role.TOOL)
                ]

                yield sse(
                    "result",
                    {
                        "result": outcome.model_dump(mode="json"),
                        "steps": steps,
                        "remembered": remembered,
                    },
                )

            except Exception:
                logger.exception("Web UI run failed")

                yield sse("error", {"message": "The run failed unexpectedly"})

            finally:
                conversation.busy = False

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app
