import logging
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field, JsonValue

logger = logging.getLogger(__name__)


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    STATE_CHANGED = "state_changed"

    INFERENCE_STARTED = "inference_started"
    INFERENCE_COMPLETED = "inference_completed"

    TOOL_STARTED = "tool_started"
    TOOL_COMPLETED = "tool_completed"
    TOOL_FAILED = "tool_failed"

    RUN_TERMINATED = "run_terminated"
    CONTEXT_PREPARED = "context_prepared"


class ExecutionEvent(BaseModel):
    run_id: str

    sequence: int = Field(ge=1)

    type: EventType

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    data: dict[str, JsonValue] = Field(default_factory=dict)


class EventSink(Protocol):
    def emit(
        self,
        event: ExecutionEvent,
    ) -> None: ...


class LoggingEventSink:
    def emit(
        self,
        event: ExecutionEvent,
    ) -> None:

        logger.info(event.model_dump_json())


class InMemoryEventSink:
    def __init__(self) -> None:
        self.events: list[ExecutionEvent] = []

    def emit(
        self,
        event: ExecutionEvent,
    ) -> None:

        self.events.append(event.model_copy(deep=True))


class RunEventPublisher:
    def __init__(
        self,
        run_id: str,
        sink: EventSink,
    ) -> None:

        self._run_id = run_id
        self._sink = sink
        self._sequence = 0

    def publish(
        self,
        event_type: EventType,
        **data: JsonValue,
    ) -> None:

        self._sequence += 1

        event = ExecutionEvent(
            run_id=self._run_id,
            sequence=self._sequence,
            type=event_type,
            data=data,
        )

        try:
            self._sink.emit(event)

        except Exception:
            logger.exception("Execution event sink failed")
