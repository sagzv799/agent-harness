"""Streams a run's execution events to the browser as server-sent events."""

import asyncio
import json
from collections.abc import AsyncIterator, Coroutine
from contextlib import suppress
from typing import Any

from agent_harness.runtime.events import ExecutionEvent


class QueueEventSink:
    """EventSink that hands each event to an asyncio queue."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[ExecutionEvent] = asyncio.Queue()

    def emit(self, event: ExecutionEvent) -> None:
        self.queue.put_nowait(event.model_copy(deep=True))


def sse(event: str, data: object) -> str:
    """Format one server-sent event."""

    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


async def run_with_events[T](
    work: Coroutine[Any, Any, T],
    sink: QueueEventSink,
) -> AsyncIterator[ExecutionEvent | T]:
    """Run ``work`` and yield its events as they arrive, then its result.

    If the consumer stops early (the browser disconnects), the work is
    cancelled, so an abandoned run doesn't keep calling the model.
    """

    task = asyncio.ensure_future(work)

    try:
        while True:
            getter = asyncio.ensure_future(sink.queue.get())

            done, _ = await asyncio.wait(
                {getter, task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if getter in done:
                yield getter.result()

                continue

            getter.cancel()

            with suppress(asyncio.CancelledError):
                await getter

            break

        while not sink.queue.empty():
            yield sink.queue.get_nowait()

        yield task.result()

    finally:
        if not task.done():
            task.cancel()

            with suppress(asyncio.CancelledError):
                await task
