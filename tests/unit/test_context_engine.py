from pathlib import Path

import pytest

from agent_harness.context.artifacts import (
    LocalArtifactStore,
)
from agent_harness.context.compaction import (
    ToolOutputCompactor,
)
from agent_harness.context.engine import (
    ContextEngine,
)
from agent_harness.context.errors import (
    ContextWindowExceeded,
    InvalidConversation,
)
from agent_harness.context.grouping import (
    group_history,
)
from agent_harness.context.schemas import (
    ContextPolicy,
)
from agent_harness.context.summarizer import (
    ExtractiveSummarizer,
)
from agent_harness.models.schemas import (
    Message,
    Role,
    ToolCall,
    ToolDefinition,
)


class FakeTokenEstimator:
    def estimate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
    ) -> int:

        # Artificial deterministic accounting:
        # one character equals one token.
        return sum(len(message.content) + 10 for message in messages) + len(tools) * 50


def make_engine(
    tmp_path: Path,
    context_window: int = 1000,
    min_recent_groups: int = 1,
    summary_max_chars: int = 100,
    max_tool_output_bytes: int = 512,
) -> ContextEngine:

    return ContextEngine(
        policy=ContextPolicy(
            context_window=context_window,
            reserved_output_tokens=100,
            safety_margin_tokens=50,
            min_recent_groups=min_recent_groups,
            summary_max_chars=summary_max_chars,
            max_tool_output_bytes=(max_tool_output_bytes),
        ),
        estimator=FakeTokenEstimator(),
        compactor=ToolOutputCompactor(
            LocalArtifactStore(tmp_path),
            max_output_bytes=max_tool_output_bytes,
        ),
        summarizer=ExtractiveSummarizer(),
    )


def base_history() -> list[Message]:

    return [
        Message(
            role=Role.SYSTEM,
            content="System instructions",
        ),
        Message(
            role=Role.USER,
            content="Original task",
        ),
    ]


def make_group(
    number: int,
    size: int = 200,
) -> list[Message]:

    call_id = f"call-{number}"

    return [
        Message(
            role=Role.ASSISTANT,
            tool_calls=[
                ToolCall(
                    id=call_id,
                    name="read_logs",
                    arguments={"page": number},
                )
            ],
        ),
        Message(
            role=Role.TOOL,
            content="x" * size,
            tool_call_id=call_id,
            tool_name="read_logs",
        ),
    ]


def test_full_history_preserved_when_it_fits(
    tmp_path: Path,
) -> None:

    engine = make_engine(tmp_path)

    history = base_history() + make_group(1)

    result = engine.prepare(
        history,
        tools=[],
        requested_output_tokens=100,
    )

    assert result.messages == history

    assert result.stats.dropped_groups == 0

    assert not result.stats.summary_included


def test_sliding_window_removes_oldest_groups(
    tmp_path: Path,
) -> None:

    engine = make_engine(
        tmp_path,
        summary_max_chars=0,
    )

    history = base_history()

    for number in range(1, 6):
        history.extend(make_group(number))

    result = engine.prepare(
        history,
        tools=[],
        requested_output_tokens=100,
    )

    assert result.stats.dropped_groups == 2

    assert result.messages[0] == history[0]

    assert result.messages[1] == history[1]

    assert result.messages[-1].tool_call_id == "call-5"

    assert result.stats.selected_estimated_tokens <= 850

    _, groups = group_history(result.messages)

    assert len(groups) == 3


def test_summary_included_when_it_fits(
    tmp_path: Path,
) -> None:

    engine = make_engine(
        tmp_path,
        summary_max_chars=100,
    )

    history = base_history()

    for number in range(1, 6):
        history.extend(make_group(number))

    result = engine.prepare(
        history,
        tools=[],
        requested_output_tokens=100,
    )

    assert result.stats.summary_included

    assert "Earlier execution history" in result.messages[1].content

    assert "Original task" in result.messages[1].content

    assert result.messages[0] == history[0]


def test_original_history_is_not_mutated(
    tmp_path: Path,
) -> None:

    engine = make_engine(tmp_path)

    history = base_history()

    for number in range(1, 6):
        history.extend(make_group(number))

    snapshot = [message.model_dump_json() for message in history]

    result = engine.prepare(
        history,
        tools=[],
        requested_output_tokens=100,
    )

    result.messages[0].content = "Changed"

    assert [message.model_dump_json() for message in history] == snapshot


def test_large_tool_result_compacted(
    tmp_path: Path,
) -> None:

    engine = make_engine(tmp_path)

    history = base_history() + make_group(1, size=10_000)

    result = engine.prepare(
        history,
        tools=[],
        requested_output_tokens=100,
    )

    assert result.stats.compacted_tool_outputs == 1

    assert result.stats.dropped_groups == 0

    assert result.messages[-1].tool_call_id == "call-1"

    assert len(history[-1].content) == 10_000

    group_history(result.messages)


def test_pinned_context_cannot_be_removed(
    tmp_path: Path,
) -> None:

    engine = make_engine(tmp_path)

    history = base_history()

    history[0].content = "x" * 2000

    with pytest.raises(ContextWindowExceeded):
        engine.prepare(
            history,
            tools=[],
            requested_output_tokens=100,
        )


def test_required_recent_group_cannot_be_removed(
    tmp_path: Path,
) -> None:

    engine = make_engine(
        tmp_path,
        context_window=512,
    )

    history = base_history() + make_group(1, size=500)

    with pytest.raises(ContextWindowExceeded):
        engine.prepare(
            history,
            tools=[],
            requested_output_tokens=100,
        )


def test_remaining_run_budget_limits_context(
    tmp_path: Path,
) -> None:

    engine = make_engine(tmp_path)

    history = base_history()

    with pytest.raises(ContextWindowExceeded):
        engine.prepare(
            history,
            tools=[],
            requested_output_tokens=100,
            remaining_total_tokens=150,
        )


def test_invalid_history_rejected(
    tmp_path: Path,
) -> None:

    engine = make_engine(tmp_path)

    history = base_history() + [
        Message(
            role=Role.TOOL,
            content="Orphaned result",
            tool_call_id="unknown",
            tool_name="multiply",
        )
    ]

    with pytest.raises(InvalidConversation):
        engine.prepare(
            history,
            tools=[],
            requested_output_tokens=100,
        )


def test_output_reservation_is_capped(
    tmp_path: Path,
) -> None:

    engine = make_engine(tmp_path)

    result = engine.prepare(
        base_history(),
        tools=[],
        requested_output_tokens=500,
    )

    assert result.stats.reserved_output_tokens == 100


def test_tool_definitions_reduce_capacity(
    tmp_path: Path,
) -> None:

    engine = make_engine(
        tmp_path,
        context_window=512,
    )

    tools = [
        ToolDefinition(
            name=f"tool_{index}",
            description="Test tool",
            parameters={"type": "object"},
        )
        for index in range(10)
    ]

    with pytest.raises(ContextWindowExceeded):
        engine.prepare(
            base_history(),
            tools=tools,
            requested_output_tokens=100,
        )


def test_summary_respects_character_limit() -> None:

    _, groups = group_history(base_history() + make_group(1))

    summarizer = ExtractiveSummarizer()

    summary = summarizer.summarize(
        groups,
        max_chars=40,
    )

    assert len(summary) <= 40

    assert summarizer.summarize(groups, 0) == ""
