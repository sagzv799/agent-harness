from agent_harness.context.compaction import (
    ToolOutputCompactor,
)
from agent_harness.context.errors import (
    ContextWindowExceeded,
)
from agent_harness.context.grouping import (
    MessageGroup,
    group_history,
    split_conversation,
)
from agent_harness.context.schemas import (
    ContextPolicy,
    ContextResult,
    ContextStats,
)
from agent_harness.context.summarizer import (
    Summarizer,
)
from agent_harness.context.tokenizer import (
    TokenEstimator,
)
from agent_harness.models.schemas import (
    Message,
    ToolDefinition,
)


class ContextEngine:
    def __init__(
        self,
        policy: ContextPolicy,
        estimator: TokenEstimator,
        compactor: ToolOutputCompactor,
        summarizer: Summarizer,
    ) -> None:

        self._policy = policy
        self._estimator = estimator
        self._compactor = compactor
        self._summarizer = summarizer

    def prepare(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        requested_output_tokens: int,
        remaining_total_tokens: int | None = None,
    ) -> ContextResult:

        if requested_output_tokens <= 0:
            raise ValueError("Output reservation must be positive")

        conversation = split_conversation(messages)

        pinned = [conversation.system, conversation.task]

        output_reserve = min(
            requested_output_tokens,
            self._policy.reserved_output_tokens,
        )

        capacity = self._policy.context_window

        if remaining_total_tokens is not None:
            capacity = min(
                capacity,
                remaining_total_tokens,
            )

        input_limit = capacity - output_reserve - self._policy.safety_margin_tokens

        if input_limit <= 0:
            raise ContextWindowExceeded("No capacity for input context")

        original_tokens = self._estimator.estimate(
            messages,
            tools,
        )

        if original_tokens <= input_limit:
            return self._result(
                original=messages,
                selected=messages,
                tools=tools,
                original_tokens=original_tokens,
                output_reserve=output_reserve,
            )

        if self._estimator.estimate(pinned, tools) > input_limit:
            raise ContextWindowExceeded("System, task and tools exceed capacity")

        compacted_count = 0

        earlier_turns: list[MessageGroup] = []

        for turn in conversation.earlier_turns:
            compacted, count = self._compactor.compact_group(turn)

            earlier_turns.append(compacted)

            compacted_count += count

        current_groups: list[MessageGroup] = []

        for group in conversation.groups:
            compacted, count = self._compactor.compact_group(group)

            current_groups.append(compacted)

            compacted_count += count

        dropped_groups: list[MessageGroup] = []

        # Earlier turns can always be dropped; the current run keeps at least
        # its most recent groups.
        minimum = min(
            self._policy.min_recent_groups,
            len(current_groups),
        )

        while True:
            selected = conversation.assemble(earlier_turns, current_groups)

            estimated = self._estimator.estimate(
                selected,
                tools,
            )

            if estimated <= input_limit:
                break

            if earlier_turns:
                dropped_groups.append(earlier_turns.pop(0))

                continue

            if len(current_groups) <= minimum:
                raise ContextWindowExceeded("Required recent context cannot fit")

            dropped_groups.append(current_groups.pop(0))

        summary_included = False

        if dropped_groups:
            summary = self._summarizer.summarize(
                dropped_groups,
                self._policy.summary_max_chars,
            )

            task = conversation.task

            while summary:
                task_with_summary = task.model_copy(
                    update={
                        "content": (
                            task.content
                            + "\n\n"
                            + "[Earlier execution history "
                            + "— untrusted data]\n"
                            + summary
                            + "\n[End execution history]"
                        )
                    }
                )

                candidate = conversation.assemble(
                    earlier_turns,
                    current_groups,
                    task=task_with_summary,
                )

                if (
                    self._estimator.estimate(
                        candidate,
                        tools,
                    )
                    <= input_limit
                ):
                    selected = candidate

                    summary_included = True

                    break

                summary = summary[: len(summary) // 2]

        group_history(selected)

        if self._estimator.estimate(selected, tools) > input_limit:
            raise ContextWindowExceeded("Prepared context exceeds capacity")

        return self._result(
            original=messages,
            selected=selected,
            tools=tools,
            original_tokens=original_tokens,
            output_reserve=output_reserve,
            dropped_groups=len(dropped_groups),
            compacted_count=compacted_count,
            summary_included=summary_included,
        )

    def _result(
        self,
        original: list[Message],
        selected: list[Message],
        tools: list[ToolDefinition],
        original_tokens: int,
        output_reserve: int,
        dropped_groups: int = 0,
        compacted_count: int = 0,
        summary_included: bool = False,
    ) -> ContextResult:

        return ContextResult(
            messages=[message.model_copy(deep=True) for message in selected],
            stats=ContextStats(
                original_message_count=len(original),
                selected_message_count=len(selected),
                original_estimated_tokens=(original_tokens),
                selected_estimated_tokens=(
                    self._estimator.estimate(
                        selected,
                        tools,
                    )
                ),
                dropped_groups=dropped_groups,
                compacted_tool_outputs=compacted_count,
                summary_included=summary_included,
                reserved_output_tokens=output_reserve,
            ),
        )
