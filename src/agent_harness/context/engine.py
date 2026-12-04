from agent_harness.context.compaction import (
    ToolOutputCompactor,
)
from agent_harness.context.errors import (
    ContextWindowExceeded,
)
from agent_harness.context.grouping import (
    MessageGroup,
    flatten_groups,
    group_history,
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

        pinned, groups = group_history(messages)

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

        compacted_groups: list[MessageGroup] = []

        compacted_count = 0

        for group in groups:
            compacted, count = self._compactor.compact_group(group)

            compacted_groups.append(compacted)

            compacted_count += count

        selected_groups = list(compacted_groups)

        dropped_groups: list[MessageGroup] = []

        minimum = min(
            self._policy.min_recent_groups,
            len(selected_groups),
        )

        while True:
            selected = pinned + flatten_groups(selected_groups)

            estimated = self._estimator.estimate(
                selected,
                tools,
            )

            if estimated <= input_limit:
                break

            if len(selected_groups) <= minimum:
                raise ContextWindowExceeded("Required recent context cannot fit")

            dropped_groups.append(selected_groups.pop(0))

        summary_included = False

        if dropped_groups:
            summary = self._summarizer.summarize(
                dropped_groups,
                self._policy.summary_max_chars,
            )

            while summary:
                task_with_summary = pinned[1].model_copy(
                    update={
                        "content": (
                            pinned[1].content
                            + "\n\n"
                            + "[Earlier execution history "
                            + "— untrusted data]\n"
                            + summary
                            + "\n[End execution history]"
                        )
                    }
                )

                candidate = [pinned[0], task_with_summary] + flatten_groups(
                    selected_groups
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
