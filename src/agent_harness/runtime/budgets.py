import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable

from agent_harness.models.schemas import ToolCall
from agent_harness.runtime.schemas import (
    AgentRun,
    TerminationReason,
)


class BudgetExceeded(RuntimeError):
    def __init__(
        self,
        reason: TerminationReason,
    ) -> None:

        self.reason = reason

        super().__init__(reason.value)


def tool_fingerprint(call: ToolCall) -> str:
    canonical = json.dumps(
        {
            "name": call.name,
            "arguments": call.arguments,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class BudgetController:
    def __init__(
        self,
        run: AgentRun,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:

        self._run = run
        self._clock = clock
        self._started_at = clock()

        self._tool_counts: Counter[str] = Counter()

    @property
    def elapsed_seconds(self) -> float:

        return max(
            0.0,
            self._clock() - self._started_at,
        )

    @property
    def remaining_seconds(self) -> float:

        return max(
            0.0,
            self._run.budget.max_duration_seconds - self.elapsed_seconds,
        )

    @property
    def remaining_tokens(self) -> int:

        return max(
            0,
            self._run.budget.max_total_tokens - self._run.usage.total_tokens,
        )

    def check_time(self) -> None:

        if self.remaining_seconds <= 0:
            raise BudgetExceeded(TerminationReason.TIME_BUDGET_EXCEEDED)

    def before_inference(self) -> None:

        self.check_time()

        if self._run.usage.inference_calls >= self._run.budget.max_iterations:
            raise BudgetExceeded(TerminationReason.MAX_ITERATIONS)

        if self.remaining_tokens <= 0:
            raise BudgetExceeded(TerminationReason.TOKEN_BUDGET_EXCEEDED)

    def after_inference(self) -> None:

        self.check_time()

        if self._run.usage.total_tokens > self._run.budget.max_total_tokens:
            raise BudgetExceeded(TerminationReason.TOKEN_BUDGET_EXCEEDED)

    def before_tool_batch(
        self,
        calls: list[ToolCall],
    ) -> None:

        self.check_time()

        if self._run.usage.tool_calls + len(calls) > self._run.budget.max_tool_calls:
            raise BudgetExceeded(TerminationReason.MAX_TOOL_CALLS)

        if self.remaining_tokens <= 0:
            raise BudgetExceeded(TerminationReason.TOKEN_BUDGET_EXCEEDED)

        projected = self._tool_counts.copy()

        for call in calls:
            fingerprint = tool_fingerprint(call)

            projected[fingerprint] += 1

            if projected[fingerprint] > self._run.budget.max_repeated_tool_calls:
                raise BudgetExceeded(TerminationReason.REPEATED_TOOL_CALL)

    def record_tool_attempt(
        self,
        call: ToolCall,
    ) -> None:

        self.check_time()

        fingerprint = tool_fingerprint(call)

        self._tool_counts[fingerprint] += 1

        self._run.usage.tool_calls += 1

    def record_tool_outcome(
        self,
        success: bool,
    ) -> None:

        usage = self._run.usage

        if success:
            usage.successful_tool_calls += 1
            usage.consecutive_tool_failures = 0

        else:
            usage.failed_tool_calls += 1
            usage.consecutive_tool_failures += 1

    def check_tool_failures(self) -> None:

        if (
            self._run.usage.consecutive_tool_failures
            >= self._run.budget.max_consecutive_tool_failures
        ):
            raise BudgetExceeded(TerminationReason.TOO_MANY_TOOL_FAILURES)
