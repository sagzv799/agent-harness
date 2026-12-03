import pytest

from agent_harness.models.schemas import ToolCall
from agent_harness.runtime.budgets import (
    BudgetController,
    BudgetExceeded,
    tool_fingerprint,
)
from agent_harness.runtime.schemas import (
    AgentRun,
    ExecutionBudget,
    TerminationReason,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_run(
    budget: ExecutionBudget,
) -> AgentRun:

    return AgentRun(
        task="Test task",
        user_id="test-user",
        budget=budget,
    )


def make_call(
    call_id: str = "call-1",
) -> ToolCall:

    return ToolCall(
        id=call_id,
        name="multiply",
        arguments={"a": 3, "b": 5},
    )


def test_iteration_budget() -> None:

    run = make_run(ExecutionBudget(max_iterations=2))

    controller = BudgetController(run)

    run.usage.inference_calls = 2

    with pytest.raises(BudgetExceeded) as exc:
        controller.before_inference()

    assert exc.value.reason == TerminationReason.MAX_ITERATIONS


def test_token_budget() -> None:

    run = make_run(ExecutionBudget(max_total_tokens=100))

    controller = BudgetController(run)

    run.usage.input_tokens = 80
    run.usage.output_tokens = 20

    with pytest.raises(BudgetExceeded) as exc:
        controller.before_inference()

    assert exc.value.reason == TerminationReason.TOKEN_BUDGET_EXCEEDED


def test_time_budget_without_sleep() -> None:

    clock = FakeClock()

    run = make_run(ExecutionBudget(max_duration_seconds=10))

    controller = BudgetController(
        run,
        clock=clock,
    )

    clock.advance(11)

    with pytest.raises(BudgetExceeded) as exc:
        controller.check_time()

    assert exc.value.reason == TerminationReason.TIME_BUDGET_EXCEEDED


def test_tool_batch_budget() -> None:

    run = make_run(ExecutionBudget(max_tool_calls=1))

    controller = BudgetController(run)

    with pytest.raises(BudgetExceeded) as exc:
        controller.before_tool_batch(
            [
                make_call("call-1"),
                make_call("call-2"),
            ]
        )

    assert exc.value.reason == TerminationReason.MAX_TOOL_CALLS

    assert run.usage.tool_calls == 0


def test_fingerprint_ignores_id_and_key_order() -> None:

    first = ToolCall(
        id="first",
        name="multiply",
        arguments={"a": 3, "b": 5},
    )

    second = ToolCall(
        id="second",
        name="multiply",
        arguments={"b": 5, "a": 3},
    )

    assert tool_fingerprint(first) == tool_fingerprint(second)


def test_repeated_tool_call_detection() -> None:

    run = make_run(ExecutionBudget(max_repeated_tool_calls=2))

    controller = BudgetController(run)

    call = make_call()

    for _ in range(2):
        controller.before_tool_batch([call])

        controller.record_tool_attempt(call)

    with pytest.raises(BudgetExceeded) as exc:
        controller.before_tool_batch([call])

    assert exc.value.reason == TerminationReason.REPEATED_TOOL_CALL


def test_success_resets_failure_counter() -> None:

    run = make_run(ExecutionBudget())

    controller = BudgetController(run)

    controller.record_tool_outcome(False)
    controller.record_tool_outcome(False)

    assert run.usage.consecutive_tool_failures == 2

    controller.record_tool_outcome(True)

    assert run.usage.consecutive_tool_failures == 0
