import pytest

from agent_harness.runtime.schemas import (
    AgentRun,
    AgentState,
)


def make_run() -> AgentRun:

    return AgentRun(
        task="Test task",
        user_id="test-user",
    )


def test_valid_execution_lifecycle() -> None:

    run = make_run()

    assert run.state == AgentState.CREATED

    run.transition(AgentState.RUNNING)

    run.transition(AgentState.INFERENCING)

    run.transition(AgentState.EXECUTING_TOOLS)

    run.transition(AgentState.RUNNING)

    run.transition(AgentState.INFERENCING)

    run.transition(AgentState.COMPLETED)

    assert run.is_terminal


def test_invalid_transition() -> None:

    run = make_run()

    with pytest.raises(RuntimeError):
        run.transition(AgentState.COMPLETED)


def test_terminal_state_cannot_restart() -> None:

    run = make_run()

    run.transition(AgentState.RUNNING)

    run.transition(AgentState.INFERENCING)

    run.transition(AgentState.COMPLETED)

    with pytest.raises(RuntimeError):
        run.transition(AgentState.RUNNING)


@pytest.mark.parametrize(
    "state",
    [
        AgentState.COMPLETED,
        AgentState.STOPPED,
        AgentState.FAILED,
        AgentState.CANCELLED,
    ],
)
def test_terminal_states(
    state: AgentState,
) -> None:

    run = make_run()

    run.transition(AgentState.RUNNING)

    run.transition(AgentState.INFERENCING)

    run.transition(state)

    assert run.is_terminal
