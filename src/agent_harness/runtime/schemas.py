from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agent_harness.models.schemas import Message


def utc_now() -> datetime:
    return datetime.now(UTC)


class AgentState(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    INFERENCING = "inferencing"
    EXECUTING_TOOLS = "executing_tools"

    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TerminationReason(StrEnum):
    COMPLETED = "completed"

    MAX_ITERATIONS = "max_iterations"
    MAX_TOOL_CALLS = "max_tool_calls"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    TIME_BUDGET_EXCEEDED = "time_budget_exceeded"

    REPEATED_TOOL_CALL = "repeated_tool_call"
    TOO_MANY_TOOL_FAILURES = "too_many_tool_failures"

    MODEL_ERROR = "model_error"
    INVALID_MODEL_RESPONSE = "invalid_model_response"
    INTERNAL_ERROR = "internal_error"
    CANCELLED = "cancelled"

    CONTEXT_WINDOW_EXCEEDED = "context_window_exceeded"
    INVALID_CONVERSATION = "invalid_conversation"
    ARTIFACT_ERROR = "artifact_error"


TERMINAL_STATES = frozenset(
    {
        AgentState.COMPLETED,
        AgentState.STOPPED,
        AgentState.FAILED,
        AgentState.CANCELLED,
    }
)


ALLOWED_TRANSITIONS = {
    AgentState.CREATED: {
        AgentState.RUNNING,
        AgentState.CANCELLED,
        AgentState.FAILED,
    },
    AgentState.RUNNING: {
        AgentState.INFERENCING,
        AgentState.STOPPED,
        AgentState.FAILED,
        AgentState.CANCELLED,
    },
    AgentState.INFERENCING: {
        AgentState.EXECUTING_TOOLS,
        AgentState.COMPLETED,
        AgentState.STOPPED,
        AgentState.FAILED,
        AgentState.CANCELLED,
    },
    AgentState.EXECUTING_TOOLS: {
        AgentState.RUNNING,
        AgentState.STOPPED,
        AgentState.FAILED,
        AgentState.CANCELLED,
    },
    AgentState.COMPLETED: set(),
    AgentState.STOPPED: set(),
    AgentState.FAILED: set(),
    AgentState.CANCELLED: set(),
}


class ExecutionBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_iterations: int = Field(default=10, ge=1)

    max_tool_calls: int = Field(default=20, ge=1)

    max_total_tokens: int = Field(default=20_000, ge=1)

    max_duration_seconds: float = Field(
        default=180.0,
        gt=0,
        allow_inf_nan=False,
    )

    max_repeated_tool_calls: int = Field(default=3, ge=1)

    max_consecutive_tool_failures: int = Field(default=3, ge=1)


class RunUsage(BaseModel):
    inference_calls: int = 0
    tool_calls: int = 0

    successful_tool_calls: int = 0
    failed_tool_calls: int = 0

    consecutive_tool_failures: int = 0

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class AgentRun(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))

    user_id: str
    task: str

    state: AgentState = AgentState.CREATED

    budget: ExecutionBudget = Field(default_factory=ExecutionBudget)

    usage: RunUsage = Field(default_factory=RunUsage)

    messages: list[Message] = Field(default_factory=list)

    created_at: datetime = Field(default_factory=utc_now)

    finished_at: datetime | None = None

    termination_reason: TerminationReason | None = None

    final_answer: str | None = None

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def transition(self, target: AgentState) -> None:

        allowed = ALLOWED_TRANSITIONS[self.state]

        if target not in allowed:
            raise RuntimeError(f"Invalid transition: {self.state} -> {target}")

        self.state = target


class AgentRunResult(BaseModel):
    run_id: str
    state: AgentState

    termination_reason: TerminationReason

    answer: str | None = None

    usage: RunUsage

    duration_seconds: float = Field(ge=0)
