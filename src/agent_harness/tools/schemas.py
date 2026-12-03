from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from agent_harness.models.schemas import Message, Role


class ToolArguments(BaseModel):
    """Base class for all tool argument schemas."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


class ToolErrorCode(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    EXECUTION_FAILED = "execution_failed"
    INVALID_RESULT = "invalid_result"


class ToolError(BaseModel):
    code: ToolErrorCode
    message: str


class ToolExecutionContext(BaseModel):
    """Trusted execution context supplied by the harness."""

    run_id: str
    user_id: str

    permissions: frozenset[str] = Field(default_factory=frozenset)


class ToolResult(BaseModel):
    call_id: str
    tool_name: str

    success: bool
    output: JsonValue = None
    error: ToolError | None = None

    duration_ms: float = Field(ge=0)

    def to_message(self) -> Message:
        payload = self.model_dump(
            mode="json",
            include={"success", "output", "error"},
            exclude_none=True,
        )

        import json

        return Message(
            role=Role.TOOL,
            content=json.dumps(payload),
            tool_call_id=self.call_id,
            tool_name=self.tool_name,
        )
