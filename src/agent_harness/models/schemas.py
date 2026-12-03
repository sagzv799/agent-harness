from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class ToolDefinition(Schema):
    name: str
    description: str
    parameters: dict[str, Any]


class Message(BaseModel):
    role: Role
    content: str = ""
    thinking: str | None = None

    tool_calls: list[ToolCall] = Field(default_factory=list)

    tool_call_id: str | None = None
    tool_name: str | None = None


class ModelRequest(Schema):
    messages: list[Message] = Field(min_length=1)

    tools: list[ToolDefinition] = Field(default_factory=list)

    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    max_tokens: int = Field(
        default=2048,
        gt=0,
    )


class TokenUsage(Schema):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class InferenceMetrics(Schema):
    prefill_seconds: float | None = Field(default=None, ge=0)
    generation_seconds: float | None = Field(default=None, ge=0)
    total_seconds: float | None = Field(default=None, ge=0)
    load_seconds: float | None = Field(default=None, ge=0)


class ModelResponse(Schema):
    provider: str
    model: str
    message: Message
    usage: TokenUsage | None = None
    metrics: InferenceMetrics = Field(default_factory=InferenceMetrics)
    finish_reason: str | None = None
