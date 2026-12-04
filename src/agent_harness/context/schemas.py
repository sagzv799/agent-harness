from pydantic import BaseModel, ConfigDict, Field

from agent_harness.models.schemas import Message


class ContextPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    context_window: int = Field(default=8192, ge=512)

    reserved_output_tokens: int = Field(default=2048, gt=0)

    safety_margin_tokens: int = Field(default=256, ge=0)

    min_recent_groups: int = Field(default=1, ge=1)

    max_tool_output_bytes: int = Field(default=4096, ge=512)

    summary_max_chars: int = Field(default=2000, ge=0)


class ContextStats(BaseModel):
    original_message_count: int

    selected_message_count: int

    original_estimated_tokens: int

    selected_estimated_tokens: int

    dropped_groups: int = 0

    compacted_tool_outputs: int = 0

    summary_included: bool = False

    reserved_output_tokens: int


class ContextResult(BaseModel):
    messages: list[Message]

    stats: ContextStats
