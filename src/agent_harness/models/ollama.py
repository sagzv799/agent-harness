from typing import Any, Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field, ValidationError

from agent_harness.models.errors import (
    ModelConnectionError,
    ModelRateLimitError,
    ModelRequestError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from agent_harness.models.schemas import (
    InferenceMetrics,
    Message,
    ModelRequest,
    ModelResponse,
    Role,
    TokenUsage,
    ToolCall,
)


class OllamaFunction(BaseModel):
    index: int | None = None
    name: str
    arguments: dict[str, Any]


class OllamaToolCall(BaseModel):
    id: str | None = None
    function: OllamaFunction


class OllamaMessage(BaseModel):
    role: Literal["assistant"]
    content: str = ""
    thinking: str | None = None

    tool_calls: list[OllamaToolCall] = Field(default_factory=list)


class OllamaResponse(BaseModel):
    model: str
    created_at: str | None = None

    message: OllamaMessage

    done: bool
    done_reason: str | None = None

    total_duration: int = 0
    load_duration: int = 0

    prompt_eval_count: int = 0
    prompt_eval_cached_count: int = 0
    prompt_eval_duration: int = 0

    eval_count: int = 0
    eval_duration: int = 0


def _ns_to_seconds(value: int) -> float:
    return value / 1_000_000_000


THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def split_reasoning(
    content: str,
    thinking: str | None,
) -> tuple[str, str | None]:
    """Move reasoning that leaked into the answer over to the thinking field.

    Some reasoning models (qwen3 with thinking off, for example) write their
    reasoning into the answer, ending it with a </think> tag. Everything up to
    the last </think> is reasoning; only the text after it is the answer.
    Content without a closing tag is returned unchanged.
    """

    reasoning, separator, answer = content.rpartition(THINK_CLOSE)

    if not separator:
        return content, thinking

    reasoning = reasoning.strip()

    if reasoning.startswith(THINK_OPEN):
        reasoning = reasoning[len(THINK_OPEN) :].strip()

    parts = [part for part in (thinking, reasoning) if part and part.strip()]

    return answer.strip(), "\n\n".join(parts) if parts else None


class OllamaProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        model: str,
        think: bool | None = None,
        context_window: int | None = None,
    ) -> None:

        self._client = client
        self._model = model
        self._think = think
        self._context_window = context_window

    async def generate(
        self,
        request: ModelRequest,
    ) -> ModelResponse:

        payload = self._build_payload(request)

        try:
            response = await self._client.post(
                "/api/chat",
                json=payload,
            )

            response.raise_for_status()

        except httpx.TimeoutException as exc:
            raise ModelTimeoutError("Ollama inference timed out.") from exc

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code

            if status_code == 429:
                raise ModelRateLimitError("Ollama rate limit exceeded.") from exc

            if status_code >= 500:
                raise ModelUnavailableError(
                    f"Ollama server error: {status_code}"
                ) from exc

            raise ModelRequestError(f"Ollama rejected request: {status_code}") from exc

        except httpx.RequestError as exc:
            raise ModelConnectionError("Could not communicate with Ollama.") from exc

        try:
            raw = OllamaResponse.model_validate(response.json())

        except (ValidationError, ValueError) as exc:
            raise ModelResponseError("Invalid response received from Ollama.") from exc

        if not raw.done:
            raise ModelResponseError("Received an incomplete inference response.")

        return self._normalize_response(raw)

    def _build_payload(
        self,
        request: ModelRequest,
    ) -> dict[str, Any]:

        payload: dict[str, Any] = {
            "model": self._model,
            "stream": False,
            "messages": [
                self._serialize_message(message) for message in request.messages
            ],
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }

        if self._context_window is not None:
            payload["options"]["num_ctx"] = self._context_window

        if self._think is not None:
            payload["think"] = self._think

        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]

        return payload

    def _serialize_message(
        self,
        message: Message,
    ) -> dict[str, Any]:

        result: dict[str, Any] = {
            "role": message.role.value,
            "content": message.content,
        }

        if message.thinking is not None:
            result["thinking"] = message.thinking

        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": call.id,
                    "function": {
                        "index": index,
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }
                for index, call in enumerate(message.tool_calls)
            ]

        if message.role == Role.TOOL and message.tool_name is not None:
            result["tool_name"] = message.tool_name

        return result

    def _normalize_response(
        self,
        raw: OllamaResponse,
    ) -> ModelResponse:

        tool_calls = [
            ToolCall(
                id=call.id or str(uuid4()),
                name=call.function.name,
                arguments=call.function.arguments,
            )
            for call in raw.message.tool_calls
        ]

        content, thinking = split_reasoning(
            raw.message.content,
            raw.message.thinking,
        )

        message = Message(
            role=Role.ASSISTANT,
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
        )

        usage = TokenUsage(
            input_tokens=raw.prompt_eval_count,
            output_tokens=raw.eval_count,
        )

        metrics = InferenceMetrics(
            prefill_seconds=_ns_to_seconds(raw.prompt_eval_duration),
            generation_seconds=_ns_to_seconds(raw.eval_duration),
            total_seconds=_ns_to_seconds(raw.total_duration),
            load_seconds=_ns_to_seconds(raw.load_duration),
        )

        finish_reason = "tool_calls" if tool_calls else raw.done_reason

        return ModelResponse(
            provider="ollama",
            model=raw.model,
            message=message,
            usage=usage,
            metrics=metrics,
            finish_reason=finish_reason,
        )
