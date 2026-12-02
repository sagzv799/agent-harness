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
    name: str
    arguments: dict[str, Any]


class OllamaToolCall(BaseModel):
    function: OllamaFunction


class OllamaMessage(BaseModel):
    role: Literal["assistant"]
    content: str = ""
    tool_calls: list[OllamaToolCall] = Field(default_factory=list)


class OllamaResponse(BaseModel):
    model: str
    message: OllamaMessage
    done: bool

    done_reason: str | None = None

    prompt_eval_count: int | None = Field(default=None, ge=0)
    eval_count: int | None = Field(default=None, ge=0)

    prompt_eval_duration: int | None = Field(default=None, ge=0)
    eval_duration: int | None = Field(default=None, ge=0)
    total_duration: int | None = Field(default=None, ge=0)
    load_duration: int | None = Field(default=None, ge=0)


class OllamaProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        model: str,
    ) -> None:
        self._client = client
        self._model = model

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
            raise ModelTimeoutError("Ollama request timed out") from exc

        except httpx.RequestError as exc:
            raise ModelConnectionError("Ollama communication failed") from exc

        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code

            if status == 429:
                raise ModelRateLimitError("Ollama rate limit exceeded") from exc

            if status >= 500:
                raise ModelUnavailableError(
                    f"Ollama unavailable: HTTP {status}"
                ) from exc

            raise ModelRequestError(f"Ollama rejected request: HTTP {status}") from exc

        try:
            raw = OllamaResponse.model_validate(response.json())

            if not raw.done:
                raise ModelResponseError("Incomplete non-streaming response")

            return self._normalize_response(raw)

        except (ValidationError, ValueError) as exc:
            raise ModelResponseError("Invalid Ollama response") from exc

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

    @staticmethod
    def _serialize_message(
        message: Message,
    ) -> dict[str, Any]:

        result: dict[str, Any] = {
            "role": message.role.value,
            "content": message.content,
        }

        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                }
                for call in message.tool_calls
            ]

        if message.tool_name is not None:
            result["tool_name"] = message.tool_name

        return result

    def _normalize_response(
        self,
        raw: OllamaResponse,
    ) -> ModelResponse:

        usage = None

        if raw.prompt_eval_count is not None and raw.eval_count is not None:
            usage = TokenUsage(
                input_tokens=raw.prompt_eval_count,
                output_tokens=raw.eval_count,
            )

        return ModelResponse(
            provider="ollama",
            model=raw.model,
            message=Message(
                role=Role.ASSISTANT,
                content=raw.message.content,
                tool_calls=[
                    ToolCall(
                        id=str(uuid4()),
                        name=call.function.name,
                        arguments=call.function.arguments,
                    )
                    for call in raw.message.tool_calls
                ],
            ),
            usage=usage,
            metrics=InferenceMetrics(
                prefill_seconds=self._seconds(raw.prompt_eval_duration),
                generation_seconds=self._seconds(raw.eval_duration),
                total_seconds=self._seconds(raw.total_duration),
                load_seconds=self._seconds(raw.load_duration),
            ),
            finish_reason=raw.done_reason,
        )

    @staticmethod
    def _seconds(
        nanoseconds: int | None,
    ) -> float | None:

        if nanoseconds is None:
            return None

        return nanoseconds / 1_000_000_000
