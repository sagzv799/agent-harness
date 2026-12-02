import json
import httpx
import pytest

from agent_harness.models.errors import (
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
)

from agent_harness.models.ollama import OllamaProvider

from agent_harness.models.schemas import (
    Message,
    ModelRequest,
    Role,
)


@pytest.fixture
def model_request() -> ModelRequest:
    return ModelRequest(
        messages=[
            Message(
                role=Role.USER,
                content="Hello",
            )
        ]
    )


async def test_successful_inference(
    model_request: ModelRequest,
) -> None:

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:

        assert request.url.path == "/api/chat"

        payload = json.loads(request.content)

        assert payload["model"] == "qwen3:4b"
        assert payload["stream"] is False
        assert payload["messages"][0]["content"] == "Hello"
        assert payload["options"]["num_predict"] == 2048

        return httpx.Response(
            status_code=200,
            json={
                "model": "qwen3:4b",
                "message": {
                    "role": "assistant",
                    "content": "Hello from Ollama",
                },
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 20,
                "eval_count": 10,
                "prompt_eval_duration": 100_000_000,
                "eval_duration": 500_000_000,
                "total_duration": 600_000_000,
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    ) as client:
        provider = OllamaProvider(
            client=client,
            model="qwen3:4b",
        )

        response = await provider.generate(model_request)

    assert response.provider == "ollama"
    assert response.message.content == "Hello from Ollama"

    assert response.usage is not None
    assert response.usage.input_tokens == 20
    assert response.usage.output_tokens == 10
    assert response.usage.total_tokens == 30

    assert response.metrics.prefill_seconds == 0.1
    assert response.metrics.generation_seconds == 0.5


@pytest.mark.parametrize(
    "status, expected_error",
    [
        (429, ModelRateLimitError),
        (503, ModelUnavailableError),
    ],
)
async def test_provider_http_errors(
    model_request: ModelRequest,
    status: int,
    expected_error: type[Exception],
) -> None:

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(status)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    ) as client:
        provider = OllamaProvider(
            client=client,
            model="qwen3:4b",
        )

        with pytest.raises(expected_error):
            await provider.generate(model_request)


async def test_timeout(
    model_request: ModelRequest,
) -> None:

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:

        raise httpx.ReadTimeout(
            "Simulated timeout",
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    ) as client:
        provider = OllamaProvider(
            client=client,
            model="qwen3:4b",
        )

        with pytest.raises(ModelTimeoutError):
            await provider.generate(model_request)


async def test_invalid_response(
    model_request: ModelRequest,
) -> None:

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:

        return httpx.Response(
            200,
            json={"unexpected": "response"},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
    ) as client:
        provider = OllamaProvider(
            client=client,
            model="qwen3:4b",
        )

        with pytest.raises(ModelResponseError):
            await provider.generate(model_request)
