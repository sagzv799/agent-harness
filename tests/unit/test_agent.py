from agent_harness.models.base import ModelProvider
from agent_harness.models.schemas import (
    Message,
    ModelRequest,
    ModelResponse,
    Role,
    TokenUsage,
)
from agent_harness.runtime.agent import Agent


class FakeModelProvider:
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    async def generate(
        self,
        request: ModelRequest,
    ) -> ModelResponse:

        self.requests.append(request)

        return ModelResponse(
            provider="fake",
            model="test-model",
            message=Message(
                role=Role.ASSISTANT,
                content="Deterministic test response",
            ),
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
            ),
        )


async def test_agent() -> None:

    fake = FakeModelProvider()

    provider: ModelProvider = fake

    agent = Agent(provider=provider)

    response = await agent.run("Explain Redis")

    assert response.provider == "fake"

    assert response.message.content == "Deterministic test response"

    assert len(fake.requests) == 1

    request = fake.requests[0]

    assert request.messages[0].role == Role.SYSTEM
    assert request.messages[1].role == Role.USER

    assert request.messages[1].content == "Explain Redis"
