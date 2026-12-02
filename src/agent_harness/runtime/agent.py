from agent_harness.models.base import ModelProvider

from agent_harness.models.schemas import (
    Message,
    ModelRequest,
    ModelResponse,
    Role,
)


class Agent:
    def __init__(
        self,
        provider: ModelProvider,
    ) -> None:
        self._provider = provider

    async def run(
        self,
        task: str,
    ) -> ModelResponse:

        request = ModelRequest(
            messages=[
                Message(
                    role=Role.SYSTEM,
                    content=("You are a helpful software engineering assistant."),
                ),
                Message(
                    role=Role.USER,
                    content=task,
                ),
            ]
        )

        return await self._provider.generate(request)
