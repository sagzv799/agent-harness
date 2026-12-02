from typing import Protocol

from agent_harness.models.schemas import ModelRequest, ModelResponse


class ModelProvider(Protocol):
    async def generate(
        self,
        request: ModelRequest,
    ) -> ModelResponse: ...
