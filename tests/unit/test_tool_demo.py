import json

from agent_harness.models.schemas import (
    Message,
    ModelRequest,
    ModelResponse,
    Role,
    ToolCall,
)
from agent_harness.runtime.tool_demo import (
    ToolCallingDemo,
)
from agent_harness.tools.calculator import (
    register_calculator_tools,
)
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.registry import ToolRegistry


class ScriptedModelProvider:
    def __init__(self) -> None:

        self.requests: list[ModelRequest] = []

    async def generate(
        self,
        request: ModelRequest,
    ) -> ModelResponse:

        self.requests.append(request.model_copy(deep=True))

        if len(self.requests) == 1:
            return ModelResponse(
                provider="fake",
                model="scripted-model",
                message=Message(
                    role=Role.ASSISTANT,
                    tool_calls=[
                        ToolCall(
                            id="multiply-call",
                            name="multiply",
                            arguments={
                                "a": 347,
                                "b": 829,
                            },
                        )
                    ],
                ),
            )

        return ModelResponse(
            provider="fake",
            model="scripted-model",
            message=Message(
                role=Role.ASSISTANT,
                content="The answer is 287663.",
            ),
        )


async def test_complete_tool_interaction() -> None:

    provider = ScriptedModelProvider()

    registry = ToolRegistry()

    register_calculator_tools(registry)

    executor = ToolExecutor(registry)

    agent = ToolCallingDemo(
        provider=provider,
        registry=registry,
        executor=executor,
    )

    response = await agent.run(
        task="Calculate 347 times 829",
        user_id="test-user",
        permissions=frozenset(),
    )

    assert len(provider.requests) == 2

    assert response.message.content == "The answer is 287663."

    second_request = provider.requests[1]

    assistant_message = second_request.messages[-2]
    tool_message = second_request.messages[-1]

    assert assistant_message.role == Role.ASSISTANT

    assert assistant_message.tool_calls[0].id == "multiply-call"

    assert tool_message.role == Role.TOOL

    assert tool_message.tool_call_id == "multiply-call"

    payload = json.loads(tool_message.content)

    assert payload["success"] is True
    assert payload["output"] == 287663
