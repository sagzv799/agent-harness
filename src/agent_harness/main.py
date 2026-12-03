import argparse
import asyncio

import httpx

from agent_harness.config import Settings
from agent_harness.models.base import ModelProvider
from agent_harness.models.ollama import OllamaProvider
from agent_harness.runtime.tool_demo import ToolCallingDemo
from agent_harness.tools.calculator import (
    register_calculator_tools,
)
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.inventory import (
    register_inventory_tools,
)
from agent_harness.tools.registry import ToolRegistry


async def run(task: str) -> None:

    settings = Settings()

    timeout = httpx.Timeout(
        connect=settings.connect_timeout,
        read=settings.read_timeout,
        write=settings.write_timeout,
        pool=settings.pool_timeout,
    )

    limits = httpx.Limits(
        max_connections=settings.max_connections,
        max_keepalive_connections=min(
            10,
            settings.max_connections,
        ),
    )

    registry = ToolRegistry()

    register_calculator_tools(registry)
    register_inventory_tools(registry)

    executor = ToolExecutor(registry)

    async with httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=timeout,
        limits=limits,
    ) as client:
        provider: ModelProvider = OllamaProvider(
            client=client,
            model=settings.model_name,
        )

        agent = ToolCallingDemo(
            provider=provider,
            registry=registry,
            executor=executor,
        )

        response = await agent.run(
            task=task,
            user_id="local-developer",
            permissions=frozenset(
                {
                    "inventory:read",
                }
            ),
        )

        if response.message.tool_calls:
            print(
                "\nThe model requested additional tools."
                "\nThe demo stops after two inference "
                "requests."
            )

        else:
            print("\nFinal answer:")
            print(response.message.content)


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "task",
        nargs="?",
        default=("Use the multiply tool to calculate 347 times 829."),
    )

    args = parser.parse_args()

    asyncio.run(run(args.task))


if __name__ == "__main__":
    main()
