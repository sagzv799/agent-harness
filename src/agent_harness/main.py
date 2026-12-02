import asyncio
import argparse

import httpx

from agent_harness.config import Settings
from agent_harness.models.base import ModelProvider
from agent_harness.models.ollama import OllamaProvider
from agent_harness.runtime.agent import Agent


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
        max_keepalive_connections=min(10, settings.max_connections),
        keepalive_expiry=30.0,
    )

    async with httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=timeout,
        limits=limits,
    ) as client:
        provider: ModelProvider = OllamaProvider(
            client=client,
            model=settings.model_name,
        )

        agent = Agent(provider=provider)

        response = await agent.run(task)

        print(response.message.content)

        print("\n--- Inference metadata ---")
        print(response.model_dump_json(indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Agent Harness")
    parser.add_argument(
        "task",
        nargs="?",
        default="Explain dependency injection.",
    )

    args = parser.parse_args()

    asyncio.run(run(args.task))


if __name__ == "__main__":
    main()
