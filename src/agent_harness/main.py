import argparse
import asyncio
import logging
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from agent_harness.config import Settings
from agent_harness.context.artifacts import LocalArtifactStore
from agent_harness.context.compaction import ToolOutputCompactor
from agent_harness.context.engine import ContextEngine
from agent_harness.context.schemas import ContextPolicy
from agent_harness.context.summarizer import ExtractiveSummarizer
from agent_harness.context.tokenizer import HeuristicTokenEstimator
from agent_harness.models.base import ModelProvider
from agent_harness.models.ollama import OllamaProvider
from agent_harness.runtime.agent import AgentRuntime
from agent_harness.runtime.events import (
    LoggingEventSink,
)
from agent_harness.runtime.schemas import (
    ExecutionBudget,
)
from agent_harness.tools.calculator import (
    register_calculator_tools,
)
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.inventory import (
    register_inventory_tools,
)
from agent_harness.tools.registry import ToolRegistry
from agent_harness.tools.web_search import (
    WEB_SEARCH_PERMISSION,
    create_backend,
    register_web_search_tools,
)

logger = logging.getLogger(__name__)


async def run(
    task: str,
    think: bool,
    max_iterations: int,
    max_tokens: int,
    max_seconds: float,
    max_output_tokens: int | None = None,
) -> None:

    settings = Settings()

    artifact_store = LocalArtifactStore(root=Path(settings.artifact_root))

    context_policy = ContextPolicy(
        context_window=settings.context_window,
        reserved_output_tokens=(settings.context_output_reserve),
        safety_margin_tokens=(settings.context_safety_margin),
        max_tool_output_bytes=(settings.max_tool_output_bytes),
        min_recent_groups=1,
        summary_max_chars=2000,
    )

    context_engine = ContextEngine(
        policy=context_policy,
        estimator=HeuristicTokenEstimator(),
        compactor=ToolOutputCompactor(
            store=artifact_store,
            max_output_bytes=(context_policy.max_tool_output_bytes),
        ),
        summarizer=ExtractiveSummarizer(),
    )

    registry = ToolRegistry()

    register_calculator_tools(registry)
    register_inventory_tools(registry)

    permissions = {"inventory:read"}

    executor = ToolExecutor(registry)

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

    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(
            httpx.AsyncClient(
                base_url=settings.ollama_base_url,
                timeout=timeout,
                limits=limits,
            )
        )

        if settings.web_search_enabled:
            search_options = settings.web_search_options()

            search_client = await stack.enter_async_context(
                httpx.AsyncClient(timeout=settings.web_search_timeout)
            )

            register_web_search_tools(
                registry,
                create_backend(
                    settings.web_search_provider,
                    search_client,
                    search_options,
                ),
                config=search_options.config,
                timeout_seconds=settings.web_search_timeout,
            )

            permissions.add(WEB_SEARCH_PERMISSION)

            logger.info("Web search enabled: %s", settings.web_search_provider)

        else:
            logger.info("Web search disabled: HARNESS_WEB_SEARCH_PROVIDER=none")

        provider: ModelProvider = OllamaProvider(
            client=client,
            model=settings.model_name,
            think=think,
            context_window=settings.context_window,
        )

        runtime = AgentRuntime(
            provider=provider,
            registry=registry,
            executor=executor,
            event_sink=LoggingEventSink(),
            context_engine=context_engine,
            max_output_tokens_per_inference=(
                max_output_tokens
                if max_output_tokens is not None
                else settings.max_output_tokens
            ),
        )

        budget = ExecutionBudget(
            max_iterations=max_iterations,
            max_tool_calls=20,
            max_total_tokens=max_tokens,
            max_duration_seconds=max_seconds,
            max_repeated_tool_calls=3,
            max_consecutive_tool_failures=3,
        )

        result = await runtime.run(
            task=task,
            user_id="local-developer",
            permissions=frozenset(permissions),
            budget=budget,
        )

        print("\n--- Agent Run Result ---")

        print(result.model_dump_json(indent=2))


def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )

    parser = argparse.ArgumentParser(description="Autonomous agent harness")

    parser.add_argument(
        "task",
        nargs="?",
        default=(
            "Get the inventory of LAPTOP-001 "
            "and MONITOR-001. Multiply the laptop "
            "quantity by 12, then divide by the "
            "monitor quantity. Use tools."
        ),
    )

    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=20_000,
    )

    parser.add_argument(
        "--max-seconds",
        type=float,
        default=180.0,
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Most tokens per model call (default: HARNESS_MAX_OUTPUT_TOKENS)",
    )

    args = parser.parse_args()

    try:
        asyncio.run(
            run(
                task=args.task,
                think=args.think,
                max_iterations=args.max_iterations,
                max_tokens=args.max_tokens,
                max_seconds=args.max_seconds,
                max_output_tokens=args.max_output_tokens,
            )
        )

    except KeyboardInterrupt:
        print("\nAgent execution interrupted.")


if __name__ == "__main__":
    main()
