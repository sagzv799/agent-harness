"""Builds the harness's shared dependencies from settings.

This is the composition root used by both the CLI and the web UI: it creates
the context engine, tool registry, executor, web search backend and HTTP
clients once, and hands out an AgentRuntime per run, each with its own event
sink. Nothing below this module constructs its own dependencies.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx

from agent_harness.config import Settings
from agent_harness.context.artifacts import LocalArtifactStore
from agent_harness.context.compaction import ToolOutputCompactor
from agent_harness.context.engine import ContextEngine
from agent_harness.context.schemas import ContextPolicy
from agent_harness.context.summarizer import ExtractiveSummarizer
from agent_harness.context.tokenizer import HeuristicTokenEstimator
from agent_harness.models.ollama import OllamaProvider
from agent_harness.runtime.agent import AgentRuntime
from agent_harness.runtime.events import EventSink
from agent_harness.tools.calculator import register_calculator_tools
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.inventory import register_inventory_tools
from agent_harness.tools.registry import ToolRegistry
from agent_harness.tools.schemas import ToolExecutionContext
from agent_harness.tools.web_search import (
    WEB_SEARCH_PERMISSION,
    create_backend,
    register_web_search_tools,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Harness:
    """Shared, long-lived dependencies; safe to use from concurrent runs."""

    settings: Settings
    registry: ToolRegistry
    executor: ToolExecutor
    context_engine: ContextEngine
    permissions: frozenset[str]
    model_client: httpx.AsyncClient

    @property
    def model_name(self) -> str:
        return self.settings.model_name

    @property
    def tool_names(self) -> list[str]:
        """Names of the tools the model is offered with these permissions."""

        context = ToolExecutionContext(
            run_id="-",
            user_id="-",
            permissions=self.permissions,
        )

        return [tool.name for tool in self.registry.definitions(context)]

    def runtime(
        self,
        event_sink: EventSink,
        think: bool | None = None,
        max_output_tokens: int | None = None,
    ) -> AgentRuntime:
        """Create a runtime for one run, publishing events to ``event_sink``."""

        provider = OllamaProvider(
            client=self.model_client,
            model=self.settings.model_name,
            think=think,
            context_window=self.settings.context_window,
        )

        return AgentRuntime(
            provider=provider,
            registry=self.registry,
            executor=self.executor,
            event_sink=event_sink,
            context_engine=self.context_engine,
            max_output_tokens_per_inference=(
                max_output_tokens
                if max_output_tokens is not None
                else self.settings.max_output_tokens
            ),
        )


def build_context_engine(settings: Settings) -> ContextEngine:

    policy = ContextPolicy(
        context_window=settings.context_window,
        reserved_output_tokens=settings.context_output_reserve,
        safety_margin_tokens=settings.context_safety_margin,
        max_tool_output_bytes=settings.max_tool_output_bytes,
        min_recent_groups=1,
        summary_max_chars=2000,
    )

    return ContextEngine(
        policy=policy,
        estimator=HeuristicTokenEstimator(),
        compactor=ToolOutputCompactor(
            store=LocalArtifactStore(root=Path(settings.artifact_root)),
            max_output_bytes=policy.max_tool_output_bytes,
        ),
        summarizer=ExtractiveSummarizer(),
    )


@asynccontextmanager
async def open_harness(settings: Settings) -> AsyncIterator[Harness]:
    """Build the harness and close its HTTP clients on exit."""

    registry = ToolRegistry()

    register_calculator_tools(registry)
    register_inventory_tools(registry)

    permissions = {"inventory:read"}

    timeout = httpx.Timeout(
        connect=settings.connect_timeout,
        read=settings.read_timeout,
        write=settings.write_timeout,
        pool=settings.pool_timeout,
    )

    limits = httpx.Limits(
        max_connections=settings.max_connections,
        max_keepalive_connections=min(10, settings.max_connections),
    )

    async with AsyncExitStack() as stack:
        model_client = await stack.enter_async_context(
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

        yield Harness(
            settings=settings,
            registry=registry,
            executor=ToolExecutor(registry),
            context_engine=build_context_engine(settings),
            permissions=frozenset(permissions),
            model_client=model_client,
        )
