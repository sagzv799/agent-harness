"""Registry of web search providers, chosen by HARNESS_WEB_SEARCH_PROVIDER.

To add a provider: implement WebSearchBackend in a new module, write a
factory below, and add it to PROVIDERS. Nothing else needs to change.
"""

from collections.abc import Callable
from dataclasses import dataclass

import httpx

from agent_harness.tools.web_search.base import (
    WebSearchBackend,
    WebSearchConfig,
)
from agent_harness.tools.web_search.brave import (
    BRAVE_SEARCH_URL,
    BraveSearchBackend,
)
from agent_harness.tools.web_search.searxng import (
    SEARXNG_DEFAULT_URL,
    SearXNGBackend,
)

DISABLED = "none"


@dataclass(frozen=True)
class ProviderOptions:
    """Everything a provider factory may need, taken from settings."""

    config: WebSearchConfig
    url: str | None = None
    api_key: str | None = None


BackendFactory = Callable[[httpx.AsyncClient, ProviderOptions], WebSearchBackend]


def _searxng(client: httpx.AsyncClient, options: ProviderOptions) -> WebSearchBackend:
    return SearXNGBackend(
        client=client,
        url=options.url or SEARXNG_DEFAULT_URL,
        config=options.config,
    )


def _brave(client: httpx.AsyncClient, options: ProviderOptions) -> WebSearchBackend:
    if not options.api_key:
        raise ValueError(
            "The brave web search provider needs HARNESS_WEB_SEARCH_API_KEY"
        )

    return BraveSearchBackend(
        client=client,
        api_key=options.api_key,
        url=options.url or BRAVE_SEARCH_URL,
        config=options.config,
    )


PROVIDERS: dict[str, BackendFactory] = {
    "searxng": _searxng,
    "brave": _brave,
}


def create_backend(
    provider: str,
    client: httpx.AsyncClient,
    options: ProviderOptions,
) -> WebSearchBackend:
    """Build the backend for a provider name from PROVIDERS."""

    factory = PROVIDERS.get(provider)

    if factory is None:
        raise ValueError(f"Unknown web search provider: {provider}")

    return factory(client, options)
