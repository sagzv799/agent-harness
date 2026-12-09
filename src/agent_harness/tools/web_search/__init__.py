"""web_search tool with pluggable search providers."""

from agent_harness.tools.web_search.base import (
    WEB_SEARCH_PERMISSION,
    SearchResult,
    WebSearchBackend,
    WebSearchConfig,
    WebSearchError,
    clean_text,
    register_web_search_tools,
)
from agent_harness.tools.web_search.brave import (
    BRAVE_SEARCH_URL,
    BraveSearchBackend,
)
from agent_harness.tools.web_search.providers import (
    DISABLED,
    PROVIDERS,
    ProviderOptions,
    create_backend,
)
from agent_harness.tools.web_search.searxng import (
    SEARXNG_DEFAULT_URL,
    SearXNGBackend,
)

__all__ = [
    "BRAVE_SEARCH_URL",
    "DISABLED",
    "PROVIDERS",
    "SEARXNG_DEFAULT_URL",
    "WEB_SEARCH_PERMISSION",
    "BraveSearchBackend",
    "ProviderOptions",
    "SearXNGBackend",
    "SearchResult",
    "WebSearchBackend",
    "WebSearchConfig",
    "WebSearchError",
    "clean_text",
    "create_backend",
    "register_web_search_tools",
]
