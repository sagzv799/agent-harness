from collections.abc import Callable

import httpx
import pytest
from pydantic import ValidationError

from agent_harness.config import Settings
from agent_harness.models.schemas import ToolCall
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.registry import ToolRegistry
from agent_harness.tools.schemas import (
    ToolErrorCode,
    ToolExecutionContext,
)
from agent_harness.tools.web_search import (
    BRAVE_SEARCH_URL,
    PROVIDERS,
    SEARXNG_DEFAULT_URL,
    WEB_SEARCH_PERMISSION,
    BraveSearchBackend,
    ProviderOptions,
    SearchResult,
    SearXNGBackend,
    WebSearchConfig,
    WebSearchError,
    clean_text,
    create_backend,
    register_web_search_tools,
)

API_KEY = "test-key"

Handler = Callable[[httpx.Request], httpx.Response]


class FakeBackend:
    def __init__(
        self,
        results: list[SearchResult] | None = None,
        error: Exception | None = None,
    ) -> None:

        self.results = results or []
        self.error = error
        self.calls: list[tuple[str, int]] = []

    async def search(
        self,
        query: str,
        max_results: int,
    ) -> list[SearchResult]:

        self.calls.append((query, max_results))

        if self.error is not None:
            raise self.error

        return self.results


def context(*permissions: str) -> ToolExecutionContext:
    return ToolExecutionContext(
        run_id="run-1",
        user_id="user-1",
        permissions=frozenset(permissions),
    )


def mock_client(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def raising(exc_type: type[httpx.RequestError]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("failed", request=request)

    return handler


def responding(
    status: int,
    text: str | None = None,
    json: object = None,
) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if json is not None:
            return httpx.Response(status, json=json)

        return httpx.Response(status, text=text or "")

    return handler


# --- SearXNG --------------------------------------------------------------------


async def test_searxng_parses_dedupes_and_cleans_results() -> None:

    def handler(request: httpx.Request) -> httpx.Response:

        assert str(request.url).startswith(SEARXNG_DEFAULT_URL + "?")
        assert request.url.params["q"] == "python release"
        assert request.url.params["format"] == "json"
        assert request.url.params["categories"] == "general"

        return httpx.Response(
            200,
            json={
                "query": "python release",
                "results": [
                    {
                        "title": "<b>Python</b> 3.14",
                        "url": "https://python.org/314",
                        "content": "Released   &amp; stable",
                        "engine": "duckduckgo",
                    },
                    {
                        "title": "Duplicate from another engine",
                        "url": "https://python.org/314",
                        "content": "same page",
                    },
                    {"title": "No URL", "content": "skipped"},
                    {"title": "Bad", "url": "javascript:alert(1)"},
                    {"title": "Second", "url": "http://example.org/"},
                    {"title": "Third", "url": "https://example.net/"},
                ],
            },
        )

    async with mock_client(handler) as client:
        results = await SearXNGBackend(client=client).search("python release", 2)

    assert results == [
        SearchResult(
            title="Python 3.14",
            url="https://python.org/314",
            snippet="Released & stable",
        ),
        SearchResult(title="Second", url="http://example.org/", snippet=""),
    ]


async def test_searxng_empty_results() -> None:

    async with mock_client(responding(200, json={"results": []})) as client:
        assert await SearXNGBackend(client=client).search("x", 5) == []


async def test_searxng_json_disabled_gives_a_helpful_error() -> None:

    async with mock_client(responding(403, text="Forbidden")) as client:
        with pytest.raises(WebSearchError, match="search.formats") as exc_info:
            await SearXNGBackend(client=client).search("x", 5)

    assert exc_info.value.status_code == 403


async def test_searxng_uses_custom_url_and_limits() -> None:

    config = WebSearchConfig(max_title_chars=10, max_snippet_chars=12)

    def handler(request: httpx.Request) -> httpx.Response:

        assert request.url.host == "searx.internal"

        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "A very long title",
                        "url": "https://example.com/",
                        "content": "A very long snippet text",
                    }
                ]
            },
        )

    async with mock_client(handler) as client:
        backend = SearXNGBackend(
            client=client,
            url="https://searx.internal/search",
            config=config,
        )

        [result] = await backend.search("x", 5)

    assert result.title == "A very..."
    assert result.snippet == "A very lo..."


# --- Brave ----------------------------------------------------------------------


async def test_brave_parses_and_cleans_results() -> None:

    def handler(request: httpx.Request) -> httpx.Response:

        assert str(request.url).startswith(BRAVE_SEARCH_URL + "?")
        assert request.url.params["q"] == "python release"
        assert request.url.params["count"] == "2"
        assert request.headers["X-Subscription-Token"] == API_KEY

        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "<strong>Python</strong> 3.14",
                            "url": "https://python.org/314",
                            "description": "Released in <b>October</b>",
                        },
                        {"title": "Bad", "url": "javascript:alert(1)"},
                        {"title": "Second", "url": "http://example.org/"},
                        {"title": "Third", "url": "https://example.net/"},
                    ]
                }
            },
        )

    async with mock_client(handler) as client:
        backend = BraveSearchBackend(client=client, api_key=API_KEY)

        results = await backend.search("python release", 2)

    assert results == [
        SearchResult(
            title="Python 3.14",
            url="https://python.org/314",
            snippet="Released in October",
        ),
        SearchResult(title="Second", url="http://example.org/", snippet=""),
    ]


async def test_brave_without_web_results() -> None:

    async with mock_client(responding(200, json={"query": {}})) as client:
        backend = BraveSearchBackend(client=client, api_key=API_KEY)

        assert await backend.search("x", 5) == []


async def test_brave_requires_api_key() -> None:

    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError):
            BraveSearchBackend(client=client, api_key="  ")


# --- shared HTTP error handling (both providers) -------------------------------


def make_searxng(client: httpx.AsyncClient) -> SearXNGBackend:
    return SearXNGBackend(client=client)


def make_brave(client: httpx.AsyncClient) -> BraveSearchBackend:
    return BraveSearchBackend(client=client, api_key=API_KEY)


BackendMaker = Callable[[httpx.AsyncClient], SearXNGBackend | BraveSearchBackend]

BACKENDS: list[BackendMaker] = [make_searxng, make_brave]


@pytest.mark.parametrize("make_backend", BACKENDS)
@pytest.mark.parametrize("status", [401, 429, 500])
async def test_http_errors(make_backend: BackendMaker, status: int) -> None:

    async with mock_client(responding(status, text="secret details")) as client:
        with pytest.raises(WebSearchError) as exc_info:
            await make_backend(client).search("x", 5)

    assert str(status) in str(exc_info.value)
    assert "secret details" not in str(exc_info.value)
    assert API_KEY not in str(exc_info.value)


@pytest.mark.parametrize("make_backend", BACKENDS)
@pytest.mark.parametrize(
    "handler, message",
    [
        (raising(httpx.ReadTimeout), "timed out"),
        (raising(httpx.ConnectError), "Could not reach"),
        (responding(200, text="not json"), "Invalid response"),
        (responding(200, json={"results": "wrong", "web": "wrong"}), "Invalid"),
    ],
)
async def test_transport_and_parse_errors(
    make_backend: BackendMaker,
    handler: Handler,
    message: str,
) -> None:

    async with mock_client(handler) as client:
        with pytest.raises(WebSearchError, match=message):
            await make_backend(client).search("x", 5)


def test_clean_text_truncates() -> None:

    text = clean_text("a" * 600, 500)

    assert len(text) == 500
    assert text.endswith("...")


# --- provider registry ----------------------------------------------------------


def test_registry_lists_both_providers() -> None:

    assert set(PROVIDERS) == {"searxng", "brave"}


async def test_create_backend_builds_each_provider() -> None:

    options = ProviderOptions(config=WebSearchConfig(), api_key=API_KEY)

    async with httpx.AsyncClient() as client:
        assert isinstance(
            create_backend("searxng", client, options),
            SearXNGBackend,
        )
        assert isinstance(
            create_backend("brave", client, options),
            BraveSearchBackend,
        )


async def test_create_backend_errors() -> None:

    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError, match="Unknown"):
            create_backend(
                "nope",
                client,
                ProviderOptions(config=WebSearchConfig()),
            )

        with pytest.raises(ValueError, match="HARNESS_WEB_SEARCH_API_KEY"):
            create_backend(
                "brave",
                client,
                ProviderOptions(config=WebSearchConfig()),
            )


async def test_any_backend_can_be_plugged_in() -> None:
    """The tool works with any object that has an async search() method."""

    backend = FakeBackend(
        results=[
            SearchResult(title=str(i), url=f"https://{i}.example", snippet="")
            for i in range(5)
        ]
    )

    registry = ToolRegistry()
    register_web_search_tools(registry, backend)

    result = await ToolExecutor(registry).execute(
        ToolCall(
            id="call-1",
            name="web_search",
            arguments={"query": "example", "max_results": 2},
        ),
        context(WEB_SEARCH_PERMISSION),
    )

    assert result.success
    assert result.output == {
        "query": "example",
        "results": [
            {"title": "0", "url": "https://0.example", "snippet": ""},
            {"title": "1", "url": "https://1.example", "snippet": ""},
        ],
    }
    assert backend.calls == [("example", 2)]


# --- web_search tool ------------------------------------------------------------


async def test_web_search_requires_permission() -> None:

    backend = FakeBackend()

    registry = ToolRegistry()
    register_web_search_tools(registry, backend)

    assert registry.definitions(context()) == []

    result = await ToolExecutor(registry).execute(
        ToolCall(id="call-1", name="web_search", arguments={"query": "x"}),
        context(),
    )

    assert result.error is not None
    assert result.error.code == ToolErrorCode.PERMISSION_DENIED
    assert backend.calls == []


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"query": ""},
        {"query": "x" * 401},
        {"query": "x", "max_results": 0},
        {"query": "x", "max_results": 11},
        {"query": "x", "extra": True},
    ],
)
async def test_web_search_rejects_invalid_arguments(
    arguments: dict[str, object],
) -> None:

    backend = FakeBackend()

    registry = ToolRegistry()
    register_web_search_tools(registry, backend)

    result = await ToolExecutor(registry).execute(
        ToolCall(id="call-1", name="web_search", arguments=arguments),
        context(WEB_SEARCH_PERMISSION),
    )

    assert result.error is not None
    assert result.error.code == ToolErrorCode.INVALID_ARGUMENTS
    assert backend.calls == []


async def test_web_search_backend_failure_is_a_tool_error() -> None:

    backend = FakeBackend(error=WebSearchError("The SearXNG instance timed out"))

    registry = ToolRegistry()
    register_web_search_tools(registry, backend)

    result = await ToolExecutor(registry).execute(
        ToolCall(id="call-1", name="web_search", arguments={"query": "x"}),
        context(WEB_SEARCH_PERMISSION),
    )

    assert result.error is not None
    assert result.error.code == ToolErrorCode.EXECUTION_FAILED


async def test_tool_schema_uses_configured_limits() -> None:

    config = WebSearchConfig(max_results=3, default_results=2, max_query_chars=20)

    backend = FakeBackend()

    registry = ToolRegistry()
    register_web_search_tools(registry, backend, config=config)

    tool = registry.get("web_search")
    assert tool is not None

    properties = tool.definition().parameters["properties"]

    assert properties["query"]["maxLength"] == 20
    assert properties["max_results"]["maximum"] == 3
    assert properties["max_results"]["default"] == 2

    executor = ToolExecutor(registry)
    ctx = context(WEB_SEARCH_PERMISSION)

    default_call = await executor.execute(
        ToolCall(id="call-1", name="web_search", arguments={"query": "x"}),
        ctx,
    )
    assert default_call.success
    assert backend.calls[-1] == ("x", 2)

    for arguments in ({"query": "x", "max_results": 4}, {"query": "x" * 21}):
        rejected = await executor.execute(
            ToolCall(id="call-2", name="web_search", arguments=arguments),
            ctx,
        )

        assert rejected.error is not None
        assert rejected.error.code == ToolErrorCode.INVALID_ARGUMENTS


# --- configuration --------------------------------------------------------------


def test_default_config() -> None:

    config = WebSearchConfig()

    assert config.max_results == 10
    assert config.default_results == 5
    assert config.max_query_chars == 400
    assert config.max_title_chars == 200
    assert config.max_snippet_chars == 500


@pytest.mark.parametrize(
    "overrides",
    [
        {"default_results": 6, "max_results": 5},
        {"max_results": 21},
        {"max_results": 0},
        {"max_query_chars": 401},
        {"max_title_chars": 5},
        {"max_snippet_chars": 5},
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, object]) -> None:

    with pytest.raises(ValidationError):
        WebSearchConfig.model_validate(overrides)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (
        "PROVIDER",
        "URL",
        "API_KEY",
        "MAX_RESULTS",
        "DEFAULT_RESULTS",
        "MAX_QUERY_CHARS",
        "MAX_TITLE_CHARS",
        "MAX_SNIPPET_CHARS",
    ):
        monkeypatch.delenv(f"HARNESS_WEB_SEARCH_{name}", raising=False)

    return monkeypatch


def load_settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_searxng_is_the_default_provider(clean_env: pytest.MonkeyPatch) -> None:

    settings = load_settings()

    assert settings.web_search_provider == "searxng"
    assert settings.web_search_enabled

    options = settings.web_search_options()

    assert options.url is None
    assert options.api_key is None
    assert options.config == WebSearchConfig()


def test_provider_none_disables_search(clean_env: pytest.MonkeyPatch) -> None:

    clean_env.setenv("HARNESS_WEB_SEARCH_PROVIDER", "none")

    assert not load_settings().web_search_enabled


def test_unknown_provider_is_rejected(clean_env: pytest.MonkeyPatch) -> None:

    clean_env.setenv("HARNESS_WEB_SEARCH_PROVIDER", "google")

    with pytest.raises(ValidationError, match="searxng, brave, none"):
        load_settings()


def test_switching_to_brave_is_config_only(clean_env: pytest.MonkeyPatch) -> None:

    clean_env.setenv("HARNESS_WEB_SEARCH_PROVIDER", "Brave")
    clean_env.setenv("HARNESS_WEB_SEARCH_API_KEY", "real-key")

    settings = load_settings()

    assert settings.web_search_provider == "brave"
    assert settings.web_search_options().api_key == "real-key"
    assert "real-key" not in repr(settings)


def test_empty_values_are_unset(clean_env: pytest.MonkeyPatch) -> None:

    clean_env.setenv("HARNESS_WEB_SEARCH_API_KEY", "  ")
    clean_env.setenv("HARNESS_WEB_SEARCH_URL", "")

    settings = load_settings()

    assert settings.web_search_api_key is None
    assert settings.web_search_url is None


def test_url_must_be_http(clean_env: pytest.MonkeyPatch) -> None:

    clean_env.setenv("HARNESS_WEB_SEARCH_URL", "ftp://searx.internal")

    with pytest.raises(ValidationError):
        load_settings()


def test_settings_build_limits(clean_env: pytest.MonkeyPatch) -> None:

    clean_env.setenv("HARNESS_WEB_SEARCH_URL", "http://searx.internal:8080/search")
    clean_env.setenv("HARNESS_WEB_SEARCH_MAX_RESULTS", "15")
    clean_env.setenv("HARNESS_WEB_SEARCH_DEFAULT_RESULTS", "8")
    clean_env.setenv("HARNESS_WEB_SEARCH_MAX_QUERY_CHARS", "200")
    clean_env.setenv("HARNESS_WEB_SEARCH_MAX_TITLE_CHARS", "120")
    clean_env.setenv("HARNESS_WEB_SEARCH_MAX_SNIPPET_CHARS", "300")

    options = load_settings().web_search_options()

    assert options.url == "http://searx.internal:8080/search"
    assert options.config == WebSearchConfig(
        max_results=15,
        default_results=8,
        max_query_chars=200,
        max_title_chars=120,
        max_snippet_chars=300,
    )


def test_inconsistent_limits_are_rejected(clean_env: pytest.MonkeyPatch) -> None:

    clean_env.setenv("HARNESS_WEB_SEARCH_MAX_RESULTS", "3")
    clean_env.setenv("HARNESS_WEB_SEARCH_DEFAULT_RESULTS", "5")

    with pytest.raises(ValidationError):
        load_settings().web_search_options()
