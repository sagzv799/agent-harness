import httpx
import pytest

from agent_harness.config import Settings
from agent_harness.models.schemas import ToolCall
from agent_harness.tools.executor import ToolExecutor
from agent_harness.tools.registry import ToolRegistry
from agent_harness.tools.schemas import (
    ToolErrorCode,
    ToolExecutionContext,
)
from agent_harness.tools.web_search import (
    WEB_SEARCH_PERMISSION,
    BraveSearchBackend,
    SearchResult,
    WebSearchError,
    clean_text,
    register_web_search_tools,
)

API_KEY = "test-key"


def brave_backend(
    handler: httpx.MockTransport,
) -> tuple[httpx.AsyncClient, BraveSearchBackend]:

    client = httpx.AsyncClient(transport=handler)

    return client, BraveSearchBackend(client=client, api_key=API_KEY)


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

        return self.results[:max_results]


def context(*permissions: str) -> ToolExecutionContext:
    return ToolExecutionContext(
        run_id="run-1",
        user_id="user-1",
        permissions=frozenset(permissions),
    )


# --- BraveSearchBackend -------------------------------------------------------


async def test_brave_search_parses_and_cleans_results() -> None:

    def handler(request: httpx.Request) -> httpx.Response:

        assert request.url.host == "api.search.brave.com"
        assert request.url.path == "/res/v1/web/search"
        assert request.url.params["q"] == "python 3.14 release"
        assert request.url.params["count"] == "2"
        assert request.headers["X-Subscription-Token"] == API_KEY

        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "<strong>Python</strong> 3.14",
                            "url": "https://example.com/314",
                            "description": "Released   in <b>October</b> &amp; more",
                        },
                        {
                            "title": "Bad scheme",
                            "url": "javascript:alert(1)",
                            "description": "skipped",
                        },
                        {
                            "title": "Second",
                            "url": "http://example.org/",
                            "description": "",
                        },
                        {
                            "title": "Third",
                            "url": "https://example.net/",
                        },
                    ]
                }
            },
        )

    client, backend = brave_backend(httpx.MockTransport(handler))

    async with client:
        results = await backend.search("python 3.14 release", 2)

    assert results == [
        SearchResult(
            title="Python 3.14",
            url="https://example.com/314",
            snippet="Released in October & more",
        ),
        SearchResult(
            title="Second",
            url="http://example.org/",
            snippet="",
        ),
    ]


async def test_brave_search_without_web_results() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"query": {"original": "x"}})

    client, backend = brave_backend(httpx.MockTransport(handler))

    async with client:
        assert await backend.search("x", 5) == []


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_brave_search_http_errors(status: int) -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="secret details")

    client, backend = brave_backend(httpx.MockTransport(handler))

    async with client:
        with pytest.raises(WebSearchError) as exc_info:
            await backend.search("x", 5)

    assert str(status) in str(exc_info.value)
    assert "secret details" not in str(exc_info.value)


async def test_brave_search_timeout() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client, backend = brave_backend(httpx.MockTransport(handler))

    async with client:
        with pytest.raises(WebSearchError, match="timed out"):
            await backend.search("x", 5)


async def test_brave_search_connection_error() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    client, backend = brave_backend(httpx.MockTransport(handler))

    async with client:
        with pytest.raises(WebSearchError, match="Could not reach"):
            await backend.search("x", 5)


async def test_brave_search_invalid_json() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    client, backend = brave_backend(httpx.MockTransport(handler))

    async with client:
        with pytest.raises(WebSearchError, match="Invalid"):
            await backend.search("x", 5)


async def test_brave_backend_requires_api_key() -> None:

    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError):
            BraveSearchBackend(client=client, api_key="  ")


def test_clean_text_truncates() -> None:

    text = clean_text("a" * 600, 500)

    assert len(text) == 500
    assert text.endswith("...")


# --- web_search tool ----------------------------------------------------------


async def test_web_search_tool_returns_results() -> None:

    backend = FakeBackend(
        results=[
            SearchResult(title="One", url="https://one.example", snippet="1"),
            SearchResult(title="Two", url="https://two.example", snippet="2"),
        ]
    )

    registry = ToolRegistry()
    register_web_search_tools(registry, backend)

    result = await ToolExecutor(registry).execute(
        ToolCall(
            id="call-1",
            name="web_search",
            arguments={"query": "example", "max_results": 1},
        ),
        context(WEB_SEARCH_PERMISSION),
    )

    assert result.success
    assert result.output == {
        "query": "example",
        "results": [
            {"title": "One", "url": "https://one.example", "snippet": "1"},
        ],
    }
    assert backend.calls == [("example", 1)]


async def test_web_search_requires_permission() -> None:

    backend = FakeBackend()

    registry = ToolRegistry()
    register_web_search_tools(registry, backend)

    assert registry.definitions(context()) == []

    result = await ToolExecutor(registry).execute(
        ToolCall(id="call-1", name="web_search", arguments={"query": "x"}),
        context(),
    )

    assert not result.success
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

    assert not result.success
    assert result.error is not None
    assert result.error.code == ToolErrorCode.INVALID_ARGUMENTS
    assert backend.calls == []


async def test_web_search_backend_failure_is_a_tool_error() -> None:

    backend = FakeBackend(error=WebSearchError("Web search failed: HTTP 429"))

    registry = ToolRegistry()
    register_web_search_tools(registry, backend)

    result = await ToolExecutor(registry).execute(
        ToolCall(id="call-1", name="web_search", arguments={"query": "x"}),
        context(WEB_SEARCH_PERMISSION),
    )

    assert not result.success
    assert result.error is not None
    assert result.error.code == ToolErrorCode.EXECUTION_FAILED


# --- settings -----------------------------------------------------------------


def test_web_search_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.delenv("HARNESS_WEB_SEARCH_API_KEY", raising=False)

    assert Settings(_env_file=None).web_search_api_key is None  # type: ignore[call-arg]


def test_empty_web_search_key_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv("HARNESS_WEB_SEARCH_API_KEY", "  ")

    assert Settings(_env_file=None).web_search_api_key is None  # type: ignore[call-arg]


def test_web_search_key_is_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv("HARNESS_WEB_SEARCH_API_KEY", "real-key")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.web_search_api_key is not None
    assert settings.web_search_api_key.get_secret_value() == "real-key"
    assert "real-key" not in repr(settings)
