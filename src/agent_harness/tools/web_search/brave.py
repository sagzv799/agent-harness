"""Brave Search API provider (https://api-dashboard.search.brave.com)."""

import httpx
from pydantic import BaseModel, Field, ValidationError

from agent_harness.tools.web_search.base import (
    SearchResult,
    WebSearchConfig,
    WebSearchError,
    get_json,
    to_result,
)

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


class _BraveResult(BaseModel):
    title: str = ""
    url: str
    description: str = ""


class _BraveWeb(BaseModel):
    results: list[_BraveResult] = Field(default_factory=list)


class _BraveResponse(BaseModel):
    web: _BraveWeb = Field(default_factory=_BraveWeb)


class BraveSearchBackend:
    """Hosted search with its own index. Needs an API key."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        url: str = BRAVE_SEARCH_URL,
        config: WebSearchConfig | None = None,
    ) -> None:

        if not api_key.strip():
            raise ValueError("Brave Search API key cannot be empty")

        self._client = client
        self._api_key = api_key
        self._url = url
        self._config = config if config is not None else WebSearchConfig()

    async def search(
        self,
        query: str,
        max_results: int,
    ) -> list[SearchResult]:

        data = await get_json(
            self._client,
            self._url,
            params={"q": query, "count": max_results},
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": self._api_key,
            },
            service="Brave Search API",
        )

        try:
            raw = _BraveResponse.model_validate(data)

        except ValidationError as exc:
            raise WebSearchError("Invalid response from the Brave Search API") from exc

        results: list[SearchResult] = []

        for item in raw.web.results:
            result = to_result(item.title, item.url, item.description, self._config)

            if result is not None:
                results.append(result)

            if len(results) >= max_results:
                break

        return results
