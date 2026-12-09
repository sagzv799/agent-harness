"""SearXNG provider: free, self-hosted metasearch (https://docs.searxng.org).

Run an instance with the config in docker/searxng/ (see the README). JSON
output must be enabled in its settings.yml (search.formats: [html, json]).
"""

import httpx
from pydantic import BaseModel, Field, ValidationError

from agent_harness.tools.web_search.base import (
    SearchResult,
    WebSearchConfig,
    WebSearchError,
    get_json,
    to_result,
)

SEARXNG_DEFAULT_URL = "http://localhost:8888/search"


class _SearXNGResult(BaseModel):
    title: str = ""
    url: str = ""
    content: str = ""


class _SearXNGResponse(BaseModel):
    results: list[_SearXNGResult] = Field(default_factory=list)


class SearXNGBackend:
    """Searches through a SearXNG instance. No API key needed."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        url: str = SEARXNG_DEFAULT_URL,
        config: WebSearchConfig | None = None,
    ) -> None:

        self._client = client
        self._url = url
        self._config = config if config is not None else WebSearchConfig()

    async def search(
        self,
        query: str,
        max_results: int,
    ) -> list[SearchResult]:

        try:
            data = await get_json(
                self._client,
                self._url,
                params={"q": query, "format": "json", "categories": "general"},
                headers={"Accept": "application/json"},
                service="SearXNG instance",
            )

        except WebSearchError as exc:
            if exc.status_code == 403:
                raise WebSearchError(
                    "The SearXNG instance refused JSON output; enable it with "
                    "search.formats: [html, json] in its settings.yml",
                    status_code=403,
                ) from exc

            raise

        try:
            raw = _SearXNGResponse.model_validate(data)

        except ValidationError as exc:
            raise WebSearchError("Invalid response from the SearXNG instance") from exc

        results: list[SearchResult] = []
        seen: set[str] = set()

        for item in raw.results:
            # SearXNG merges several engines, so the same URL can repeat.
            if item.url in seen:
                continue

            result = to_result(item.title, item.url, item.content, self._config)

            if result is not None:
                seen.add(item.url)
                results.append(result)

            if len(results) >= max_results:
                break

        return results
