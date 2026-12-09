from typing import Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from agent_harness.tools.web_search import (
    DISABLED,
    PROVIDERS,
    ProviderOptions,
    WebSearchConfig,
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HARNESS_",
        env_file=".env",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11434"

    model_name: str = "qwen3:4b"

    connect_timeout: float = Field(default=5.0, gt=0)

    read_timeout: float = Field(default=120.0, gt=0)

    write_timeout: float = Field(default=10.0, gt=0)

    pool_timeout: float = Field(default=5.0, gt=0)

    max_connections: int = Field(default=20, gt=0)

    context_window: int = Field(
        default=16384,
        ge=512,
    )

    context_output_reserve: int = Field(
        default=6144,
        gt=0,
    )

    # Most tokens the model may generate in one call, including any
    # reasoning. Reasoning models such as qwen3 need several thousand.
    max_output_tokens: int = Field(
        default=6144,
        gt=0,
    )

    context_safety_margin: int = Field(
        default=256,
        ge=0,
    )

    max_tool_output_bytes: int = Field(
        default=4096,
        ge=512,
    )

    artifact_root: str = ".artifacts"

    web_search_provider: str = "searxng"

    web_search_url: str | None = None

    web_search_api_key: SecretStr | None = None

    web_search_timeout: float = Field(default=10.0, gt=0)

    web_search_max_results: int = 10

    web_search_default_results: int = 5

    web_search_max_query_chars: int = 400

    web_search_max_title_chars: int = 200

    web_search_max_snippet_chars: int = 500

    @property
    def web_search_enabled(self) -> bool:
        return self.web_search_provider != DISABLED

    def web_search_options(self) -> ProviderOptions:
        """Build and validate everything a search provider needs."""

        return ProviderOptions(
            config=WebSearchConfig(
                max_results=self.web_search_max_results,
                default_results=self.web_search_default_results,
                max_query_chars=self.web_search_max_query_chars,
                max_title_chars=self.web_search_max_title_chars,
                max_snippet_chars=self.web_search_max_snippet_chars,
            ),
            url=self.web_search_url,
            api_key=(
                self.web_search_api_key.get_secret_value()
                if self.web_search_api_key is not None
                else None
            ),
        )

    @field_validator("web_search_api_key", "web_search_url", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None

        return value

    @field_validator("web_search_provider")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        value = value.strip().lower()

        if value != DISABLED and value not in PROVIDERS:
            choices = ", ".join([*PROVIDERS, DISABLED])

            raise ValueError(f"Unknown web search provider; choose one of: {choices}")

        return value

    @field_validator("web_search_url")
    @classmethod
    def _http_url(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("https://", "http://")):
            raise ValueError("Web search URL must start with https:// or http://")

        return value

    @model_validator(mode="after")
    def _output_fits_in_window(self) -> Self:
        if (
            self.context_output_reserve + self.context_safety_margin
            >= self.context_window
        ):
            raise ValueError(
                "HARNESS_CONTEXT_OUTPUT_RESERVE plus HARNESS_CONTEXT_SAFETY_MARGIN "
                "must be smaller than HARNESS_CONTEXT_WINDOW"
            )

        return self
