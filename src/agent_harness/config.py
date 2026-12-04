from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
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
        default=8192,
        ge=512,
    )

    context_output_reserve: int = Field(
        default=2048,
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
