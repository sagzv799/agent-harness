import pytest
from pydantic import ValidationError

from agent_harness.config import Settings


def load_settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CONTEXT_WINDOW",
        "CONTEXT_OUTPUT_RESERVE",
        "CONTEXT_SAFETY_MARGIN",
        "MAX_OUTPUT_TOKENS",
    ):
        monkeypatch.delenv(f"HARNESS_{name}", raising=False)


def test_output_defaults_fit_reasoning_models() -> None:

    settings = load_settings()

    assert settings.max_output_tokens == 6144
    assert settings.context_output_reserve == 6144
    assert settings.context_window == 16384


def test_max_output_tokens_from_env(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setenv("HARNESS_MAX_OUTPUT_TOKENS", "4096")

    assert load_settings().max_output_tokens == 4096


@pytest.mark.parametrize("value", ["0", "-1"])
def test_max_output_tokens_must_be_positive(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:

    monkeypatch.setenv("HARNESS_MAX_OUTPUT_TOKENS", value)

    with pytest.raises(ValidationError):
        load_settings()


def test_output_reserve_must_fit_in_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv("HARNESS_CONTEXT_WINDOW", "8192")
    monkeypatch.setenv("HARNESS_CONTEXT_OUTPUT_RESERVE", "8000")

    with pytest.raises(ValidationError, match="HARNESS_CONTEXT_WINDOW"):
        load_settings()


def test_smaller_window_with_matching_reserve_is_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setenv("HARNESS_CONTEXT_WINDOW", "8192")
    monkeypatch.setenv("HARNESS_CONTEXT_OUTPUT_RESERVE", "2048")
    monkeypatch.setenv("HARNESS_MAX_OUTPUT_TOKENS", "2048")

    settings = load_settings()

    assert settings.context_window == 8192
    assert settings.max_output_tokens == 2048
