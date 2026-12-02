# agent-harness

A small, typed Python harness for running LLM agents against pluggable model
providers. It ships with an [Ollama](https://ollama.com) provider for running
local models, and any other backend can be dropped in without touching the
agent code.

## Highlights

- **Pluggable model providers.** The agent depends on a `ModelProvider`
  protocol, not on Ollama. Providers are passed in through the constructor
  (dependency injection), so you can swap backends or use a fake in tests.
- **Provider-neutral schemas.** Requests, responses, messages, tool calls,
  token usage and timing metrics are Pydantic models shared by every provider.
- **Clear error types.** Transport and HTTP failures are mapped to a small set
  of `ModelProviderError` subclasses (timeout, rate limit, unavailable, …).
- **Configurable via environment.** Model name, endpoint, timeouts and
  connection limits come from `HARNESS_*` variables or a `.env` file.
- **Async and strictly typed.** Built on `httpx.AsyncClient`, checked with
  `mypy --strict`.

## Architecture

```mermaid
flowchart TB
    CLI["CLI<br/><code>main.py</code><br/>parses the task, wires dependencies"]
    Settings["Settings<br/><code>config.py</code><br/>HARNESS_* env / .env"]
    Agent["Agent<br/><code>runtime/agent.py</code><br/>builds the ModelRequest"]
    Protocol{{"ModelProvider protocol<br/><code>models/base.py</code><br/>async generate(ModelRequest) → ModelResponse"}}
    Ollama["OllamaProvider<br/><code>models/ollama.py</code>"]
    Fake["FakeModelProvider<br/>(tests)"]
    Future["Your provider<br/>(OpenAI, Anthropic, …)"]
    HTTP["httpx.AsyncClient<br/>timeouts + connection pool"]
    Server[("Ollama server<br/>/api/chat")]
    Schemas["Shared schemas<br/><code>models/schemas.py</code><br/>Message · ToolCall · TokenUsage · InferenceMetrics"]
    Errors["Error types<br/><code>models/errors.py</code>"]

    CLI --> Settings
    CLI -- "creates & injects" --> HTTP
    CLI -- "creates & injects" --> Ollama
    CLI -- "injects provider" --> Agent
    Agent -- "depends only on" --> Protocol
    Ollama -. implements .-> Protocol
    Fake -. implements .-> Protocol
    Future -. implements .-> Protocol
    Ollama --> HTTP --> Server
    Ollama -- "normalizes to" --> Schemas
    Ollama -- "raises" --> Errors
```

**Request flow:** the CLI loads `Settings`, builds a configured
`httpx.AsyncClient`, wraps it in an `OllamaProvider`, and hands that provider
to the `Agent`. The agent turns the task into a `ModelRequest` (system + user
messages) and calls `provider.generate()`. The provider translates the request
into Ollama's wire format, calls `/api/chat`, validates the reply, and returns
a provider-neutral `ModelResponse` with the message, token usage and timing
metrics.

## Getting started

Prerequisites: Python 3.12+, [uv](https://docs.astral.sh/uv/), and a running
Ollama server with a model pulled:

```bash
ollama pull qwen3:4b
```

Install dependencies:

```bash
uv sync
```

Run the agent with a task (defaults to "Explain dependency injection."):

```bash
uv run agent-harness "Explain how distributed caching works."
```

It prints the model's reply followed by the full response as JSON, including
token usage and prefill/generation/load timings.

## Configuration

Settings are read from environment variables with the `HARNESS_` prefix, or
from a `.env` file in the working directory. Copy the template to start:

```bash
cp .env.example .env
```

| Variable                  | Default                  | Description                          |
| ------------------------- | ------------------------ | ------------------------------------ |
| `HARNESS_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL                    |
| `HARNESS_MODEL_NAME`      | `qwen3:4b`               | Model to run                         |
| `HARNESS_CONNECT_TIMEOUT` | `5.0`                    | Seconds to establish a connection    |
| `HARNESS_READ_TIMEOUT`    | `120.0`                  | Seconds to wait for the response     |
| `HARNESS_WRITE_TIMEOUT`   | `10.0`                   | Seconds to send the request          |
| `HARNESS_POOL_TIMEOUT`    | `5.0`                    | Seconds to wait for a free connection |
| `HARNESS_MAX_CONNECTIONS` | `20`                     | Connection pool size                 |

`.env` is git-ignored; keep real values there and only commit `.env.example`.

## Model providers and dependency injection

`ModelProvider` is a `typing.Protocol`, so any class with a matching
`generate` method qualifies. No base class or registration is needed:

```python
# models/base.py
from typing import Protocol

from agent_harness.models.schemas import ModelRequest, ModelResponse


class ModelProvider(Protocol):
    async def generate(self, request: ModelRequest) -> ModelResponse: ...
```

The `Agent` receives its provider through the constructor and never creates
one itself:

```python
agent = Agent(provider=OllamaProvider(client=client, model="qwen3:4b"))
```

Providers also receive their dependencies rather than building them:
`OllamaProvider` takes a ready-made `httpx.AsyncClient`, so the caller owns
timeouts, connection pooling and lifecycle (`async with`), and tests can pass a
client backed by `httpx.MockTransport`.

### Adding a provider

1. Create `src/agent_harness/models/<name>.py` with a class that implements
   `async def generate(self, request: ModelRequest) -> ModelResponse`.
2. Translate `ModelRequest` (messages, tools, temperature, max tokens) into the
   backend's API format.
3. Normalize the reply into a `ModelResponse`, filling `usage` and `metrics`
   where the backend reports them.
4. Map failures to the errors in `models/errors.py` so callers can handle every
   provider the same way.
5. Construct it in `main.py` (or your own composition root) and pass it to
   `Agent`.

### Testing with a fake provider

Because of injection, agent logic can be tested without a model server:

```python
class FakeModelProvider:
    async def generate(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            provider="fake",
            model="test-model",
            message=Message(role=Role.ASSISTANT, content="ok"),
        )


agent = Agent(provider=FakeModelProvider())
```

See `tests/unit/test_agent.py` for the full example.

## Error handling

All provider failures derive from `ModelProviderError`:

| Error                   | Raised when                                      |
| ----------------------- | ------------------------------------------------ |
| `ModelTimeoutError`     | The request exceeded a timeout                   |
| `ModelConnectionError`  | The server could not be reached                  |
| `ModelRateLimitError`   | The server returned HTTP 429                     |
| `ModelUnavailableError` | The server returned HTTP 5xx                     |
| `ModelRequestError`     | The server rejected the request (other 4xx)      |
| `ModelResponseError`    | The reply was malformed, incomplete or invalid   |

## Project layout

```
src/agent_harness/
├── main.py            # CLI entry point and composition root (wires dependencies)
├── config.py          # Settings loaded from HARNESS_* env vars / .env
├── runtime/
│   └── agent.py       # Agent: builds requests, delegates to a ModelProvider
└── models/
    ├── base.py        # ModelProvider protocol
    ├── schemas.py     # Provider-neutral request/response models
    ├── errors.py      # ModelProviderError hierarchy
    └── ollama.py      # Ollama implementation of ModelProvider
tests/unit/            # Agent, Ollama provider and schema tests
```

## Development

```bash
uv run pytest
```

```bash
uv run mypy src tests
```

```bash
uv run ruff check
```
