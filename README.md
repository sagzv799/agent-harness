# agent-harness

A small, typed Python harness for running LLM agents that call tools, against
pluggable model providers. It ships with an [Ollama](https://ollama.com)
provider for running local models, a tool registry and a sandboxed tool
executor, and a few example tools (calculator and inventory lookup).

## Highlights

- **Pluggable model providers.** Agents depend on a `ModelProvider` protocol,
  not on Ollama. Providers are passed in through the constructor (dependency
  injection), so you can swap backends or use a fake in tests.
- **Tool calling.** Tools are registered once with a typed argument model, a
  description, an optional permission and a timeout. The model sees their
  JSON schemas, and the harness runs whatever calls the model makes.
- **Guarded tool execution.** Every tool call is checked for permission,
  argument validity, timeout and result size before its output goes back to
  the model. Failures come back as structured errors, never as crashes.
- **Provider-neutral schemas.** Requests, responses, messages, tool calls,
  token usage and timing metrics are Pydantic models shared by every provider.
- **Clear error types.** Model transport and HTTP failures map to a small set
  of `ModelProviderError` subclasses (timeout, rate limit, unavailable, …).
- **Configurable via environment.** Model name, endpoint, timeouts and
  connection limits come from `HARNESS_*` variables or a `.env` file.
- **Async and strictly typed.** Built on `httpx.AsyncClient`, checked with
  `mypy --strict`.

## Architecture

```mermaid
flowchart TB
    CLI["CLI / composition root<br/><code>main.py</code><br/>builds and injects every dependency"]
    Settings["Settings<br/><code>config.py</code><br/>HARNESS_* env / .env"]

    subgraph Runtime["runtime/"]
        Demo["ToolCallingDemo<br/><code>tool_demo.py</code><br/>model → tools → model loop"]
        Agent["Agent<br/><code>agent.py</code><br/>single model call, no tools"]
    end

    subgraph Tools["tools/"]
        Registry["ToolRegistry<br/><code>registry.py</code><br/>ToolSpec per tool, filtered by permission"]
        Executor["ToolExecutor<br/><code>executor.py</code><br/>permission · validation · timeout · result checks"]
        Calc["Calculator tools<br/><code>calculator.py</code><br/>multiply · divide · percent_change"]
        Inv["Inventory tool<br/><code>inventory.py</code><br/>get_inventory (needs inventory:read)"]
        ToolSchemas["Tool schemas<br/><code>schemas.py</code><br/>ToolArguments · ToolExecutionContext · ToolResult · ToolError"]
    end

    subgraph Models["models/"]
        Protocol{{"ModelProvider protocol<br/><code>base.py</code><br/>async generate(ModelRequest) → ModelResponse"}}
        Ollama["OllamaProvider<br/><code>ollama.py</code>"]
        Fake["FakeModelProvider<br/>(tests)"]
        Future["Your provider<br/>(OpenAI, Anthropic, …)"]
        Schemas["Shared schemas<br/><code>schemas.py</code><br/>Message · ToolCall · ToolDefinition · TokenUsage"]
        Errors["Error types<br/><code>errors.py</code>"]
    end

    HTTP["httpx.AsyncClient<br/>timeouts + connection pool"]
    Server[("Ollama server<br/>/api/chat")]

    CLI --> Settings
    CLI -- "registers tools" --> Registry
    Calc -. "register_calculator_tools" .-> Registry
    Inv -. "register_inventory_tools" .-> Registry
    CLI -- "injects registry" --> Executor
    CLI -- "creates & injects" --> HTTP
    CLI -- "creates & injects" --> Ollama
    CLI -- "injects provider, registry, executor" --> Demo

    Demo -- "tool definitions" --> Registry
    Demo -- "runs tool calls" --> Executor
    Executor -- "looks up tool" --> Registry
    Demo -- "depends only on" --> Protocol
    Agent -- "depends only on" --> Protocol

    Ollama -. implements .-> Protocol
    Fake -. implements .-> Protocol
    Future -. implements .-> Protocol
    Ollama --> HTTP --> Server
    Ollama -- "normalizes to" --> Schemas
    Ollama -- "raises" --> Errors
    Executor -- "returns" --> ToolSchemas
```

`main.py` is the only place that creates objects. It loads `Settings`,
registers the calculator and inventory tools in a `ToolRegistry`, wraps that
registry in a `ToolExecutor`, builds an `httpx.AsyncClient` and an
`OllamaProvider`, and injects all of them into `ToolCallingDemo`. Nothing
below `main.py` constructs its own dependencies, so any piece can be replaced
in tests or in another entry point.

`Agent` is the simpler, tool-free runner: it sends one system + user message
pair and returns the reply.

## Tool-calling flow

`ToolCallingDemo.run()` makes at most two model calls: one to let the model
choose tools, and one to turn the tool results into a final answer.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as main.py
    participant Demo as ToolCallingDemo
    participant Registry as ToolRegistry
    participant Model as ModelProvider (Ollama)
    participant Executor as ToolExecutor
    participant Tool as Tool handler

    User->>CLI: agent-harness "task"
    CLI->>Demo: run(task, user_id, permissions)
    Demo->>Demo: create ToolExecutionContext (run_id, user_id, permissions)
    Demo->>Registry: definitions(context)
    Registry-->>Demo: tool schemas the user is allowed to use
    Demo->>Model: generate(system + user messages, tools)
    Model-->>Demo: assistant message

    alt no tool calls
        Demo-->>CLI: response
    else one or more tool calls
        loop each tool call
            Demo->>Executor: execute(call, context)
            Executor->>Tool: handler(validated args, context)
            Tool-->>Executor: output
            Executor-->>Demo: ToolResult (output or error)
            Demo->>Demo: append result as a tool message
        end
        Demo->>Model: generate(messages + tool results, tools)
        Model-->>Demo: final assistant message
        Demo-->>CLI: final response
    end

    CLI-->>User: final answer (or a note if the model asked for more tools)
```

Tool results go back to the model as `tool` messages, and the system prompt
tells it to treat them as data, not instructions. If the second reply still
asks for tools, the demo stops there and says so rather than looping.

## Tool execution pipeline

`ToolExecutor.execute()` never raises for a bad tool call. Each check either
passes or ends the call with a `ToolResult` carrying an error code, which the
model sees as the tool's answer.

```mermaid
flowchart TD
    Start(["ToolCall from the model"]) --> Lookup{"Tool registered?"}
    Lookup -- no --> E1["unknown_tool"]
    Lookup -- yes --> Perm{"Context has the<br/>tool's permission?"}
    Perm -- no --> E2["permission_denied"]
    Perm -- yes --> Args{"Arguments match the<br/>tool's ToolArguments model?<br/>(strict, no extra fields)"}
    Args -- no --> E3["invalid_arguments<br/>(field names and error types only)"]
    Args -- yes --> Run{"Handler finishes<br/>within timeout_seconds?"}
    Run -- "timed out" --> E4["timeout"]
    Run -- "raised" --> E5["execution_failed<br/>(details logged, not returned)"]
    Run -- yes --> Result{"Output is valid JSON<br/>and ≤ max_result_bytes?"}
    Result -- no --> E6["invalid_result"]
    Result -- yes --> OK(["ToolResult success=true<br/>output + duration_ms"])

    E1 & E2 & E3 & E4 & E5 & E6 --> Fail(["ToolResult success=false<br/>error code + message + duration_ms"])
```

Permissions are enforced twice: `ToolRegistry.definitions()` hides tools the
user can't use, and the executor rejects them anyway in case the model asks
for one by name.

## Getting started

Prerequisites: Python 3.12+, [uv](https://docs.astral.sh/uv/), and a running
Ollama server with a tool-capable model pulled:

```bash
ollama pull qwen3:4b
```

Install dependencies:

```bash
uv sync
```

Run the tool-calling demo (defaults to "Use the multiply tool to calculate
347 times 829."):

```bash
uv run agent-harness
```

Or give it your own task:

```bash
uv run agent-harness "How many LAPTOP-001 units are in stock?"
```

For each tool the model calls, it prints the tool name, call ID and the
`ToolResult` as JSON, then the final answer.

## Configuration

Settings are read from environment variables with the `HARNESS_` prefix, or
from a `.env` file in the working directory. Copy the template to start:

```bash
cp .env.example .env
```

| Variable                  | Default                  | Description                           |
| ------------------------- | ------------------------ | ------------------------------------- |
| `HARNESS_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL                     |
| `HARNESS_MODEL_NAME`      | `qwen3:4b`               | Model to run                          |
| `HARNESS_CONNECT_TIMEOUT` | `5.0`                    | Seconds to establish a connection     |
| `HARNESS_READ_TIMEOUT`    | `120.0`                  | Seconds to wait for the response      |
| `HARNESS_WRITE_TIMEOUT`   | `10.0`                   | Seconds to send the request           |
| `HARNESS_POOL_TIMEOUT`    | `5.0`                    | Seconds to wait for a free connection |
| `HARNESS_MAX_CONNECTIONS` | `20`                     | Connection pool size                  |

`.env` is git-ignored; keep real values there and only commit `.env.example`.

## Tools

### Built-in tools

| Tool             | Arguments                 | Permission       | Timeout |
| ---------------- | ------------------------- | ---------------- | ------- |
| `multiply`       | `a`, `b` (integers, ±1e9) | none             | 2 s     |
| `divide`         | `numerator`, `denominator`| none             | 2 s     |
| `percent_change` | `old_value`, `new_value`  | none             | 2 s     |
| `get_inventory`  | `sku` (1–50 chars)        | `inventory:read` | 5 s     |

`get_inventory` reads from a small in-memory table that stands in for a
database.

### Adding a tool

1. Define the arguments as a subclass of `ToolArguments` (strict validation,
   extra fields rejected). Field descriptions become the JSON schema the model
   sees.
2. Write an async handler `(args, context) -> JSON-serializable value`.
3. Register a `ToolSpec` with a name, description, the arguments model, the
   handler, and optionally a `permission` and `timeout_seconds`:

```python
class WeatherArguments(ToolArguments):
    city: str = Field(min_length=1, description="City name")


async def get_weather(args: WeatherArguments, context: ToolExecutionContext) -> dict[str, str]:
    return {"city": args.city, "forecast": "sunny"}


def register_weather_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="get_weather",
            description="Get today's forecast for a city.",
            arguments_model=WeatherArguments,
            handler=get_weather,
            permission="weather:read",
            timeout_seconds=5.0,
        )
    )
```

4. Call your `register_*_tools(registry)` in `main.py`, and grant the
   permission in the `permissions` passed to `run()` if the tool needs one.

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

Runners receive their provider (and, for `ToolCallingDemo`, the registry and
executor) through the constructor and never create them:

```python
demo = ToolCallingDemo(provider=provider, registry=registry, executor=executor)
```

Providers also receive their dependencies rather than building them:
`OllamaProvider` takes a ready-made `httpx.AsyncClient`, so the caller owns
timeouts, connection pooling and lifecycle (`async with`), and tests can pass a
client backed by `httpx.MockTransport`. It also accepts an optional `think`
flag for models that support Ollama's thinking mode; the model's reasoning is
kept on `Message.thinking`.

### Adding a provider

1. Create `src/agent_harness/models/<name>.py` with a class that implements
   `async def generate(self, request: ModelRequest) -> ModelResponse`.
2. Translate `ModelRequest` (messages, tools, temperature, max tokens) into the
   backend's API format, including assistant tool calls and `tool` messages.
3. Normalize the reply into a `ModelResponse`, filling `usage` and `metrics`
   where the backend reports them, and give every `ToolCall` an `id`.
4. Map failures to the errors in `models/errors.py` so callers can handle every
   provider the same way.
5. Construct it in `main.py` (or your own composition root) and inject it.

### Testing with a fake provider

Because of injection, runner logic can be tested without a model server:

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

See `tests/unit/test_agent.py` and `tests/unit/test_tool_demo.py` for full
examples.

## Error handling

Model provider failures raise exceptions derived from `ModelProviderError`:

| Error                   | Raised when                                    |
| ----------------------- | ---------------------------------------------- |
| `ModelTimeoutError`     | The request exceeded a timeout                 |
| `ModelConnectionError`  | The server could not be reached                |
| `ModelRateLimitError`   | The server returned HTTP 429                   |
| `ModelUnavailableError` | The server returned HTTP 5xx                   |
| `ModelRequestError`     | The server rejected the request (other 4xx)    |
| `ModelResponseError`    | The reply was malformed, incomplete or invalid |

Tool failures don't raise. They come back as a `ToolResult` with
`success=false` and one of the `ToolErrorCode` values shown in the
[pipeline diagram](#tool-execution-pipeline).

## Project layout

```
src/agent_harness/
├── main.py              # CLI entry point and composition root (wires dependencies)
├── config.py            # Settings loaded from HARNESS_* env vars / .env
├── runtime/
│   ├── agent.py         # Agent: one model call, no tools
│   └── tool_demo.py     # ToolCallingDemo: model → tools → model
├── models/
│   ├── base.py          # ModelProvider protocol
│   ├── schemas.py       # Provider-neutral request/response models
│   ├── errors.py        # ModelProviderError hierarchy
│   └── ollama.py        # Ollama implementation of ModelProvider
└── tools/
    ├── registry.py      # ToolSpec and ToolRegistry
    ├── executor.py      # ToolExecutor: guarded tool execution
    ├── schemas.py       # ToolArguments, ToolExecutionContext, ToolResult, ToolError
    ├── calculator.py    # multiply, divide, percent_change
    └── inventory.py     # get_inventory
tests/unit/              # Agent, demo, provider, registry, executor and schema tests
```

## Development

```bash
uv run pytest
```

```bash
uv run pytest --cov=agent_harness
```

```bash
uv run mypy src tests
```

```bash
uv run ruff check
```
