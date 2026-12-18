# agent-harness

A small, typed Python harness for running autonomous LLM agents that call
tools, against pluggable model providers. It ships with an
[Ollama](https://ollama.com) provider for running local models, an agent
runtime with a state machine, budgets and execution events, a context engine
that keeps each request inside the model's context window, a tool registry
and a sandboxed tool executor, and a few example tools (calculator,
inventory lookup, and web search with pluggable providers).

## Highlights

- **Agent loop with guardrails.** `AgentRuntime` alternates between the model
  and tools until the model gives a final answer, or a budget stops it:
  iterations, tool calls, tokens, wall-clock time, repeated identical tool
  calls and consecutive tool failures are all capped.
- **Explicit state machine.** Every run moves through well-defined states, and
  illegal transitions raise instead of silently corrupting a run.
- **Context window management.** Before every model call, a context engine
  estimates the request size and, if it won't fit, moves oversized tool
  outputs to an artifact store, drops the oldest turns, and replaces them
  with a short summary, without ever splitting a tool call from its results.
- **Execution events.** Each state change, context preparation, model call
  and tool call is published as a structured, sequenced event to a pluggable
  sink.
- **Local web UI.** `agent-harness serve` opens a chat page that streams each
  step live and remembers earlier turns for follow-up questions.
- **Pluggable model providers.** The runtime depends on a `ModelProvider`
  protocol, not on Ollama. Providers are passed in through the constructor
  (dependency injection), so you can swap backends or use a fake in tests.
- **Guarded tool execution.** Every tool call is checked for permission,
  argument validity, timeout and result size before its output goes back to
  the model. Failures come back as structured errors, never as crashes.
- **Provider-neutral schemas.** Requests, responses, messages, tool calls,
  token usage and timing metrics are Pydantic models shared by every provider.
- **Configurable.** Model name, endpoint, timeouts and connection limits come
  from `HARNESS_*` variables or a `.env` file; run budgets come from CLI flags.
- **Async and strictly typed.** Built on `httpx.AsyncClient`, checked with
  `mypy --strict`.

## Architecture

```mermaid
flowchart TB
    CLI["🖥️ CLI<br/><code>agent-harness</code><br/>one task, logs each step"]
    UI["🌐 Web UI<br/><code>agent-harness serve</code><br/>chat with live steps"]

    Boot["🧩 Harness<br/><code>bootstrap.py</code><br/>builds every part once<br/>and injects it"]

    RT["🔁 Agent runtime<br/><code>runtime/</code><br/>loops model ⇄ tools<br/>until there is an answer<br/>⏱️ budgets and run states<br/>📣 an event for every step"]

    Ctx["📚 Context engine<br/><code>context/</code><br/>fits the history into<br/>the context window"]
    Model["🧠 Model provider<br/><code>models/</code><br/>OllamaProvider"]
    Tools["🔧 Tools<br/><code>tools/</code><br/>calculator · inventory<br/>web_search"]

    Ollama[("Ollama<br/>local model")]
    Search[("SearXNG or Brave<br/>web search")]

    CLI --> Boot
    UI --> Boot
    Boot ==> RT
    RT -- "trim" --> Ctx
    RT -- "ask" --> Model
    RT -- "run tools" --> Tools
    Model --> Ollama
    Tools --> Search

    classDef entry fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef boot fill:#e0e7ff,stroke:#4f46e5,color:#312e81
    classDef core fill:#ede9fe,stroke:#7c3aed,color:#3b0764,stroke-width:2px
    classDef ctx fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef model fill:#fce7f3,stroke:#db2777,color:#831843
    classDef tool fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef ext fill:#f1f5f9,stroke:#64748b,color:#1e293b,stroke-dasharray:4 3

    class CLI,UI entry
    class Boot boot
    class RT core
    class Ctx ctx
    class Model model
    class Tools tool
    class Ollama,Search ext
```

Colors stay the same in every diagram below: blue for the entry points,
purple for the runtime, teal for the context engine, pink for the model and
amber for tools. Green, orange and red mark success, stops and errors. For
every file and class, see [Project layout](#project-layout).

`bootstrap.py` is the only place that creates the harness's objects, and both
entry points use it. `open_harness()` loads `Settings`, builds a
`ContextEngine` from a `ContextPolicy` (window size, output reserve, safety
margin, tool-output limit) with a `LocalArtifactStore`, registers the tools in
a `ToolRegistry`, wraps that registry in a `ToolExecutor`, and opens the HTTP
clients for Ollama and web search. The resulting `Harness` hands out an
`AgentRuntime` per run with `harness.runtime(event_sink)`, each with its own
event sink but sharing everything else. Nothing below it constructs its own
dependencies, so any piece can be replaced in tests or in another entry point.

- **CLI** (`agent-harness "task"`): one runtime with a `LoggingEventSink`,
  one run with an `ExecutionBudget` built from the CLI flags.
- **Web UI** (`agent-harness serve`): one runtime per chat message with a
  `QueueEventSink` that streams the run's events to the browser, plus the
  conversation's earlier turns as history. See [Web UI](#web-ui).

`AgentRuntime` creates a `BudgetController` and a `RunEventPublisher` for
each run; these are internal to a run rather than injected. The context
engine is optional: without one, the runtime sends the full message history
on every call.

## Agent loop

`AgentRuntime.run()` creates an `AgentRun` (system prompt + task) and loops
until the model answers without asking for tools, or something stops it.

```mermaid
sequenceDiagram
    autonumber
    actor You as 🙋 You
    box rgba(2,132,199,0.12) Start
        participant Entry as CLI or web UI
    end
    box rgba(124,58,237,0.12) Agent runtime
        participant RT as AgentRuntime
        participant Budget as Budgets
    end
    box rgba(13,148,136,0.12) Context
        participant Ctx as ContextEngine
    end
    box rgba(219,39,119,0.12) Model
        participant Model as Ollama model
    end
    box rgba(217,119,6,0.12) Tools
        participant Exec as ToolExecutor
    end

    You->>Entry: a task (the web UI adds earlier turns)
    Entry->>+RT: run(task, permissions, budget, history)
    Note over RT,Exec: Every step also emits an event: logged by the CLI, shown live in the web UI

    loop until the model answers, or a limit stops the run
        rect rgba(13,148,136,0.10)
            RT->>Budget: enough time, calls and tokens left?
            RT->>+Ctx: prepare(history, tools)
            Ctx-->>-RT: the messages that fit the context window
        end
        rect rgba(219,39,119,0.10)
            RT->>+Model: generate(messages, tool definitions)
            Model-->>-RT: reply + token usage
        end
        break ✅ the reply is a final answer
            RT-->>Entry: completed, with the answer
        end
        rect rgba(217,119,6,0.10)
            RT->>Budget: tool-call cap and repeat check
            loop 🔧 each tool call in the reply
                RT->>+Exec: execute(call)
                Exec-->>-RT: ToolResult: output or error
            end
            Note over RT,Exec: Results join the history, and the loop asks the model again
            RT->>Budget: too many failures in a row?
        end
    end

    RT-->>-Entry: AgentRunResult: state, reason, answer, usage
    Entry-->>You: the answer, plus every step taken
```

The run keeps the full history; only the copy sent to the model is trimmed,
so nothing is lost from the run record. Any budget check that fails raises
`BudgetExceeded`, which ends the run in the `stopped` state with the matching
termination reason. The whole loop also
runs inside `asyncio.timeout(max_duration_seconds)`, so a slow model call
can't overrun the time budget. Tool results go back to the model as `tool`
messages, and the system prompt tells it to treat them as data, not
instructions.

## Run states

Every run follows the transitions in `ALLOWED_TRANSITIONS`
(`runtime/schemas.py`). `AgentRun.transition()` raises on any other move, and
each transition is published as a `state_changed` event. A run can also go
straight from `created` to `failed` or `cancelled` if something goes wrong
before it starts.

```mermaid
flowchart LR
    Created(["created"]) -- "run starts" --> Running

    subgraph active["Working: the agent loop"]
        direction TB
        Running["running"] -- "limits OK" --> Inferencing["inferencing<br/>asking the model"]
        Inferencing -- "model asked<br/>for tools" --> Executing["executing_tools"]
        Executing -- "results added" --> Running
    end

    Inferencing == "final answer" ==> Completed(["✅ completed"])

    subgraph early["Ends early"]
        direction LR
        Stopped(["⏱️ stopped<br/>a limit was hit"])
        Failed(["❌ failed<br/>an error"])
        Cancelled(["✋ cancelled<br/>by you or the client"])
    end

    active --> early

    classDef idle fill:#f1f5f9,stroke:#64748b,color:#1e293b
    classDef working fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef good fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef halt fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class Created,Cancelled idle
    class Running,Inferencing,Executing working
    class Completed good
    class Stopped halt
    class Failed bad
    style active fill:transparent,stroke:#7c3aed,stroke-dasharray:4 3
    style early fill:transparent,stroke:#94a3b8,stroke-dasharray:4 3
```

Each terminal state carries a `TerminationReason`:

- **completed:** `completed`
- **stopped:** `max_iterations`, `max_tool_calls`, `token_budget_exceeded`,
  `time_budget_exceeded`, `repeated_tool_call`, `too_many_tool_failures`,
  `context_window_exceeded` (the system prompt, task, tools and most recent
  turn can't fit even after trimming)
- **failed:** `model_error` (any `ModelProviderError`),
  `invalid_model_response` (empty answer, truncated by the token limit, wrong
  role, or missing/duplicate tool call IDs), `invalid_conversation` (history
  breaks the message rules, such as a tool result with no matching call),
  `artifact_error` (a large tool output couldn't be stored), `internal_error`
- **cancelled:** `cancelled` (the `CancelledError` is re-raised after the run
  is recorded)

## Context management

`ContextEngine.prepare()` runs before every model call. It returns the
messages to send and how many output tokens to reserve, or raises if the
essentials can't fit. The **input budget** is the smaller of the context
window and the tokens left in the run's budget, minus the output reserve and
a safety margin; if that is zero or less, the run stops straight away.

```mermaid
flowchart TB
    In(["📥 Run history<br/>+ tool definitions"]) --> Split["Split the history<br/>📌 always kept:<br/>system prompt, current question<br/>🗂️ can be dropped:<br/>earlier turns, this run's tool steps"]
    Split -- "broken history" --> Bad(["❌ failed<br/>invalid_conversation"])
    Split ==> Fits{{"Fits the input budget?"}}
    Fits == "yes" ==> AsIs(["✅ Send it unchanged"])
    Fits -- "no" --> Compact["✂️ Shorten big tool outputs<br/>full text kept as an artifact"]

    subgraph trim["Trim until it fits"]
        Compact --> Again{{"Fits now?"}}
        Again -- "no" --> Drop["Drop the oldest part<br/>1️⃣ earlier turns, whole<br/>2️⃣ then this run's<br/>oldest tool steps"]
        Drop --> Again
    end

    Again == "yes" ==> Sum["📝 Add a short summary<br/>of what was dropped<br/>to the current question"]
    Sum ==> Trimmed(["✅ Send the<br/>trimmed history"])
    Drop -- "nothing left to drop" --> Stop(["⏱️ stopped<br/>context_window_exceeded"])

    classDef step fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef check fill:#f8fafc,stroke:#0d9488,color:#0f172a
    classDef good fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef halt fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class In,Split,Compact,Drop,Sum step
    class Fits,Again check
    class AsIs,Trimmed good
    class Stop halt
    class Bad bad
    style trim fill:transparent,stroke:#0d9488,stroke-dasharray:4 3
```

- **Token estimates** come from `HeuristicTokenEstimator`: about 3 bytes per
  token on the serialized messages and tool schemas, plus a fixed overhead
  per message and per request. Swap in a real tokenizer by implementing the
  `TokenEstimator` protocol.
- **Groups stay whole.** An assistant message that requests tools is always
  kept or dropped together with all of its tool results, so the model never
  sees a call without its answer, or the reverse.
- **Conversations.** When a run continues earlier turns (the web UI), the
  pinned task is the *current* question, the last user message. Each earlier
  turn (a question with everything that followed it) is one group, and earlier
  turns are dropped whole, oldest first, before any of the current run's
  groups. Unlike the current run's groups, every earlier turn can be dropped.
- **Compacted outputs** are stored by SHA-256 in `LocalArtifactStore`
  (`.artifacts/` by default, git-ignored). The model sees a JSON stub with
  `compacted`, `artifact_id`, `original_size_bytes`, `head` and `tail`.
- **Summaries** come from `ExtractiveSummarizer`: the most recent dropped
  requests, results and messages, each cut to 300 characters, up to
  `summary_max_chars` (2,000) in total. They're wrapped in markers that label
  them as untrusted execution history.
- **Ollama** is also told the window size (`num_ctx`), so the server doesn't
  silently truncate the prompt at its own default.

## Tool execution pipeline

`ToolExecutor.execute()` never raises for a bad tool call. Each check either
passes or ends the call with a `ToolResult` carrying an error code, which the
model sees as the tool's answer.

```mermaid
flowchart TB
    Call(["🤖 Tool call from the model"]) ==> Q1{{"Is the tool registered?"}}
    Q1 == "yes" ==> Q2{{"Does the user have its permission?"}}
    Q2 == "yes" ==> Q3{{"Do the arguments match its schema exactly?"}}
    Q3 == "yes" ==> Q4{{"Does it finish before its timeout?"}}
    Q4 == "yes" ==> Q5{{"Is the output valid JSON and small enough?"}}
    Q5 == "yes" ==> OK(["✅ Success result<br/>output + duration"])

    Q1 -- "no" --> E1["unknown_tool"]
    Q2 -- "no" --> E2["permission_denied"]
    Q3 -- "no" --> E3["invalid_arguments<br/>names the bad fields only"]
    Q4 -- "timed out" --> E4["timeout"]
    Q4 -- "raised" --> E5["execution_failed<br/>details go to the log only"]
    Q5 -- "no" --> E6["invalid_result"]

    E1 & E2 & E3 & E4 & E5 & E6 --> Fail(["❌ Error result<br/>the model sees it as the tool's answer;<br/>nothing is raised"])

    classDef start fill:#fce7f3,stroke:#db2777,color:#831843
    classDef check fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef good fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef bad fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class Call start
    class Q1,Q2,Q3,Q4,Q5 check
    class OK good
    class E1,E2,E3,E4,E5,E6,Fail bad
```

Permissions are enforced twice: `ToolRegistry.definitions()` hides tools the
user can't use, and the executor rejects them anyway in case the model asks
for one by name. Failed tool calls count toward the consecutive-failure
budget, so a model that keeps getting a tool wrong is stopped.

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

Run the agent with the default task (look up LAPTOP-001 and MONITOR-001
inventory, multiply the laptop quantity by 12, then divide by the monitor
quantity):

```bash
uv run agent-harness
```

Or give it your own task and limits:

```bash
uv run agent-harness "How many KEYBOARD-001 units are in stock?" --max-iterations 5 --max-seconds 60
```

While it runs, each execution event is logged as a JSON line. At the end it
prints the `AgentRunResult`: run ID, final state, termination reason, answer,
usage counters and duration.

### CLI options

| Option                      | Default  | Description                                    |
| --------------------------- | -------- | ---------------------------------------------- |
| `task`                      | see above| What the agent should do                       |
| `--think` / `--no-think`    | off      | Enable the model's thinking mode (Ollama)      |
| `--max-iterations`          | `10`     | Maximum model calls per run                    |
| `--max-tokens`              | `20000`  | Maximum input + output tokens across the run   |
| `--max-seconds`             | `180`    | Wall-clock limit for the whole run             |
| `--max-output-tokens`       | `HARNESS_MAX_OUTPUT_TOKENS` (6144) | Most tokens per model call, reasoning included |

The CLI also fixes the remaining budget limits at 20 tool calls, 3 identical
tool calls (same name and arguments), and 3 consecutive tool failures. Each
model call asks for at most `HARNESS_MAX_OUTPUT_TOKENS` (6,144) output
tokens, or fewer if the token budget or `HARNESS_CONTEXT_OUTPUT_RESERVE` is
lower. Reasoning models such as `qwen3:4b` spend part of that on thinking
before they answer, so with a much smaller limit they can run out mid-answer
and the run fails as `invalid_model_response` (`output_truncated`). Context window settings are in
[Configuration](#configuration).

## Web UI

A local chat page for the harness: send messages, watch each step as it
happens, and ask follow-up questions.

```bash
uv run agent-harness serve
```

Then open http://localhost:8000.

- **Live steps.** Each model call and tool call appears as it starts and
  finishes, with timings. Failed tool calls show in red with their error code.
- **Details on demand.** When a turn finishes, its tool calls (with
  arguments), tool results and the model's reasoning are listed as expandable
  steps, followed by the answer and its token usage and duration.
- **Follow-up questions.** Each conversation remembers its completed turns,
  so "now divide that by…" works. A turn that fails or is stopped isn't
  remembered. The model's reasoning isn't sent back on later turns, and the
  context engine drops the oldest turns when a conversation outgrows the
  context window. Conversations live in memory until the server restarts;
  **New chat** starts over.
- **Think** asks the model to reason before answering (slower). **Stop**
  cancels the run on the server too, so the model stops working.

| Option             | Default     | Description                                      |
| ------------------ | ----------- | ------------------------------------------------ |
| `--host`           | `127.0.0.1` | Address to listen on                             |
| `--port`           | `8000`      | Port to listen on                                |
| `--max-iterations` | `10`        | Maximum model calls per message                  |
| `--max-tokens`     | `40000`     | Maximum input + output tokens per message (earlier turns count as input) |
| `--max-seconds`    | `300`       | Wall-clock limit per message                     |

Model, context and web search settings come from `.env`, as for the CLI.

**Security.** The UI has no login. It listens on `127.0.0.1` by default, so
only this computer can reach it, and it rejects requests addressed to other
host names and POSTs from other websites, so a page open in your browser
can't drive the agent. Model output and search results are shown as plain
text (only `**bold**` and links are formatted), and a strict Content Security
Policy blocks scripts from anywhere but the server. Passing a non-local
`--host` lets anyone who can reach that address use the agent and its tools;
the server logs a warning when you do.

### Web UI API

The page uses a small JSON API, which other clients can use too:

| Method and path                               | Does |
| --------------------------------------------- | ---- |
| `GET /api/info`                               | Model name, offered tools and the per-message budget |
| `POST /api/conversations`                     | Start a conversation; returns `{id}` |
| `POST /api/conversations/{id}/messages`       | Body `{message, think}`. Streams server-sent events: one `event` per `ExecutionEvent`, then a `result` with the `AgentRunResult`, the run's `steps` and whether the turn was `remembered` (or an `error`) |
| `DELETE /api/conversations/{id}`              | Forget a conversation |

A conversation answers one message at a time; a second message sent while
one is running gets HTTP 409.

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
| `HARNESS_CONTEXT_WINDOW`  | `16384`                  | Model context window in tokens (min 512); also sent to Ollama as `num_ctx` |
| `HARNESS_CONTEXT_OUTPUT_RESERVE` | `6144`            | Most tokens kept free for the model's reply; reserve + safety margin must be smaller than the window |
| `HARNESS_MAX_OUTPUT_TOKENS` | `6144`                 | Most tokens the model may generate per call, reasoning included (CLI: `--max-output-tokens`) |
| `HARNESS_CONTEXT_SAFETY_MARGIN`  | `256`             | Extra tokens left free to absorb estimate error |
| `HARNESS_MAX_TOOL_OUTPUT_BYTES`  | `4096`            | Tool outputs larger than this (min 512) are compacted when context is tight |
| `HARNESS_ARTIFACT_ROOT`   | `.artifacts`             | Folder where compacted tool outputs are stored |
| `HARNESS_WEB_SEARCH_*`    | see [Web search](#web-search) | Search provider, endpoint, key and limits |

`.env` is git-ignored; keep real values there and only commit `.env.example`.

## Execution events

`RunEventPublisher` numbers each event within a run and hands it to an
`EventSink`. A failing sink is logged and ignored, so observability can never
break a run.

| Event                 | Data                                                        |
| --------------------- | ----------------------------------------------------------- |
| `run_started`         | none                                                        |
| `state_changed`       | `previous_state`, `current_state`                           |
| `inference_started`   | `iteration`, `message_count`, `remaining_tokens`            |
| `inference_completed` | `iteration`, `input_tokens`, `output_tokens`, `tool_call_count`, `finish_reason` |
| `tool_started`        | `call_id`, `tool_name`                                      |
| `tool_completed`      | `call_id`, `tool_name`, `duration_ms`, `success`            |
| `tool_failed`         | same as `tool_completed`, plus `error_code`                 |
| `context_prepared`    | `original_messages`, `selected_messages`, `original_estimated_tokens`, `selected_estimated_tokens`, `dropped_groups`, `compacted_outputs`, `summary_included` |
| `run_terminated`      | `state`, `reason`, `inference_calls`, `tool_calls`, `total_tokens`; for `invalid_model_response` also `detail`, `finish_reason`, `message_role`, `content_chars`, `content`, `thinking`, `tool_call_names` |

For an invalid model response, `detail` says what went wrong
(`unexpected_role`, `output_truncated`, `empty_answer` or
`invalid_tool_call_ids`), and `content` and `thinking` are cut to their
first and last 1,000 characters so the log stays readable.

Built-in sinks: `LoggingEventSink` (logs each event as JSON at INFO level, the
CLI default) and `InMemoryEventSink` (collects events in a list, for tests).
Any class with an `emit(event)` method can be used instead.

## Tools

### Built-in tools

| Tool             | Arguments                 | Permission       | Timeout |
| ---------------- | ------------------------- | ---------------- | ------- |
| `multiply`       | `a`, `b` (integers, ±1e9) | none             | 2 s     |
| `divide`         | `numerator`, `denominator`| none             | 2 s     |
| `percent_change` | `old_value`, `new_value`  | none             | 2 s     |
| `get_inventory`  | `sku` (1–50 chars)        | `inventory:read` | 5 s     |
| `web_search`     | `query` (1–400 chars), `max_results` (1–10, default 5); limits configurable | `web:search` | 10 s (configurable) |

`get_inventory` reads from a small in-memory table that stands in for a
database.

### Web search

`web_search` gives the model titles, URLs and snippets from a web search. The
search service behind it is a **provider** you choose in `.env`, so you can
switch services, or add new ones, without changing the agent.

| Provider  | Cost | Needs | Notes |
| --------- | ---- | ----- | ----- |
| `searxng` (default) | Free | A SearXNG container you run (one command, below) | Open-source metasearch; queries Google, Bing, DuckDuckGo and others for you. No API key. |
| `brave`   | Paid; monthly credit, card required | `HARNESS_WEB_SEARCH_API_KEY` | Hosted search with its own index. Check the [Brave dashboard](https://api-dashboard.search.brave.com) for current pricing. |
| `none`    | | | Turns web search off; the model never sees the tool. |

```mermaid
flowchart LR
    Tool["🔧 web_search tool<br/>same for every provider"]
    Env["⚙️ .env<br/><code>HARNESS_WEB_SEARCH_PROVIDER</code>"]
    Pick["providers.py<br/>name → backend"]
    Proto{{"WebSearchBackend<br/><code>search(query, max_results)</code>"}}

    SX["SearXNGBackend<br/>default · free"]
    BR["BraveSearchBackend<br/>needs an API key"]
    NEW["Your backend<br/>Tavily, …"]

    SXs[("Your SearXNG<br/>container")]
    BRs[("Brave Search API")]

    Env --> Pick
    Pick -- "builds one" --> Proto
    Tool == "searches through" ==> Proto
    Proto -.- SX --> SXs
    Proto -.- BR --> BRs
    Proto -.- NEW

    classDef tool fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef cfg fill:#e0e7ff,stroke:#4f46e5,color:#312e81
    classDef proto fill:#ffffff,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef impl fill:#fffbeb,stroke:#f59e0b,color:#78350f
    classDef future fill:#fffbeb,stroke:#f59e0b,color:#78350f,stroke-dasharray:4 3
    classDef ext fill:#f1f5f9,stroke:#64748b,color:#1e293b,stroke-dasharray:4 3

    class Tool tool
    class Env,Pick cfg
    class Proto proto
    class SX,BR impl
    class NEW future
    class SXs,BRs ext
```

When a provider is set, the CLI registers the tool and grants the
`web:search` permission. A provider that needs a key fails at startup if the
key is missing.

#### Run SearXNG locally (free)

Start a SearXNG container with the settings in
[`docker/searxng/settings.yml`](docker/searxng/settings.yml), which turn on
JSON output (off by default in SearXNG) and turn off its bot limiter (not
needed for a local instance). It listens only on `localhost`, and the secret
key is generated on the spot rather than stored in the repo:

```bash
docker run -d --name searxng -p 127.0.0.1:8888:8080 -e SEARXNG_SECRET="$(openssl rand -hex 32)" -v "$PWD/docker/searxng/settings.yml:/etc/searxng/settings.yml:ro" searxng/searxng
```

That's all: `searxng` is the default provider and
`http://localhost:8888/search` its default URL. Ask the agent something that
needs the web:

```bash
uv run agent-harness "Search the web for the latest Python release and summarize it."
```

Stop it later with `docker stop searxng`, and start it again with
`docker start searxng`. If SearXNG isn't running, each search fails as a tool
error that the model sees; the run itself carries on.

#### Switch to Brave

1. Sign up at the [Brave Search API dashboard](https://api-dashboard.search.brave.com),
   choose a plan, then open **API Keys** and click **Add API Key**.
2. In `.env` (git-ignored):

```
HARNESS_WEB_SEARCH_PROVIDER=brave
HARNESS_WEB_SEARCH_API_KEY=your-key
```

No code changes are needed. The key is held as a secret setting and never
appears in logs, events or error messages.

#### Results and limits

The tool returns `{query, results: [{title, url, snippet}]}`, the same shape
for every provider. Titles and snippets have HTML stripped and are
length-capped, duplicate URLs and results without an `http(s)` URL are
dropped, and errors never include the response body. It only searches: it
doesn't open result pages. Search results are untrusted web content, and the
tool description and system prompt both tell the model to treat them as data,
not instructions.

These settings work with any provider:

| Variable                                 | Default | Description |
| ---------------------------------------- | ------- | ----------- |
| `HARNESS_WEB_SEARCH_PROVIDER`            | `searxng` | `searxng`, `brave` or `none` |
| `HARNESS_WEB_SEARCH_URL`                 | provider's default | Search endpoint, such as your SearXNG address or a proxy; must be `http(s)` |
| `HARNESS_WEB_SEARCH_API_KEY`             | not set | Key for providers that need one (`brave`) |
| `HARNESS_WEB_SEARCH_TIMEOUT`             | `10.0`  | Seconds allowed for each search |
| `HARNESS_WEB_SEARCH_MAX_RESULTS`         | `10`    | Most results the model may ask for (1–20) |
| `HARNESS_WEB_SEARCH_DEFAULT_RESULTS`     | `5`     | Results returned when the model doesn't say; must be ≤ the max |
| `HARNESS_WEB_SEARCH_MAX_QUERY_CHARS`     | `400`   | Longest query accepted (1–400) |
| `HARNESS_WEB_SEARCH_MAX_TITLE_CHARS`     | `200`   | Title length cap (min 10) |
| `HARNESS_WEB_SEARCH_MAX_SNIPPET_CHARS`   | `500`   | Snippet length cap (min 10) |

The tool's argument schema is built from the limits, so the model sees the
real values, and an invalid combination stops the CLI at startup with a
validation error. The `web:search` permission name is fixed in code on
purpose, because the CLI grants it by that name.

#### Adding a search provider

Every provider implements one protocol, in `tools/web_search/base.py`:

```python
class WebSearchBackend(Protocol):
    async def search(self, query: str, max_results: int) -> list[SearchResult]: ...
```

To add one (Tavily, say):

1. Create `tools/web_search/tavily.py` with a `TavilyBackend` class that has
   that `search()` method. The helpers `get_json()` (HTTP with safe error
   messages) and `to_result()` (cleanup and length caps) in `base.py` do most
   of the work.
2. Add a factory to `PROVIDERS` in `tools/web_search/providers.py`:

```python
def _tavily(client: httpx.AsyncClient, options: ProviderOptions) -> WebSearchBackend:
    return TavilyBackend(client=client, api_key=options.api_key, config=options.config)


PROVIDERS = {"searxng": _searxng, "brave": _brave, "tavily": _tavily}
```

3. Set `HARNESS_WEB_SEARCH_PROVIDER=tavily` in `.env`.

The tool, runtime, settings and `bootstrap.py` don't change. In your own code or
tests you can also skip the registry and pass any object with that `search()`
method straight to `register_web_search_tools(registry, backend)`.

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


async def get_weather(
    args: WeatherArguments, context: ToolExecutionContext
) -> dict[str, str]:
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

4. Call your `register_*_tools(registry)` in `open_harness()` in
   `bootstrap.py`, and add the tool's permission, if it needs one, to the
   `permissions` set there. The CLI and the web UI both pick it up.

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

`AgentRuntime` receives its provider, tool registry, tool executor and event
sink through the constructor and never creates them:

```python
runtime = AgentRuntime(
    provider=provider,
    registry=registry,
    executor=executor,
    event_sink=LoggingEventSink(),
)
result = await runtime.run(task, user_id="local-developer", budget=ExecutionBudget())
```

Providers also receive their dependencies rather than building them:
`OllamaProvider` takes a ready-made `httpx.AsyncClient`, so the caller owns
timeouts, connection pooling and lifecycle (`async with`), and tests can pass a
client backed by `httpx.MockTransport`. It also accepts an optional `think`
flag for models that support Ollama's thinking mode (the model's reasoning is
kept on `Message.thinking`), and an optional `context_window`, sent to Ollama
as `num_ctx`. Some reasoning models, such as `qwen3` with thinking off, still
write their reasoning into the answer and end it with `</think>`; the provider
moves everything up to that tag into `Message.thinking`, so the answer holds
only the reply.

The context engine is built the same way: `ContextEngine` receives its
policy, `TokenEstimator`, `ToolOutputCompactor` (which receives an
`ArtifactStore`) and `Summarizer`, and each of those is a protocol or a small
class you can replace.

### Adding a provider

1. Create `src/agent_harness/models/<name>.py` with a class that implements
   `async def generate(self, request: ModelRequest) -> ModelResponse`.
2. Translate `ModelRequest` (messages, tools, temperature, max tokens) into the
   backend's API format, including assistant tool calls and `tool` messages.
3. Normalize the reply into a `ModelResponse`, filling `usage` (the runtime's
   token budget depends on it) and `metrics` where the backend reports them,
   and give every `ToolCall` a unique `id`.
4. Map failures to the errors in `models/errors.py`; the runtime turns any of
   them into a `failed` run with reason `model_error`.
5. Construct it in `Harness.runtime()` in `bootstrap.py` (or your own composition root) and inject it.

### Testing with a fake provider

Because of injection, the whole agent loop can be tested without a model
server, using a fake provider and an in-memory event sink:

```python
class FakeModelProvider:
    async def generate(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            provider="fake",
            model="test-model",
            message=Message(role=Role.ASSISTANT, content="ok"),
        )


registry = ToolRegistry()
sink = InMemoryEventSink()
runtime = AgentRuntime(
    provider=FakeModelProvider(),
    registry=registry,
    executor=ToolExecutor(registry),
    event_sink=sink,
)
result = await runtime.run("task", user_id="test")
assert result.state == AgentState.COMPLETED
```

See `tests/unit/test_agent.py` for scripted multi-step runs, budget stops and
event assertions.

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

`AgentRuntime` catches these and ends the run as `failed` / `model_error`
rather than raising. Tool failures don't raise either: they come back as a
`ToolResult` with `success=false` and one of the `ToolErrorCode` values shown
in the [pipeline diagram](#tool-execution-pipeline).

## Project layout

```
src/agent_harness/
├── main.py              # CLI entry point: agent-harness "task" and agent-harness serve
├── bootstrap.py         # Composition root: open_harness() builds and wires every dependency
├── config.py            # Settings loaded from HARNESS_* env vars / .env
├── server/
│   ├── app.py           # FastAPI app: chat API, host and origin checks, security headers
│   ├── conversations.py # In-memory conversations (history of completed turns)
│   ├── streaming.py     # QueueEventSink and run events → server-sent events
│   └── static/          # Chat page: index.html, app.js, styles.css (no build step)
├── runtime/
│   ├── agent.py         # AgentRuntime: the model ⇄ tools loop
│   ├── budgets.py       # BudgetController and BudgetExceeded
│   ├── events.py        # ExecutionEvent, EventSink, RunEventPublisher
│   ├── schemas.py       # AgentRun, AgentState, ExecutionBudget, AgentRunResult
│   └── tool_demo.py     # ToolCallingDemo: earlier two-call demo (not used by the CLI)
├── context/
│   ├── engine.py        # ContextEngine: fits each request into the context window
│   ├── grouping.py      # Pins system + task, groups tool calls with their results
│   ├── tokenizer.py     # TokenEstimator protocol, HeuristicTokenEstimator
│   ├── compaction.py    # ToolOutputCompactor: large outputs → artifact + preview
│   ├── artifacts.py     # ArtifactStore protocol, LocalArtifactStore
│   ├── summarizer.py    # Summarizer protocol, ExtractiveSummarizer
│   ├── schemas.py       # ContextPolicy, ContextStats, ContextResult
│   └── errors.py        # ContextWindowExceeded, InvalidConversation, ArtifactError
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
    ├── inventory.py     # get_inventory
    ├── web_search/
    │   ├── base.py      # web_search tool, WebSearchBackend protocol, config, shared helpers
    │   ├── providers.py # Provider registry: name → backend factory
    │   ├── searxng.py   # SearXNGBackend (default, free, self-hosted)
    │   └── brave.py     # BraveSearchBackend (API key)
    └── artifact_reader.py # ArtifactReader: paged reads from the artifact store (not registered as a tool yet)
tests/unit/              # Runtime, budgets, state, context, provider, tools and schema tests
docker/searxng/settings.yml  # Local SearXNG config for the default web search provider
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
