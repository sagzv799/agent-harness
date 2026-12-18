"use strict";

// Everything the model or a tool returns is untrusted: it is only ever
// inserted with textContent / createTextNode, never as HTML.

const chat = document.getElementById("chat");
const empty = document.getElementById("empty");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const sendButton = document.getElementById("send");
const stopButton = document.getElementById("stop");
const thinkBox = document.getElementById("think");
const newChatButton = document.getElementById("new-chat");

let conversationId = null;
let controller = null;

const REASONS = {
  completed: "Completed",
  max_iterations: "Stopped: reached the limit on model calls",
  max_tool_calls: "Stopped: reached the limit on tool calls",
  token_budget_exceeded: "Stopped: reached the token budget",
  time_budget_exceeded: "Stopped: ran out of time",
  repeated_tool_call: "Stopped: the model kept repeating the same tool call",
  too_many_tool_failures: "Stopped: too many tool calls failed in a row",
  context_window_exceeded: "Stopped: the conversation no longer fits the model's context window",
  model_error:
    "Failed: couldn't get a reply from the model. Check that Ollama is running and that the model in HARNESS_MODEL_NAME is pulled.",
  invalid_model_response: "Failed: the model's reply was unusable (for example cut off)",
  invalid_conversation: "Failed: the conversation history was invalid",
  artifact_error: "Failed: couldn't store a large tool result",
  internal_error: "Failed: unexpected error in the harness",
  cancelled: "Stopped",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function scrollToBottom() {
  chat.scrollTop = chat.scrollHeight;
}

// Plain text with http(s) links made clickable, built from text nodes only.
function linkified(text) {
  const fragment = document.createDocumentFragment();
  const pattern = /https?:\/\/[^\s<>"'`]+/g;
  let last = 0;

  for (const match of text.matchAll(pattern)) {
    let url = match[0];
    const trailing = url.match(/[.,;:!?)\]]+$/);
    if (trailing) url = url.slice(0, -trailing[0].length);

    fragment.append(document.createTextNode(text.slice(last, match.index)));

    const link = el("a", null, url);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    fragment.append(link);

    last = match.index + url.length;
  }

  fragment.append(document.createTextNode(text.slice(last)));
  return fragment;
}

// Answer text: **bold** and clickable links, still built from text nodes only.
function formatted(text) {
  const fragment = document.createDocumentFragment();
  const parts = text.split(/\*\*(.+?)\*\*/gs);

  parts.forEach((part, index) => {
    if (index % 2 === 1) {
      const strong = el("strong");
      strong.append(linkified(part));
      fragment.append(strong);
    } else {
      fragment.append(linkified(part));
    }
  });

  return fragment;
}

function pretty(text) {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

function seconds(ms) {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

// --- one agent turn -----------------------------------------------------------

class AgentTurn {
  constructor() {
    this.root = el("article", "turn-agent");
    this.progress = el("div", "progress");
    this.steps = el("div", "steps");
    this.answer = el("div", "answer");
    this.root.append(this.progress, this.steps, this.answer);

    this.lines = new Map();
    this.inferenceStart = null;

    this.addLine("start", "Starting…", "running");
  }

  addLine(key, text, state) {
    const line = el("div", `progress-line ${state}`);
    line.append(el("span", "dot"), el("span", "what", text), el("span", "when"));
    this.progress.append(line);
    this.lines.set(key, line);
    scrollToBottom();
    return line;
  }

  updateLine(key, text, state, when) {
    const line = this.lines.get(key);
    if (!line) return;
    line.className = `progress-line ${state}`;
    if (text) line.querySelector(".what").textContent = text;
    if (when) line.querySelector(".when").textContent = when;
  }

  onEvent(event) {
    const data = event.data;

    switch (event.type) {
      case "run_started":
        this.updateLine("start", "Started", "ok");
        break;

      case "context_prepared":
        if (data.dropped_groups || data.compacted_outputs) {
          const parts = [];
          if (data.dropped_groups) parts.push(`left out ${data.dropped_groups} older part(s)`);
          if (data.compacted_outputs) parts.push(`shortened ${data.compacted_outputs} large tool result(s)`);
          if (data.summary_included) parts.push("added a summary");
          this.addLine(`ctx-${event.sequence}`, `Fitting the context window: ${parts.join(", ")}`, "ok");
        }
        break;

      case "inference_started":
        this.inferenceStart = Date.parse(event.timestamp);
        this.addLine(`inf-${data.iteration}`, `Model is working (call ${data.iteration})…`, "running");
        break;

      case "inference_completed": {
        const took = this.inferenceStart ? seconds(Date.parse(event.timestamp) - this.inferenceStart) : "";
        const what = data.tool_call_count
          ? `Model chose ${data.tool_call_count} tool call(s)`
          : "Model wrote its reply";
        this.updateLine(`inf-${data.iteration}`, `${what} · ${data.output_tokens} tokens`, "ok", took);
        break;
      }

      case "tool_started":
        this.addLine(`tool-${data.call_id}`, `Running ${data.tool_name}…`, "running");
        break;

      case "tool_completed":
        this.updateLine(`tool-${data.call_id}`, `Ran ${data.tool_name}`, "ok", seconds(data.duration_ms));
        break;

      case "tool_failed":
        this.updateLine(
          `tool-${data.call_id}`,
          `${data.tool_name} failed (${data.error_code})`,
          "failed",
          seconds(data.duration_ms),
        );
        break;

      default:
        break;
    }
  }

  addStep(title, label, body) {
    const details = el("details", "step");
    const summary = el("summary");
    summary.append(document.createTextNode(`${title} `), el("strong", null, label));
    details.append(summary, el("pre", null, body));
    this.steps.append(details);
  }

  onResult(payload) {
    const { result, steps, remembered } = payload;

    for (const line of this.lines.values()) {
      if (line.classList.contains("running")) line.className = "progress-line failed";
    }

    for (const step of steps) {
      if (step.role === "assistant") {
        if (step.thinking) this.addStep("Reasoning", "thinking", step.thinking);
        for (const call of step.tool_calls || []) {
          this.addStep("Tool call", call.name, JSON.stringify(call.arguments, null, 2));
        }
      } else if (step.role === "tool") {
        this.addStep("Tool result", step.tool_name || "tool", pretty(step.content || ""));
      }
    }

    if (result.answer) this.answer.append(formatted(result.answer));

    if (result.state !== "completed") {
      const notice = el("div", "notice", REASONS[result.termination_reason] || result.termination_reason);
      if (!remembered) {
        notice.append(
          el("div", null, "This turn wasn't added to the conversation, so follow-up questions won't see it."),
        );
      }
      this.root.append(notice);
    }

    const usage = result.usage;
    this.root.append(
      el(
        "div",
        "meta",
        [
          `${usage.inference_calls} model call(s)`,
          `${usage.tool_calls} tool call(s)`,
          `${(usage.input_tokens + usage.output_tokens).toLocaleString()} tokens`,
          seconds(result.duration_seconds * 1000),
        ].join(" · "),
      ),
    );

    scrollToBottom();
  }

  fail(message, warn = false) {
    for (const line of this.lines.values()) {
      if (line.classList.contains("running")) line.className = "progress-line failed";
    }
    this.root.append(el("div", warn ? "notice warn" : "notice", message));
    scrollToBottom();
  }
}

// --- server calls -----------------------------------------------------------------

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      detail = (await response.json()).detail || detail;
    } catch {
      // keep the status text
    }
    throw new Error(detail);
  }

  return response;
}

async function newConversation() {
  const response = await api("/api/conversations", { method: "POST" });
  conversationId = (await response.json()).id;
}

async function loadInfo() {
  try {
    const info = await (await api("/api/info")).json();
    document.getElementById("model").textContent = info.model;
    const tools = document.getElementById("tools");
    tools.replaceChildren(...info.tools.map((name) => el("span", "chip", name)));
  } catch {
    document.getElementById("model").textContent = "server unavailable";
  }
}

// Read a server-sent event stream from a fetch response.
async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;

    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);

      let type = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) type = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield { type, data: JSON.parse(data) };
    }
  }
}

function setBusy(busy) {
  sendButton.hidden = busy;
  stopButton.hidden = !busy;
  input.disabled = busy;
  newChatButton.disabled = busy;
}

async function send(text) {
  empty.hidden = true;

  const userTurn = el("div", "turn-user");
  userTurn.append(el("div", "bubble-user", text));
  chat.append(userTurn);

  const turn = new AgentTurn();
  chat.append(turn.root);
  scrollToBottom();

  setBusy(true);
  controller = new AbortController();
  let finished = false;

  try {
    if (!conversationId) await newConversation();

    const response = await api(`/api/conversations/${conversationId}/messages`, {
      method: "POST",
      body: JSON.stringify({ message: text, think: thinkBox.checked }),
      signal: controller.signal,
    });

    for await (const message of readEvents(response)) {
      if (message.type === "event") turn.onEvent(message.data);
      else if (message.type === "result") {
        turn.onResult(message.data);
        finished = true;
      } else if (message.type === "error") {
        turn.fail(message.data.message);
        finished = true;
      }
    }

    if (!finished) turn.fail("The connection closed before the agent finished.");
  } catch (error) {
    if (error.name === "AbortError") turn.fail("Stopped. This turn wasn't added to the conversation.", true);
    else turn.fail(`Couldn't send the message: ${error.message}`);
  } finally {
    controller = null;
    setBusy(false);
    input.focus();
  }
}

// --- wiring -----------------------------------------------------------------------

function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || controller) return;
  input.value = "";
  autosize();
  send(text);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

input.addEventListener("input", autosize);

stopButton.addEventListener("click", () => controller?.abort());

newChatButton.addEventListener("click", async () => {
  const old = conversationId;
  conversationId = null;
  chat.replaceChildren(empty);
  empty.hidden = false;
  input.focus();
  if (old) {
    try {
      await api(`/api/conversations/${old}`, { method: "DELETE" });
    } catch {
      // already gone
    }
  }
});

for (const button of document.querySelectorAll(".suggestion")) {
  button.addEventListener("click", () => {
    input.value = button.textContent;
    form.requestSubmit();
  });
}

loadInfo();
input.focus();
