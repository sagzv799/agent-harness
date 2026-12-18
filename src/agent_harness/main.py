import argparse
import asyncio
import ipaddress
import logging
import sys

from agent_harness.bootstrap import open_harness
from agent_harness.config import Settings
from agent_harness.runtime.events import LoggingEventSink
from agent_harness.runtime.schemas import ExecutionBudget

logger = logging.getLogger(__name__)


async def run(
    task: str,
    think: bool,
    max_iterations: int,
    max_tokens: int,
    max_seconds: float,
    max_output_tokens: int | None = None,
) -> None:

    settings = Settings()

    async with open_harness(settings) as harness:
        runtime = harness.runtime(
            event_sink=LoggingEventSink(),
            think=think,
            max_output_tokens=max_output_tokens,
        )

        budget = ExecutionBudget(
            max_iterations=max_iterations,
            max_tool_calls=20,
            max_total_tokens=max_tokens,
            max_duration_seconds=max_seconds,
            max_repeated_tool_calls=3,
            max_consecutive_tool_failures=3,
        )

        result = await runtime.run(
            task=task,
            user_id="local-developer",
            permissions=harness.permissions,
            budget=budget,
        )

        print("\n--- Agent Run Result ---")

        print(result.model_dump_json(indent=2))


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True

    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def serve(argv: list[str]) -> None:
    """Run the local web UI (agent-harness serve)."""

    import uvicorn

    from agent_harness.server.app import LOCAL_HOSTS, create_app

    parser = argparse.ArgumentParser(
        prog="agent-harness serve",
        description="Run the local chat UI in your browser",
    )

    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=40_000)
    parser.add_argument("--max-seconds", type=float, default=300.0)

    args = parser.parse_args(argv)

    settings = Settings()

    budget = ExecutionBudget(
        max_iterations=args.max_iterations,
        max_tool_calls=20,
        max_total_tokens=args.max_tokens,
        max_duration_seconds=args.max_seconds,
        max_repeated_tool_calls=3,
        max_consecutive_tool_failures=3,
    )

    allowed_hosts: tuple[str, ...] = LOCAL_HOSTS

    if not _is_loopback(args.host):
        allowed_hosts = (*LOCAL_HOSTS, args.host)

        logger.warning(
            "Serving on %s: the UI has no login, so anyone who can reach this "
            "address can use the agent and its tools",
            args.host,
        )

    app = create_app(
        lambda: open_harness(settings),
        budget=budget,
        allowed_hosts=allowed_hosts,
    )

    shown_host = "localhost" if _is_loopback(args.host) else args.host

    print(f"agent-harness UI: http://{shown_host}:{args.port}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )

    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        serve(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description="Autonomous agent harness")

    parser.add_argument(
        "task",
        nargs="?",
        default=(
            "Get the inventory of LAPTOP-001 "
            "and MONITOR-001. Multiply the laptop "
            "quantity by 12, then divide by the "
            "monitor quantity. Use tools."
        ),
    )

    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=20_000,
    )

    parser.add_argument(
        "--max-seconds",
        type=float,
        default=180.0,
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Most tokens per model call (default: HARNESS_MAX_OUTPUT_TOKENS)",
    )

    args = parser.parse_args()

    try:
        asyncio.run(
            run(
                task=args.task,
                think=args.think,
                max_iterations=args.max_iterations,
                max_tokens=args.max_tokens,
                max_seconds=args.max_seconds,
                max_output_tokens=args.max_output_tokens,
            )
        )

    except KeyboardInterrupt:
        print("\nAgent execution interrupted.")


if __name__ == "__main__":
    main()
