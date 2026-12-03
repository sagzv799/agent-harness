from pydantic import Field

from agent_harness.tools.registry import (
    ToolRegistry,
    ToolSpec,
)
from agent_harness.tools.schemas import (
    ToolArguments,
    ToolExecutionContext,
)


class PercentChangeArguments(ToolArguments):
    old_value: float = Field(
        description="Original (baseline) value. Must not be zero.",
        allow_inf_nan=False,
    )

    new_value: float = Field(
        description="New value to compare against the original.",
        allow_inf_nan=False,
    )


class MultiplyArguments(ToolArguments):
    a: int = Field(
        ge=-1_000_000_000,
        le=1_000_000_000,
        description="First integer",
    )

    b: int = Field(
        ge=-1_000_000_000,
        le=1_000_000_000,
        description="Second integer",
    )


class DivideArguments(ToolArguments):
    numerator: float = Field(
        description="Number to divide",
        allow_inf_nan=False,
    )

    denominator: float = Field(
        description="Number to divide by",
        allow_inf_nan=False,
    )


async def multiply(
    args: MultiplyArguments,
    context: ToolExecutionContext,
) -> int:

    return args.a * args.b


async def percent_change(
    args: PercentChangeArguments,
    context: ToolExecutionContext,
) -> float:

    if args.old_value == 0:
        raise ValueError("Percent change is undefined when old_value is zero")

    change = (args.new_value - args.old_value) / abs(args.old_value) * 100

    return round(change, 4)


async def divide(
    args: DivideArguments,
    context: ToolExecutionContext,
) -> float:

    if args.denominator == 0:
        raise ValueError("Cannot divide by zero")

    return args.numerator / args.denominator


def register_calculator_tools(
    registry: ToolRegistry,
) -> None:

    registry.register(
        ToolSpec(
            name="multiply",
            description=("Multiply two integers and return their exact product."),
            arguments_model=MultiplyArguments,
            handler=multiply,
            timeout_seconds=2.0,
        )
    )

    registry.register(
        ToolSpec(
            name="divide",
            description=(
                "Divide a numerator by a denominator. The denominator must not be zero."
            ),
            arguments_model=DivideArguments,
            handler=divide,
            timeout_seconds=2.0,
        )
    )

    registry.register(
        ToolSpec(
            name="percent_change",
            description=(
                "Calculate the percentage change from old_value to new_value. "
                "Positive means an increase, negative a decrease. "
                "old_value must not be zero."
            ),
            arguments_model=PercentChangeArguments,
            handler=percent_change,
            timeout_seconds=2.0,
        )
    )
