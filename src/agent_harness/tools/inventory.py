import asyncio

from pydantic import Field

from agent_harness.tools.registry import (
    ToolRegistry,
    ToolSpec,
)
from agent_harness.tools.schemas import (
    ToolArguments,
    ToolExecutionContext,
)


class InventoryArguments(ToolArguments):
    sku: str = Field(
        min_length=1,
        max_length=50,
        description="Unique product SKU",
    )


INVENTORY = {
    "LAPTOP-001": 150,
    "MONITOR-001": 75,
    "KEYBOARD-001": 320,
}


async def get_inventory(
    args: InventoryArguments,
    context: ToolExecutionContext,
) -> dict[str, str | int | bool]:

    # Simulate an asynchronous database operation.
    await asyncio.sleep(0.1)

    quantity = INVENTORY.get(args.sku)

    if quantity is None:
        return {
            "sku": args.sku,
            "found": False,
        }

    return {
        "sku": args.sku,
        "found": True,
        "available_quantity": quantity,
    }


def register_inventory_tools(
    registry: ToolRegistry,
) -> None:

    registry.register(
        ToolSpec(
            name="get_inventory",
            description=(
                "Retrieve the available inventory "
                "quantity for a product SKU. "
                "Use when asked about stock availability."
            ),
            arguments_model=InventoryArguments,
            handler=get_inventory,
            permission="inventory:read",
            timeout_seconds=5.0,
        )
    )
