"""Multi-tool LangGraph agent with per-tool schemas and an explicit policy."""

import asyncio
import json
import os
import sys
from typing import Literal

import httpx
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, ConfigDict, Field

from langchain_opengp import ChatOpenGP, OpenGPError, ProtocolError


class TemperatureInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: float = Field(ge=-273.15, le=1e6)
    from_unit: Literal["C", "F"]
    to_unit: Literal["C", "F"]


class OrderLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    order_id: str = Field(min_length=3, max_length=32, pattern=r"^[A-Z0-9-]+$")


class DiscountInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    price: float = Field(gt=0, le=1e7)
    percent: float = Field(ge=0, le=90)


_ORDERS = {
    "ORD-101": {"status": "shipped", "total": 120.0, "currency": "USD"},
    "ORD-202": {"status": "processing", "total": 45.5, "currency": "USD"},
}


@tool(args_schema=TemperatureInput)
def convert_temperature(value: float, from_unit: Literal["C", "F"], to_unit: Literal["C", "F"]) -> str:
    """Convert a temperature between Celsius (C) and Fahrenheit (F)."""
    if from_unit == to_unit:
        result = value
    elif from_unit == "C":
        result = value * 9.0 / 5.0 + 32.0
    else:
        result = (value - 32.0) * 5.0 / 9.0
    return f"{result:.2f} {to_unit}"


@tool(args_schema=OrderLookupInput)
def lookup_order(order_id: str) -> str:
    """Look up a sample order's status and total by order ID."""
    order = _ORDERS.get(order_id)
    if not order:
        return json.dumps({"order_id": order_id, "found": False})
    return json.dumps({"order_id": order_id, "found": True, **order})


@tool(args_schema=DiscountInput)
def calculate_discount(price: float, percent: float) -> str:
    """Calculate the discounted price given an original price and discount percentage."""
    final_price = price * (1.0 - percent / 100.0)
    return f"{final_price:.2f}"


_SCHEMAS = {
    convert_temperature.name: TemperatureInput,
    lookup_order.name: OrderLookupInput,
    calculate_discount.name: DiscountInput,
}


class AgentState(MessagesState):
    turns: int
    calls: int


_SYSTEM_PROMPT = (
    "You are a helpful assistant. When calling a tool, use the exact tool name: "
    "convert_temperature, lookup_order, or calculate_discount."
)


def build_agent(
    model,
    *,
    max_turns=6,
    max_calls=4,
    tool_timeout=10,
    max_bytes=4096,
    max_protocol_retries=2,
):
    tools = [convert_temperature, lookup_order, calculate_discount]
    bound = model.bind_tools(tools)
    executor = ToolNode(tools, handle_tool_errors=False)

    async def respond(state: AgentState):
        turn = state.get("turns", 0) + 1
        if turn > max_turns:
            raise RuntimeError("Model turn limit reached")
        messages = [SystemMessage(content=_SYSTEM_PROMPT), *state["messages"]]
        for attempt in range(max_protocol_retries + 1):
            try:
                kwargs = {"temperature": 0.2} if attempt > 0 else {}
                reply = await bound.ainvoke(messages, **kwargs)
                return {"messages": [reply], "turns": turn}
            except ProtocolError:
                if attempt == max_protocol_retries:
                    raise

    async def execute(state: AgentState):
        count = state.get("calls", 0) + 1
        if count > max_calls or state["turns"] >= max_turns:
            raise RuntimeError("Agent budget exhausted")
        call, = state["messages"][-1].tool_calls
        schema = _SCHEMAS.get(call["name"])
        if schema is None:
            raise PermissionError(f"Tool {call['name']!r} is not allowed")
        schema.model_validate(call["args"])
        async with asyncio.timeout(tool_timeout):
            result = await executor.ainvoke(state)
        if len(result["messages"][0].content.encode()) > max_bytes:
            raise RuntimeError("Tool output limit exceeded")
        return {**result, "calls": count}

    graph = StateGraph(AgentState)
    graph.add_node("model", respond)
    graph.add_node("tools", execute)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


async def main():
    model_name = os.getenv("OPENGP_MODEL")
    if not model_name:
        print("Error: set OPENGP_MODEL before running this example.", file=sys.stderr)
        raise SystemExit(1)

    model = ChatOpenGP(
        model=model_name,
        base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"),
        tool_protocol="native",
        enable_thinking=False,
    )
    try:
        model.check_connection()
        agent = build_agent(model)
        prompt = (
            "Look up order ORD-101, then calculate its final price if a 15% discount is applied."
        )
        result = await agent.ainvoke({"messages": [("user", prompt)]})
        print("Turns:", result.get("turns"), "Calls:", result.get("calls", 0))
        print("Answer:", result["messages"][-1].content)
    except (OpenGPError, httpx.HTTPError, RuntimeError, PermissionError) as exc:
        print(f"Multi-tool agent failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

