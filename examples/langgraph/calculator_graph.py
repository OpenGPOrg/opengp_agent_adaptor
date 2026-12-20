"""A small async LangGraph application with an explicit tool policy."""

import asyncio
import os

from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, ConfigDict, Field

from langchain_opengp import ChatOpenGP


class Factors(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    a: int = Field(ge=-10**9, le=10**9)
    b: int = Field(ge=-10**9, le=10**9)


@tool(args_schema=Factors)
async def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


class Run(MessagesState):
    turns: int
    calls: int


def build_agent(model, *, max_turns=5, max_calls=10, tool_timeout=10, max_bytes=4096):
    bound = model.bind_tools([multiply])
    executor = ToolNode([multiply], handle_tool_errors=False)

    async def respond(state: Run):
        turn = state.get("turns", 0) + 1
        if turn > max_turns:
            raise RuntimeError("Model turn limit reached")
        reply = await bound.ainvoke(state["messages"])
        return {"messages": [reply], "turns": turn}

    async def execute(state: Run):
        count = state.get("calls", 0) + 1
        if count > max_calls or state["turns"] >= max_turns:
            raise RuntimeError("Agent budget exhausted")
        call, = state["messages"][-1].tool_calls
        if call["name"] != multiply.name:
            raise PermissionError("Only multiply is allowed")
        Factors.model_validate(call["args"])
        async with asyncio.timeout(tool_timeout):
            result = await executor.ainvoke(state)
        if len(result["messages"][0].content.encode()) > max_bytes:
            raise RuntimeError("Tool output limit exceeded")
        return {**result, "calls": count}

    graph = StateGraph(Run)
    graph.add_node("model", respond)
    graph.add_node("tools", execute)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


async def main():
    model = ChatOpenGP(model=os.environ["OPENGP_MODEL"], tool_protocol="native",
                       base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"))
    model.check_connection()
    result = await build_agent(model).ainvoke(
        {"messages": [("user", "Use multiply to calculate 1500 times 25.")]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
