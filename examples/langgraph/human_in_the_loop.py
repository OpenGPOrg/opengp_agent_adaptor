"""Human-in-the-loop LangGraph example pausing before tool execution."""

import asyncio
import os
import sys

import httpx
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, ConfigDict, Field

from langchain_opengp import ChatOpenGP, OpenGPError


class NoticeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    recipient: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=256)


@tool(args_schema=NoticeInput)
def send_notice(recipient: str, message: str) -> str:
    """Send a short notice to a recipient (simulated)."""
    return f"Notice delivered to {recipient}: {message}"


def build_approval_agent(model):
    bound = model.bind_tools([send_notice])
    executor = ToolNode([send_notice], handle_tool_errors=False)

    async def respond(state: MessagesState):
        reply = await bound.ainvoke(state["messages"])
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", respond)
    graph.add_node("tools", executor)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=MemorySaver(), interrupt_before=["tools"])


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

        agent = build_approval_agent(model)
        config = {"configurable": {"thread_id": "approval-1"}}

        # Step 1: Run until the graph interrupts before executing a tool.
        await agent.ainvoke(
            {"messages": [("user", "Send a notice to Alice saying the build passed.")]},
            config=config,
        )

        snapshot = agent.get_state(config)
        if not snapshot.next:
            print("Model answered directly:", snapshot.values["messages"][-1].content)
            return

        pending = snapshot.values["messages"][-1].tool_calls
        print("Pending tool call awaiting approval:", pending)
        answer = input("Approve execution? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            print("Aborted by user.")
            return

        # Step 2: Resume from the checkpoint by passing None as input.
        final = await agent.ainvoke(None, config=config)
        print("Final answer:", final["messages"][-1].content)
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"Approval agent failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

