"""Stateful LangGraph chat with MemorySaver checkpointing and token streaming."""

import asyncio
import os
import sys

import httpx
from langchain_core.messages import AIMessageChunk, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from langchain_opengp import ChatOpenGP, OpenGPError


def build_chat_graph(model, *, system_prompt="You are a helpful, concise assistant."):
    async def chat_node(state: MessagesState):
        messages = [SystemMessage(content=system_prompt), *state["messages"]]
        reply = await model.ainvoke(messages)
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat_node)
    graph.add_edge(START, "chat")
    return graph.compile(checkpointer=MemorySaver())


async def stream_turn(app, user_text: str, config: dict):
    print(f"User: {user_text}")
    print("Assistant: ", end="", flush=True)
    async for chunk, metadata in app.astream(
        {"messages": [("user", user_text)]},
        config=config,
        stream_mode="messages",
    ):
        if isinstance(chunk, AIMessageChunk) and chunk.content and metadata.get("langgraph_node") == "chat":
            print(chunk.content, end="", flush=True)
    print("\n")


async def main():
    model_name = os.getenv("OPENGP_MODEL")
    if not model_name:
        print("Error: set OPENGP_MODEL before running this example.", file=sys.stderr)
        raise SystemExit(1)

    model = ChatOpenGP(
        model=model_name,
        base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"),
        temperature=0.0,
        max_tokens=512,
        enable_thinking=False,
    )
    try:
        model.check_connection()

        app = build_chat_graph(model)
        config = {"configurable": {"thread_id": "demo-session-1"}}

        await stream_turn(app, "My project is called OpenGP.", config)
        await stream_turn(app, "What is the name of my project?", config)
        await stream_turn(app, "Any guesses about the domain about my project?", config)
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"\nStreaming chat failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

