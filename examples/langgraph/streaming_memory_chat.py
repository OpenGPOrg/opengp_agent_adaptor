"""Stateful LangGraph chat with MemorySaver checkpointing and token streaming."""

import asyncio
import os

from langchain_core.messages import AIMessageChunk, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from langchain_opengp import ChatOpenGP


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
    model = ChatOpenGP(
        model=os.environ["OPENGP_MODEL"],
        base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"),
        temperature=0.0,
        max_tokens=256,
    )
    model.check_connection()

    app = build_chat_graph(model)
    config = {"configurable": {"thread_id": "demo-session-1"}}

    await stream_turn(app, "My project is called OpenGP.", config)
    await stream_turn(app, "What is the name of my project?", config)


if __name__ == "__main__":
    asyncio.run(main())
