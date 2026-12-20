"""Multi-node LangGraph workflow with conditional routing (no tools required)."""

import asyncio
import os
import sys
from typing import Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from langchain_opengp import ChatOpenGP, OpenGPError


class WorkflowState(TypedDict):
    query: str
    route: Literal["quick", "detailed"]
    answer: str


def build_router_graph(model):
    async def classify(state: WorkflowState):
        prompt = (
            "Classify the user request as either 'quick' (simple fact or greeting) "
            "or 'detailed' (explanation, comparison, or step-by-step guide). "
            "Reply with only one word: quick or detailed."
        )
        reply = await model.ainvoke(
            [SystemMessage(content=prompt), HumanMessage(content=state["query"])],
            max_tokens=128,
        )
        text = reply.content.strip().lower()
        route: Literal["quick", "detailed"] = "detailed" if "detailed" in text else "quick"
        return {"route": route}

    async def quick_answer(state: WorkflowState):
        reply = await model.ainvoke(
            [
                SystemMessage(content="Answer in one short sentence."),
                HumanMessage(content=state["query"]),
            ],
            max_tokens=128,
        )
        return {"answer": reply.content}

    async def detailed_answer(state: WorkflowState):
        reply = await model.ainvoke(
            [
                SystemMessage(content="Provide a clear, structured 3-bullet explanation."),
                HumanMessage(content=state["query"]),
            ],
            max_tokens=384,
        )
        return {"answer": reply.content}

    def pick_branch(state: WorkflowState) -> Literal["quick_answer", "detailed_answer"]:
        return "detailed_answer" if state["route"] == "detailed" else "quick_answer"

    graph = StateGraph(WorkflowState)
    graph.add_node("classify", classify)
    graph.add_node("quick_answer", quick_answer)
    graph.add_node("detailed_answer", detailed_answer)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", pick_branch)
    graph.add_edge("quick_answer", END)
    graph.add_edge("detailed_answer", END)
    return graph.compile()


async def main():
    model_name = os.getenv("OPENGP_MODEL")
    if not model_name:
        print("Error: set OPENGP_MODEL before running this example.", file=sys.stderr)
        raise SystemExit(1)

    model = ChatOpenGP(
        model=model_name,
        base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"),
        max_tokens=512,
        enable_thinking=False,
    )
    try:
        model.check_connection()
        app = build_router_graph(model)
        for query in (
            "What is the capital of France?",
            "Explain how TCP handshakes work and why they matter.",
        ):
            result = await app.ainvoke({"query": query})
            print(f"Query: {query}")
            print(f"Route: {result['route']}")
            print(f"Answer:\n{result['answer']}\n")
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"Router example failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

