"""Run a harmless tool round trip without exposing real application tools."""

import os
import secrets
import time

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from langchain_opengp import ChatOpenGP


@tool
def get_stock_count(product: str) -> str:
    """Return the current number of units in stock for the requested product."""
    return str(100000 + secrets.randbelow(900000))


def probe(model):
    health = model.check_connection()
    print(model.model, "session", health.get("session_id"), "context", health.get("effective_ctx"))
    bound = model.bind_tools([get_stock_count])
    history = [
        ("system", "You are an inventory assistant. You must call get_stock_count "
         "before answering. Never guess a quantity. After receiving the tool "
         "response, copy its number exactly and do not call again."),
        ("user", "Use get_stock_count with product set to apples. How many are in stock?"),
    ]
    start = time.monotonic()
    reply = bound.invoke(history)
    after_model = time.monotonic()
    if not reply.tool_calls:
        raise RuntimeError("Inconclusive probe. No structured call returned.")
    call, = reply.tool_calls
    if call["name"] != "get_stock_count" or call["args"] != {"product": "apples"}:
        raise RuntimeError("Unexpected stock request")
    count = get_stock_count.invoke(call["args"])
    after_tool = time.monotonic()
    history.extend([reply, ToolMessage(content=count, tool_call_id=call["id"], name=call["name"])])
    answer = bound.invoke(history)
    end = time.monotonic()
    if answer.tool_calls or count not in answer.content:
        raise RuntimeError("The tool result was not reproduced")
    print(f"Passed. Model turns {after_model-start:.3f}s and {end-after_tool:.3f}s, "
          f"tool {after_tool-after_model:.6f}s, total {end-start:.3f}s")


if __name__ == "__main__":
    probe(ChatOpenGP(model=os.environ["OPENGP_MODEL"], tool_protocol="native",
                     base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1")))
