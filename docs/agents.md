# Tool calling and LangGraph

[Documentation](README.md) · [API](api.md) · [Protocol](architecture.md)

## One tool call without a graph

Run this example after setting the two environment variables in the [quick start](../README.md). It deliberately handles one request for a read-only tool. It returns control to the caller if the model asks for another tool.

```python
import os
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_opengp import ChatOpenGP

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

model = ChatOpenGP(
    base_url=os.environ["OPENGP_BASE_URL"],
    model=os.environ["OPENGP_MODEL"],
    tool_protocol="native",
    temperature=0,
    max_tokens=512,
)
model.check_connection()
bound = model.bind_tools([multiply])
history = [("user", "Use multiply to calculate 1500 times 25.")]
reply = bound.invoke(history)
if reply.tool_calls:
    call, = reply.tool_calls
    result = multiply.invoke(call["args"])
    history.extend([reply, ToolMessage(content=str(result), tool_call_id=call["id"])])
    reply = bound.invoke(history)
if reply.tool_calls:
    raise RuntimeError("A second tool turn needs a policy decision")
print(reply.content)
```

## Run a graph

The [calculator](../examples/langgraph/calculator_graph.py) uses a model node and a tool node. From `agentic-adapter/` run `python examples/langgraph/calculator_graph.py` or reuse the example graph in an application.

```python
import asyncio
import os
from examples.langgraph.calculator_graph import build_agent
from langchain_opengp import ChatOpenGP

model = ChatOpenGP(
    model=os.environ["OPENGP_MODEL"],
    base_url=os.environ["OPENGP_BASE_URL"],
    tool_protocol="native",
)
model.check_connection()
agent = build_agent(model, max_turns=5, max_calls=3, tool_timeout=10)
state = asyncio.run(agent.ainvoke({
    "messages": [("user", "Use multiply to calculate 1500 times 25.")]
}))
print(state.get("calls", 0), state["messages"][-1].content)
```

A successful tool run has an assistant request, a matching tool result containing `37500`, and a final answer. Check `calls` because a model can also answer directly. The example module lives in the source tree. The package itself exports the model and error classes.

## Execution policy

The model node increments the turn counter and calls `bound.ainvoke`. LangGraph’s `tools_condition` routes an ordinary answer to the end. For a call, the tool node checks the budget and function name, validates the arguments, runs `ToolNode` and appends the result before returning to the model.

| Example setting | Default | Effect |
| --- | --- | --- |
| `max_turns` | 5 | Counts model invocations. A tool request on the last turn fails so there is always room for a final answer. |
| `max_calls` | 10 | Independent upper bound. Five turns permit at most four executions with this graph. |
| `tool_timeout` | 10 seconds | Cancels the awaited tool operation on timeout. Blocking external work may need separate isolation. |
| `max_bytes` | 4096 | Rejects oversized UTF-8 results before feeding them back. |
| `Factors` | Two strict integers | Allows only `a` and `b`, each between −1 billion and 1 billion inclusive. |

## More examples

Additional scripts in `examples/` exercise different parts of the adapter and LangGraph integration using local, offline-safe tools:

| Example | Purpose | Requires `tool_protocol="native"` |
| --- | --- | --- |
| [basic_chat.py](../examples/basic_chat.py) | Sync `invoke`, token `stream`, sampling options and multi-turn history | No |
| [calculator_graph.py](../examples/langgraph/calculator_graph.py) | Single-tool LangGraph `ToolNode` with strict Pydantic validation and budgets | Yes |
| [multi_tool_agent.py](../examples/langgraph/multi_tool_agent.py) | Multiple bound tools (`convert_temperature`, `lookup_order`, `calculate_discount`) with per-tool schema policy | Yes |
| [streaming_memory_chat.py](../examples/langgraph/streaming_memory_chat.py) | Multi-turn conversation with `MemorySaver` checkpointing and `astream(..., stream_mode="messages")` | No |
| [human_in_the_loop.py](../examples/langgraph/human_in_the_loop.py) | `MemorySaver` with `interrupt_before=["tools"]` to approve a tool call before execution | Yes |
| [conditional_router.py](../examples/langgraph/conditional_router.py) | Multi-node classification and conditional branching workflow | No |
| [chatbot_ui.py](../examples/langgraph/chatbot_ui.py) | Browser chat UI with sliding-window memory, SQLite note tools (`save_note`, `read_notes`, `delete_note`), `calculate` and `get_current_time` | Yes |

Run any example from `agentic-adapter/` with `OPENGP_MODEL` (and `OPENGP_BASE_URL` if not `http://127.0.0.1:8080/v1`) set:

```sh
python examples/langgraph/multi_tool_agent.py
```

## Add an application tool

1. Define a typed function with a clear docstring and a strict input schema. Keep credentials in application code.
2. Pass the same allowed tools to `bind_tools` and `ToolNode`. Replace the example’s multiplication-only name check and schema validation with a per-tool policy.
3. Authorize the current user and resource before execution. Require confirmation for consequential changes. Treat model arguments and returned text as untrusted.
4. Send a text result with the original call ID. Keep completed call/result pairs together when trimming history.
5. For writes, persist the outcome with an application operation ID before resuming inference. A retry may generate a different call ID. Add a checkpointer if conversations must survive process restarts.

The example propagates validation and tool failures. Applications can catch them at the graph boundary, record a redacted error and decide whether to stop or recover.
