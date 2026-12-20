# ChatOpenGP Python API

[Documentation](README.md) · [Tool examples](agents.md) · [Troubleshooting](troubleshooting.md)

Import `ChatOpenGP` from `langchain_opengp`. It implements LangChain’s `BaseChatModel`. The core package needs Python 3.11+, LangChain Core, Pydantic and HTTPX. See [pyproject.toml](../pyproject.toml) for version ranges.

## Constructor

| Parameter | Default | Meaning |
| --- | --- | --- |
| `model` | Required | Nonempty model ID advertised by the running session |
| `base_url` | `http://127.0.0.1:8080/v1` | HTTP or HTTPS URL ending in `/v1`. Credentials, query strings and fragments are rejected. |
| `tool_protocol` | `"disabled"` | Choose `"native"` for structured functions on a compatible executor. |
| `temperature` | `0.0` | Nonnegative sampling temperature |
| `max_tokens` | `512` | Positive completion budget per invocation |
| `enable_thinking` | `None` | Omit the flag to preserve the server setting, or pass a boolean for supported templates. |
| `timeout` | `120` | Positive HTTP timeout in seconds for reads, writes and pool access |
| `connect_timeout` | `5` | Positive connection timeout in seconds |
| `api_key` | `None` | Optional bearer token for an authenticated gateway, excluded from model dumps |

The bundled scripts read `OPENGP_MODEL` and `OPENGP_BASE_URL`. The class takes explicit arguments. HTTPX uses `trust_env=False`, so ambient proxy settings are ignored. A stream can stay open across many reads. Set a separate deadline for the whole job.

## Methods

| Method | Result and behavior |
| --- | --- |
| `check_connection()` | Synchronous health dictionary. Checks status, advertised ID and distributed mode when native tools are enabled. Call explicitly at startup. |
| `invoke(input)` | One `AIMessage` from a prompt or conversation |
| `await ainvoke(input)` | Async equivalent |
| `stream(input)` | Iterator of `AIMessageChunk` objects |
| `astream(input)` | Async iterator of chunks |
| `bind_tools(tools, tool_choice="auto")` | A new runnable with bound schemas. The original instance remains unchanged. |

Pass `stop` as a list of strings. Per-call sampling options are `temperature`, `max_tokens`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed` and `enable_thinking`. Unknown generation options raise `ValueError`.

```python
import asyncio
import os
from langchain_opengp import ChatOpenGP

model = ChatOpenGP(model=os.environ["OPENGP_MODEL"], base_url=os.environ["OPENGP_BASE_URL"])
answer = model.invoke("Name a prime number.", max_tokens=64, seed=7)
print(answer.content, answer.usage_metadata)

for chunk in model.stream("Explain a prime number in one sentence."):
    print(chunk.content, end="", flush=True)

async def main():
    reply = await model.ainvoke("Give another example.")
    print(reply.content)
    async for chunk in model.astream("Count to three."):
        print(chunk.content, end="", flush=True)

asyncio.run(main())
```

Each call above is independent. Supply previous messages explicitly for follow-up questions.

## Messages and tools

Use string content with `SystemMessage`, `HumanMessage`, `AIMessage` and `ToolMessage`. Serialize structured results to text once. A tool result must immediately follow its assistant request and carry the matching `tool_call_id`. Missing, duplicate, orphaned and reused IDs fail validation.

Bind LangChain tools, typed callables, Pydantic models or compatible function dictionaries. Names must be unique and use letters, digits, underscores or hyphens. `None` and `"auto"` allow the model to select a function. `"none"` omits the schemas for that turn. The adapter supports several available functions and at most one call per assistant message. Forced tools, strict server-side schemas, parallel calls, media and text emulation are unsupported.

Read `reply.tool_calls` for dictionaries containing `name`, `args`, `id` and `type`. The adapter checks that the function is bound and the arguments form an object. Application code validates their types, values and permissions. See [agent development](agents.md).

## Response metadata and streaming

`response_metadata` includes `model_name` and `finish_reason`. For non-streaming completions the adapter maps available usage to `input_tokens`, `output_tokens` and `total_tokens`. It discards `reasoning_content`.

SSE comments are ignored. Text arrives incrementally. Tool fragments are collected at index zero and emitted only after a valid finish reason and `[DONE]`. Consume the complete stream before taking an action. A partial text response can precede an error. Cancelling an async stream closes the client connection. Server-side cancellation depends on the executor.

## Exceptions

Import adapter exceptions from `langchain_opengp`. `OpenGPError` is the common base. `ProtocolError` covers incompatible or malformed messages. `InferenceError` covers HTTP failures, server errors and incomplete generation. `ContextError` specializes `InferenceError` for context overflow. Catch it first if you plan to shorten history. HTTPX transport errors propagate separately. The adapter performs no automatic retries.
