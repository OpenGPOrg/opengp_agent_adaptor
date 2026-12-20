# Agentic applications on OpenGP

> **Original design proposal.** The current adapter uses HTTPX and targets the executor in `opengp_dis_libp2p` at `cfedfeb`. Streaming is implemented. The proposed `qwen_text` fallback and hosted agent service are outside version 0.1.0. See the [current API](api.md) and [verification status](testing.md) before deploying.

## Recommendation

Build **`langchain_opengp.ChatOpenGP`** as an independent Python package in `agentic-adapter/`. Give applications the familiar [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama) interface. A model invocation makes **one** request to the OpenGP distributed head. It returns an assistant message that may request tools. LangGraph decides what happens next.

Start with the distributed head on `OpenGP_DIS` at `origin/feat/libp2p` and one verified Qwen GGUF. That branch already implements the model-facing tool protocol. The first deliverable is a two-turn calculator example running across the distributed pipeline **without modifying either inference repository**. If deployment must stay on `main` or the MoE branch, use the explicit text protocol described below or arrange a separate port of the existing server support.

## What the branches support

These findings come from source inspection of locally available Git refs. Remote refresh was unavailable. Treat the commits as reproducible targets, with runtime compatibility still to be tested.

| Repository and revision | Evidence | Adapter decision |
| --- | --- | --- |
| `OpenGP_DIS` · `origin/feat/libp2p` (`6ef931f`) | `DistributedExecutor::run_head_server` reads tools, assistant calls and tool results. It emits structured calls in JSON and SSE. | First native integration target. The local branch at `6428fff` also has tool code but trails this ref. |
| `OpenGP_DIS` · `origin/fix/mac-vsi-p2p` (`82982dc`) | Distributed executor also returns structured calls and uses the tool parser. | Run the same contract tests before claiming compatibility. |
| `OpenGP_DIS` · `main` (`b8634b6`), `feat/moe-inference-support` (`b3b081d`), `perf/optimization-implementation` (`cff3539`) | Head accepts chat messages but extracts role and text only. The tool fields would be lost. | Plain chat by default. Model architecture support and HTTP tool support are separate. |
| `OpenGP_DIS` standalone server, including the libp2p ref | `src/server/main_server.cpp` has a separate chat handler without the distributed tool path. | Starting the standalone binary from the right branch is insufficient. |
| `Inference-System` · `main` (`459f59f`) and `feat/openai-server` (`5422d55`) | Standalone server exposes chat completions. No equivalent structured tool handler found in the available branches. | Secondary text-only test target. |

Inspect the relevant files without switching the working tree.

```sh
# From the workspace root
git -C OpenGP_DIS show 6ef931f:src/distributed/executor.cpp
git -C OpenGP_DIS show 6ef931f:src/perception/prompt_template.cpp
git -C OpenGP_DIS show 6ef931f:src/server/tool_parser.cpp
git -C OpenGP_DIS diff b8634b6 6ef931f -- src/distributed/executor.cpp
```

## Where the agent lives

The [technical design](../OpenGP_Agentic_AI_and_Tool_Calling_Technical_Design.pdf) separates inference and the agent runtime. Use established framework components for the runtime so applications can bring their own graphs, tools and state stores.

```text
Application / LangGraph
    model node ──► ChatOpenGP ──HTTP──► OpenGP head ──► inference workers
        ▲               │                    │
        │               ◄──── completion ────┘
        │               │
        │           AIMessage ──► final answer or controlled error
        │               │ valid tool request
        │               ▼
        └── ToolMessage ◄── policy checks + ToolNode + application tools
```

| Owner | Responsibilities |
| --- | --- |
| OpenGP head and workers | Model loading, tokenization, distributed inference, context and cache management. In native mode the head also renders the model template and parses generated calls. |
| `ChatOpenGP` | Bind schemas, translate messages, communicate with the head, validate the response structure, preserve IDs and usage, surface errors. Keep conversation state out of the model instance. |
| Application and LangGraph | Register executable tools, maintain messages and checkpoints, enforce authorization and budgets, execute tools, resume and terminate. Credentials stay here. |

No coordinator integration, worker RPC client, new agent service or duplicate orchestration loop is needed. Defer the PDF's tool discovery and agent task endpoints until there is a use case for hosting agents centrally.

## Developer experience

Proposed API after implementation. The deployment supplies the exact model ID advertised by the running head. The example uses a side-effect-free tool so the model never supplies executable expressions.

```python
import os

from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_opengp import ChatOpenGP

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

model = ChatOpenGP(
    base_url="http://127.0.0.1:8080/v1",
    model=os.environ["OPENGP_MODEL"],
    tool_protocol="native",
    temperature=0,
    max_tokens=512,
)
tools = [multiply]
bound = model.bind_tools(tools, tool_choice="auto")

def respond(state: MessagesState):
    return {"messages": [bound.invoke(state["messages"])]}

graph = StateGraph(MessagesState)
graph.add_node("model", respond)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")
agent = graph.compile()

result = agent.invoke(
    {"messages": [("user", "Use multiply to calculate 1500 times 25.")]},
    config={"recursion_limit": 12},
)
print(result["messages"][-1].content)
```

This illustrates routing for a trusted demo. The graph recursion limit counts graph steps. Add explicit counters and a policy node before exposing real tools. A caller can also use `model.invoke(...)`, `await model.ainvoke(...)` or inspect `bound.invoke(...).tool_calls` without installing LangGraph.

## Adapter contract

Use [LangChain's BaseChatModel](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel) with `langchain-core` and `httpx`. Keep LangGraph in an examples/test extra. First run a compatibility check with `ChatOpenAI(base_url=...)` against the same head. If it handles the full round trip and failure cases, reuse its client behind the public class. Otherwise implement the small HTTP client below. The reason to ship a provider is explicit capability checks, OpenGP failure handling and consistent message conversion. Avoid maintaining a parallel OpenAI SDK.

### 1. Select the endpoint and protocol

- Connect to the HTTP listener printed by the distributed head. Check `GET /health` at the server root and `GET /v1/models` at setup. Verify the configured model matches the session. Sending a model field does not provision or switch a distributed session.
- Default to `tool_protocol="disabled"` for an unknown deployment. Plain chat works. Binding nonempty tools raises an actionable configuration error. Select `native` explicitly for tested head/model pairs. Neither health nor the model list establishes tool support.
- Provide an opt-in diagnostic that requests a harmless synthetic tool, checks the structured response and replays a synthetic result. Record build revision, model, template and outcome. A model declining the call is inconclusive. Never silently retry with a different protocol.
- Keep the head URL fixed by application configuration. Use separate connect and generation timeouts, configurable TLS and optional proxy credentials. Start with one in-flight generation per head. Benchmark concurrent sessions before increasing that limit.

### 2. Bind tools and translate messages

Implement `_llm_type`, `_generate` and `_agenerate`. Return a `ChatResult` containing a `ChatGeneration` with an `AIMessage`. Use `convert_to_openai_tool` in `bind_tools` for LangChain tools, typed functions, Pydantic schemas and supported dictionaries. Validate unique names and return a new binding via `self.bind(...)`. Never mutate shared registrations or serialize callables.

Send `POST /v1/chat/completions` with `model`, `messages`, `stream=false`, supported sampling options, `max_tokens` and optional `stop`. For native calls include OpenAI function schemas. Support automatic choice and `"none"` only. The inspected head suppresses tools for `"none"` and does not enforce named or required calls. Reject unsupported guarantees, including strict schema enforcement and forced parallelism.

| LangChain value | Native HTTP representation |
| --- | --- |
| System, human and ordinary AI messages | `system`, `user`, `assistant` with text content. Reject unsupported media. |
| AI message requesting a tool | Assistant `tool_calls[]` with `id`, `type="function"`, `function.name` and JSON-encoded `function.arguments`. Normalize null incoming content to an empty string. |
| ToolMessage | `role="tool"`, original `tool_call_id`, text result and optional name. Serialize structured results once. |
| Completion | Decode arguments into a dictionary. Preserve the ID in `AIMessage.tool_calls`, finish reason and model in response metadata, token counts in usage metadata when present. Discard `reasoning_content` by default. |

Send the complete ordered history each turn. The head may reuse a cached prefix, but correctness must survive a cold cache. Keep tools in stable order. Reject orphan results, duplicates and incomplete call/result groups before sending. In native mode do not inject ChatML, tool tags or a second tools system prompt.

### 3. Verify one complete round trip

Use a mocked first completion with this message and `finish_reason="tool_calls"`.

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [{
    "id": "call_1",
    "type": "function",
    "function": {"name": "multiply", "arguments": "{\"a\":1500,\"b\":25}"}
  }]
}
```

Assert that the adapter returns a call with `args={"a":1500,"b":25}` and has executed nothing. The graph validates and executes it once. Request two contains the original user message, the assistant message above and the following result, together with the same tool definitions.

```json
{"role":"tool","tool_call_id":"call_1","name":"multiply","content":"37500"}
```

The second completion should report 37,500 with no further calls. In the live test, also use a tool returning an unpredictable test value and verify the final answer contains it. This catches a model computing the product itself while the server silently drops tool history.

### 4. Handle OpenGP-specific failure modes

- Accept native calls only from structured fields on a completed `tool_calls` response. Require a unique nonempty ID, bound name and valid JSON object per call. Reject the whole batch on any inconsistency. Raise a typed protocol error so routing cannot mistake a malformed response for success.
- The inspected parser can promote bare JSON to a tool call and repair some malformed input. The HTTP response loses the original syntax. The adapter cannot certify that a native call came from explicit tags. Require application approval for sensitive effects even when the call is structurally valid.
- The Qwen formatter renders tool results as ordered `<tool_response>` blocks without embedding their IDs. Preserve IDs in graph state and HTTP history. Start with one call per turn on this profile, reject larger batches before execution, then qualify ordered multi-call replay separately.
- A successful HTTP status can carry `finish_reason="network_error"`. Raise a distributed inference error. Treat `length` as incomplete and never execute embedded calls. Map prompt overflow to a context error. Trim whole completed turns only under an explicit application policy.
- Propagate cancellation and close streams. Avoid automatic retries after output starts. Save completed tool results before retrying inference. Use an application operation ID and durable deduplication for writes because a regenerated call can receive a new ID.

### 5. Add streaming after non-streaming passes

Implement `_stream` and `_astream` using SSE. Map text to `AIMessageChunk` inside `ChatGenerationChunk`. Track tool deltas by index and preserve IDs. Buffer tool requests until the finish reason and `[DONE]` confirm success. Emit validated tool call chunks once. Test split UTF-8, fragmented arguments, multiple events per read, disconnects and cancellation. Never run a tool from an incremental chunk. Keep tool-bound invocations non-streaming until aggregation matches the non-streaming result.

## Supporting main and MoE deployments

Prefer a separate, focused port of the libp2p branch's HTTP message extraction, perception overloads, template handling, parser and response serialization if native tools are needed across clients. That work belongs to the engine maintainers and can be evaluated independently of the Python package. Agent execution remains external.

If engine changes are off the table, add an opt-in `tool_protocol="qwen_text"` profile under `agentic-adapter/` after validating the target GGUF. It works entirely over ordinary chat messages.

1. Merge schema descriptions and the expected Hermes call grammar into system text. Let the existing server add message boundaries.
2. Encode previous assistant calls as tagged JSON and results as user text containing escaped tool-response blocks. Maintain call IDs in graph state, generating a fresh ID once for a valid call without one.
3. Parse only complete, explicitly tagged assistant calls outside reasoning and quoted examples. Reject ambiguous, truncated or malformed output. Never infer calls from arbitrary JSON or a tool name in prose.
4. Test the exact model's thinking markers, turn endings and result replay. Disable this profile for unknown templates. Ship it only if the same safety and live round-trip tests pass.

## Implementation sequence and release gates

| Stage | Files under `agentic-adapter/` | Done when |
| --- | --- | --- |
| 0. Verify the wire contract | `scripts/probe.py`, `tests/fixtures/` | Capture sanitized native and text-only responses, compare the existing client, record the tested head commit, GGUF and effective context. |
| 1. Package and plain chat | `pyproject.toml`, `src/langchain_opengp/{__init__,chat_models,client,errors}.py` | Fresh install exports `ChatOpenGP`. Sync and async chat pass with mock HTTP and a live head. Set tested dependency ranges and lock the development environment. |
| 2. Native tools | `src/langchain_opengp/messages.py`, `tests/test_tools.py` | Binding is isolated across requests. The two-turn fixture passes. Unknown tools, broken IDs, unsupported choices and partial completions cause zero executions. |
| 3. Distributed agent | `examples/calculator_graph.py`, `tests/integration/`, `README.md` | Calculator and unpredictable-result tests pass on a head with at least one remote worker. A direct-answer case executes no tools. Simulated worker loss produces a visible error without repeating a tool. |
| 4. Streaming and resilience | `src/langchain_opengp/streaming.py`, `tests/test_streaming.py` | Sync and async streams aggregate correctly. Cancellation, truncated SSE and interleaved conversations pass isolation tests. |
| 5. Additional deployments | Optional `src/langchain_opengp/protocols/qwen_text.py`, deployment matrix | Publish results per branch, server type and model. Keep unverified combinations disabled for tools. |

For stage 3, use the PDF's initial limits of **5 model turns, 10 tool calls and 10 seconds per tool** as configurable application defaults. Bound result bytes and reserve context for generation. Validate arguments against the executable tool schema, enforce per-user permissions and treat results as untrusted data. Use cancellable operations or isolated workers for hard timeouts. Log request IDs, durations, finish reasons and token usage without raw prompts, secrets or reasoning.

**Complete stages 0–3 for the first release.** Document the known-good deployment and measured model latency, tool latency and total task time. Compare the same prompts against direct HTTP to isolate adapter overhead. Streaming and text emulation can ship independently.

Framework references include the [chat model interface](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel) and [LangChain tools and LangGraph execution](https://docs.langchain.com/oss/python/langchain/tools).
