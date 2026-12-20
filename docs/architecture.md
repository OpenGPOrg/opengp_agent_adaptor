# Architecture and HTTP protocol

[Documentation](README.md) · [Python API](api.md) · [Agent development](agents.md)

## Where each decision happens

The application asks for one assistant turn at a time. When the model requests a tool, the application decides whether to execute it. The next inference request carries the original conversation, the assistant request and the corresponding result.

```mermaid
sequenceDiagram
    participant A as Application or LangGraph
    participant C as ChatOpenGP
    participant H as OpenGP executor head
    participant W as Optional workers
    participant T as Application tool
    A->>C: Messages and bound schemas
    C->>H: POST /v1/chat/completions
    opt Layers assigned to workers
        H->>W: Activations
        W-->>H: Final hidden state
    end
    H-->>C: Assistant completion
    C-->>A: AIMessage
    alt Tool requested and authorized
        A->>T: Validated arguments
        T-->>A: Result
        A->>C: History with matching ToolMessage
        C->>H: POST /v1/chat/completions
        H-->>C: Next completion
        C-->>A: Next AIMessage
    else Ordinary response
        A->>A: Return answer
    end
```

The coordinator plans layer assignments. In a one-node session the head is also the tail and executes every layer. With workers, the head forwards activations and receives the final hidden state. Both paths enter `DistributedExecutor::run_head_server` in `src/distributed/executor.cpp`. The adapter needs no coordinator connection or worker addresses.

## HTTP exchange

`check_connection()` requests `GET /health` and `GET /v1/models`. The following example shows a native request body for `POST /v1/chat/completions`. The function schema travels to OpenGP. Its implementation remains in the application.

```json
{
  "model": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
  "messages": [{"role": "user", "content": "Use multiply for 1500 times 25."}],
  "temperature": 0,
  "max_tokens": 512,
  "stream": false,
  "tool_choice": "auto",
  "tools": [{
    "type": "function",
    "function": {
      "name": "multiply",
      "description": "Multiply two integers.",
      "parameters": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"]
      }
    }
  }]
}
```

The executor renders its chat template, runs inference and parses the generated text. A call can arrive with null content. The example below shows the first choice in the response.

```json
{
  "finish_reason": "tool_calls",
  "message": {
    "role": "assistant",
    "content": null,
    "tool_calls": [{
      "id": "call_opengp_1_0",
      "type": "function",
      "function": {"name": "multiply", "arguments": "{\"a\":1500,\"b\":25}"}
    }]
  }
}
```

The adapter normalizes null content to an empty string and decodes the JSON argument string into a Python dictionary. After the tool runs, append the assistant message and this result to the previous messages. Send the full history with the same bound tools.

```json
{"role":"tool","name":"multiply","tool_call_id":"call_opengp_1_0","content":"37500"}
```

A normal final response has `finish_reason="stop"` and no calls. The Qwen template serializes results in ordered `<tool_response>` blocks. Keep IDs on the HTTP and LangChain messages even though the template omits them. Let the head insert model-specific tags. Its KV cache can accelerate repeated prefixes, while the application remains responsible for the complete history.

## Source map

| File | Responsibility |
| --- | --- |
| [chat_models.py](../src/langchain_opengp/chat_models.py) | LangChain entry points, endpoint checks, request construction and HTTPX clients |
| [messages.py](../src/langchain_opengp/messages.py) | Role mapping, history checks, call decoding and usage metadata |
| [streaming.py](../src/langchain_opengp/streaming.py) | SSE event handling, fragmented calls and terminal validation |
| [errors.py](../src/langchain_opengp/errors.py) | Public exception hierarchy |
| [calculator_graph.py](../examples/langgraph/calculator_graph.py) | Example orchestration, budgets and local tool execution |

In the engine, inspect `src/perception/prompt_template.cpp` for tool rendering and `src/server/tool_parser.cpp` for recognition of generated requests. The parser can accept bare JSON and repair some malformed syntax. A structured response is a request for application review, never proof of user authorization.
