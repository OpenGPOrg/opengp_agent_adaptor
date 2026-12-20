# ChatOpenGP

Use OpenGP as a [LangChain chat model](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel) in a LangGraph application. The same Python code works with a head that hosts all layers and a head that distributes layers to workers. Only the head's HTTP URL and advertised model ID enter the application.

**Use `opengp_executor --role server` for native tool calls.** The separate `opengp_server` executable in `opengp_dis_libp2p` at `cfedfeb` supports ordinary chat. It ignores native tool fields. The adapter never executes a tool or tries to interpret arbitrary text as a function call.

If you need to start a head, follow [single-node or multi-node deployment](docs/deployment.md). For the full guide, open the [documentation index](docs/README.md).

## Install

From `agentic-adapter/` with Python 3.11 or later, install the package and the optional graph dependencies.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[graph]'
```

With uv, use `uv venv` and `uv pip install -e '.[graph]'`. For the tested Python 3.14 dependency versions add `-c constraints-dev.txt`. Installing just `.` is sufficient for the chat model and probe.

## Connect to an existing session

```sh
export OPENGP_BASE_URL=http://127.0.0.1:8080/v1
curl -fsS "$OPENGP_BASE_URL/models"
export OPENGP_MODEL=qwen2.5-1.5b-instruct-q4_k_m.gguf
python scripts/probe.py
python examples/basic_chat.py
python examples/langgraph/calculator_graph.py
```

Replace the example filename with the ID returned by the head. The probe checks the health and model endpoints, offers a harmless inventory tool, then checks that the model repeats its randomly generated count. A missing structured call is inconclusive. Model behavior, template support and available context all matter. The calculator example uses a LangGraph [ToolNode](https://docs.langchain.com/oss/python/langchain/tools) with strict input validation, a single allowed tool and explicit budgets. More LangGraph examples (multi-tool routing, memory streaming, human-in-the-loop approval and conditional workflows) live under `examples/langgraph/` and are listed in [agent development](docs/agents.md).

## Use ChatOpenGP

```python
import os
from langchain_opengp import ChatOpenGP

model = ChatOpenGP(
    model=os.environ["OPENGP_MODEL"],
    base_url=os.environ["OPENGP_BASE_URL"],
    tool_protocol="native",
)
model.check_connection()
print(model.invoke("Hello").content)
```

Each invocation produces one assistant turn. Bind tools with `model.bind_tools([...])` and let the application or LangGraph validate and execute requests. The adapter supports one call per turn. For ordinary chat, omit `tool_protocol`.

## Documentation

| Goal | Guide |
| --- | --- |
| Understand the inference and agent boundaries | [Architecture and HTTP protocol](docs/architecture.md) |
| Configure the coordinator, head and workers | [Deployment](docs/deployment.md) |
| Look up options, streaming and errors | [Python API](docs/api.md) |
| Build a tool loop or LangGraph application | [Agent development](docs/agents.md) |
| Check what has been verified | [Testing](docs/testing.md) |
| Diagnose connection and tool failures | [Troubleshooting](docs/troubleshooting.md) |
| Review the branch analysis and original proposal | [Implementation plan](docs/implementation_plan.md) |
