"""Agentic LangGraph chatbot with a local HTML UI, sliding-window memory, and SQLite tools."""

import ast
import asyncio
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import operator
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import webbrowser

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, ConfigDict, Field

from langchain_opengp import ChatOpenGP, OpenGPError, ProtocolError

_SYSTEM_PROMPT = (
    "You are a helpful assistant with local tools. "
    "Use exact tool names when calling a tool: "
    "save_note, read_notes, delete_note, calculate, or get_current_time."
)

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _OPS[type(node.op)](_eval_ast(node.left), right)
    raise ValueError("Unsupported arithmetic expression")


class SaveNoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=1, max_length=1000)


class ReadNotesInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(default="", max_length=80)


class DeleteNoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=80)


class CalcInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expression: str = Field(min_length=1, max_length=120)


class EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class NotesStore:
    """Thread-safe SQLite store for agent notes."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    title TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, title: str, content: str) -> dict:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO notes (title, content, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(title) DO UPDATE SET
                    content = excluded.content,
                    updated_at = excluded.updated_at
                """,
                (title, content, now),
            )
        return {"saved": True, "title": title, "updated_at": now}

    def list_notes(self, query: str = "") -> list[dict]:
        with self._lock, self._connect() as conn:
            if query.strip():
                pattern = f"%{query.strip()}%"
                rows = conn.execute(
                    "SELECT title, content, updated_at FROM notes "
                    "WHERE title LIKE ? OR content LIKE ? ORDER BY updated_at DESC LIMIT 20",
                    (pattern, pattern),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT title, content, updated_at FROM notes ORDER BY updated_at DESC LIMIT 20"
                ).fetchall()
        return [dict(row) for row in rows]

    def delete(self, title: str) -> dict:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM notes WHERE title = ?", (title,))
        return {"deleted": cur.rowcount > 0, "title": title}


def trim_window(messages: list, window_size: int) -> list:
    """Keep the most recent `window_size` messages without splitting tool call/result pairs."""
    if window_size <= 0 or len(messages) <= window_size:
        return list(messages)
    sliced = list(messages[-window_size:])
    while sliced and isinstance(sliced[0], ToolMessage):
        sliced.pop(0)
    while sliced and isinstance(sliced[0], AIMessage) and sliced[0].tool_calls:
        sliced.pop(0)
        while sliced and isinstance(sliced[0], ToolMessage):
            sliced.pop(0)
    return sliced


class ChatState(MessagesState):
    turns: int
    calls: int


def build_chatbot(
    model,
    *,
    store: NotesStore,
    window_size: int = 10,
    max_turns: int = 6,
    max_calls: int = 4,
    tool_timeout: int = 10,
    max_bytes: int = 4096,
    max_protocol_retries: int = 2,
):
    @tool(args_schema=SaveNoteInput)
    def save_note(title: str, content: str) -> str:
        """Create or update a note in the local SQLite database."""
        return json.dumps(store.save(title, content))

    @tool(args_schema=ReadNotesInput)
    def read_notes(query: str = "") -> str:
        """Read saved notes from SQLite, optionally filtering by keyword."""
        return json.dumps(store.list_notes(query))

    @tool(args_schema=DeleteNoteInput)
    def delete_note(title: str) -> str:
        """Delete a saved note from SQLite by its exact title."""
        return json.dumps(store.delete(title))

    @tool(args_schema=CalcInput)
    def calculate(expression: str) -> str:
        """Evaluate a basic arithmetic expression (+, -, *, /, %, **)."""
        tree = ast.parse(expression.strip(), mode="eval")
        value = _eval_ast(tree)
        return str(int(value) if value.is_integer() else round(value, 6))

    @tool(args_schema=EmptyInput)
    def get_current_time() -> str:
        """Return the current local and UTC date and time."""
        local_now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        return local_now

    tools = [save_note, read_notes, delete_note, calculate, get_current_time]
    schemas = {
        save_note.name: SaveNoteInput,
        read_notes.name: ReadNotesInput,
        delete_note.name: DeleteNoteInput,
        calculate.name: CalcInput,
        get_current_time.name: EmptyInput,
    }
    bound = model.bind_tools(tools)
    executor = ToolNode(tools, handle_tool_errors=False)

    async def respond(state: ChatState):
        turn = state.get("turns", 0) + 1
        if turn > max_turns:
            raise RuntimeError("Model turn limit reached")
        windowed = trim_window(state["messages"], window_size)
        messages = [SystemMessage(content=_SYSTEM_PROMPT), *windowed]
        for attempt in range(max_protocol_retries + 1):
            try:
                kwargs = {"temperature": 0.2} if attempt > 0 else {}
                reply = await bound.ainvoke(messages, **kwargs)
                return {"messages": [reply], "turns": turn}
            except ProtocolError:
                if attempt == max_protocol_retries:
                    raise

    async def execute(state: ChatState):
        count = state.get("calls", 0) + 1
        if count > max_calls or state["turns"] >= max_turns:
            raise RuntimeError("Agent budget exhausted")
        call, = state["messages"][-1].tool_calls
        schema = schemas.get(call["name"])
        if schema is None:
            raise PermissionError(f"Tool {call['name']!r} is not allowed")
        schema.model_validate(call["args"])
        async with asyncio.timeout(tool_timeout):
            result = await executor.ainvoke(state)
        if len(result["messages"][0].content.encode()) > max_bytes:
            raise RuntimeError("Tool output limit exceeded")
        return {**result, "calls": count}

    graph = StateGraph(ChatState)
    graph.add_node("model", respond)
    graph.add_node("tools", execute)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=MemorySaver())


def _extract_tool_events(messages: list) -> list[dict]:
    events = []
    outputs = {
        msg.tool_call_id: msg.content
        for msg in messages
        if isinstance(msg, ToolMessage)
    }
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                events.append({
                    "name": call["name"],
                    "args": call["args"],
                    "output": outputs.get(call["id"], ""),
                })
    return events


def make_handler(agent, store: NotesStore, model_name: str, window_size: int):
    html_bytes = Path(__file__).with_name("chatbot_ui.html").read_bytes()
    agent_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif self.path == "/api/health":
                self._send_json(HTTPStatus.OK, {
                    "status": "ok",
                    "model": model_name,
                    "window_size": window_size,
                })
            elif self.path == "/api/notes":
                self._send_json(HTTPStatus.OK, {"notes": store.list_notes()})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                text = str(data.get("message", "")).strip()
                thread_id = str(data.get("thread_id", "default")).strip() or "default"
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Message cannot be empty"})
                    return
            except (ValueError, UnicodeDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            config = {"configurable": {"thread_id": thread_id}}
            try:
                with agent_lock:
                    prior_len = len(agent.get_state(config).values.get("messages", []))
                    result = asyncio.run(
                        agent.ainvoke(
                            {"messages": [HumanMessage(content=text)], "turns": 0, "calls": 0},
                            config=config,
                        )
                    )
                all_msgs = result["messages"]
                new_msgs = all_msgs[prior_len:]
                window_count = len(trim_window(all_msgs, window_size))
                self._send_json(HTTPStatus.OK, {
                    "reply": all_msgs[-1].content,
                    "tool_events": _extract_tool_events(new_msgs),
                    "window_messages": window_count,
                    "turns": result.get("turns", 0),
                })
            except (OpenGPError, httpx.HTTPError, RuntimeError, PermissionError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    model_name = os.getenv("OPENGP_MODEL")
    if not model_name:
        print("Error: set OPENGP_MODEL before running this example.", file=sys.stderr)
        raise SystemExit(1)

    port = int(os.getenv("OPENGP_UI_PORT", "8090"))
    window_size = int(os.getenv("OPENGP_WINDOW_SIZE", "10"))
    db_path = os.getenv("OPENGP_DB_PATH", str(Path(tempfile.gettempdir()) / "opengp_chatbot.db"))

    model = ChatOpenGP(
        model=model_name,
        base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"),
        tool_protocol="native",
        enable_thinking=False,
        max_tokens=512,
    )
    try:
        model.check_connection()
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

    store = NotesStore(db_path)
    agent = build_chatbot(model, store=store, window_size=window_size)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(agent, store, model_name, window_size))

    url = f"http://127.0.0.1:{port}"
    print(f"OpenGP Chatbot UI running at {url}")
    print(f"Model: {model_name} | Sliding window: {window_size} msgs | SQLite DB: {db_path}")
    print("Press Ctrl+C to stop.")

    if os.getenv("OPENGP_NO_BROWSER") != "1":
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()

