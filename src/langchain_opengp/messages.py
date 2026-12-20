"""Translate the executor's chat-completions dialect into LangChain messages."""

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from .errors import InferenceError, ProtocolError


def tool_names(tools):
    names = set()
    for tool in tools:
        fn = tool.get("function", {})
        name = fn.get("name")
        if (tool.get("type") != "function" or not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names
                or fn.get("strict")):
            raise ValueError("Expected unique, non-strict named function tools")
        names.add(name)
    return names


def encode(messages, protocol):
    result = []
    pending = None
    seen = set()
    for msg in messages:
        if not isinstance(msg.content, str):
            raise ValueError("Only text message content is supported")
        item = {"content": msg.content}
        if pending and not isinstance(msg, ToolMessage):
            raise ProtocolError("Missing tool result before next message")
        if isinstance(msg, ToolMessage):
            if not pending or msg.tool_call_id != pending:
                raise ProtocolError("Orphaned or mismatched tool result")
            item.update(role="tool", tool_call_id=pending)
            if msg.name:
                item["name"] = msg.name
            pending = None
        elif isinstance(msg, AIMessage):
            item["role"] = "assistant"
            if msg.invalid_tool_calls or len(msg.tool_calls) > 1:
                raise ProtocolError("Expected at most one valid call per turn")
            if msg.tool_calls:
                call, = msg.tool_calls
                pending = call.get("id")
                if protocol != "native" or not pending or pending in seen:
                    raise ProtocolError("Unsupported, missing or duplicate call ID")
                seen.add(pending)
                if not re.fullmatch(r"[A-Za-z0-9_-]+", call["name"]):
                    raise ProtocolError("Invalid tool name in history")
                item["tool_calls"] = [{
                    "id": pending, "type": "function",
                    "function": {"name": call["name"],
                                 "arguments": json.dumps(call["args"], allow_nan=False)},
                }]
        elif isinstance(msg, HumanMessage):
            item["role"] = "user"
        elif isinstance(msg, SystemMessage):
            item["role"] = "system"
        else:
            raise ValueError(f"Unsupported message type {type(msg).__name__}")
        result.append(item)
    if pending or not result:
        raise ProtocolError("Expected nonempty history with all tool results")
    return result


def check_finish(reason):
    if reason in ("length", "network_error"):
        raise InferenceError(f"OpenGP generation incomplete ({reason})")
    if reason not in ("stop", "tool_calls"):
        raise ProtocolError(f"Unexpected finish reason {reason!r}")


def decode(message, reason, names, model, used, usage=None):
    check_finish(reason)
    calls = message.get("tool_calls", [])
    if (not isinstance(calls, list) or len(calls) > 1
            or bool(calls) != (reason == "tool_calls")):
        raise ProtocolError("Expected exactly one call for a tool_calls finish")
    content = message.get("content")
    if content is None and calls:
        content = ""
    if not isinstance(content, str):
        raise ProtocolError("Expected assistant text")
    normalized = []
    if calls:
        try:
            call, = calls
            fn = call["function"]
            name, identifier = fn["name"], call["id"]
            args = json.loads(fn["arguments"])
            json.dumps(args, allow_nan=False)
            if (call["type"] != "function" or name not in names
                    or not isinstance(identifier, str) or not identifier.strip()
                    or identifier in used or not isinstance(args, dict)):
                raise ProtocolError("Unbound tool, invalid ID or non-object arguments")
            normalized.append(dict(name=name, args=args, id=identifier, type="tool_call"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolError("Malformed function call") from exc
    tokens = None
    if usage:
        tokens = dict(input_tokens=usage["prompt_tokens"],
                      output_tokens=usage["completion_tokens"],
                      total_tokens=usage["total_tokens"])
    return AIMessage(content=content, tool_calls=normalized, usage_metadata=tokens,
                     response_metadata={"finish_reason": reason, "model_name": model})


def completion(data, names, model, used):
    try:
        choice, = data["choices"]
        if data["model"] != model or choice["message"]["role"] != "assistant":
            raise ProtocolError("Unexpected model or role")
        return decode(choice["message"], choice["finish_reason"], names, model, used, data.get("usage"))
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ProtocolError("Malformed OpenGP completion") from exc
