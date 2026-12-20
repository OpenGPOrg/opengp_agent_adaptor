"""OpenGP emits one JSON object per SSE data line and periodic comments."""

import json

from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from .errors import InferenceError, ProtocolError
from .messages import check_finish, decode


class EventStream:
    def __init__(self, model, names, used):
        self.used = used
        self.model = model
        self.names = names
        self.reason = None
        self.done = False
        self.call = None

    def feed(self, line):
        if not line or line.startswith(":"):
            return
        if not line.startswith("data:"):
            raise ProtocolError("Unexpected SSE event")
        payload = line[5:].strip()
        if payload == "[DONE]":
            if not self.reason:
                raise ProtocolError("Missing finish reason")
            calls = [self.call] if self.call else []
            msg = decode({"content": "", "tool_calls": calls},
                         self.reason, self.names, self.model, self.used)
            self.done = True
            return ChatGenerationChunk(message=AIMessageChunk(
                content="", tool_calls=msg.tool_calls, response_metadata=msg.response_metadata))
        if self.reason:
            raise ProtocolError("Data after finish reason")
        try:
            data = json.loads(payload)
            if "error" in data:
                raise InferenceError("OpenGP stream reported a server error")
            if data["model"] != self.model:
                raise ProtocolError("Unexpected model in stream")
            choice, = data["choices"]
            delta = choice["delta"]
            if delta.get("role", "assistant") != "assistant":
                raise ProtocolError("Unexpected role in stream")
            for part in delta.get("tool_calls", []):
                if part["index"] != 0 or part.get("type", "function") != "function":
                    raise ProtocolError("Only one function call per turn is supported")
                if self.call is None:
                    self.call = {"type": "function", "id": "",
                                 "function": {"name": "", "arguments": ""}}
                if part.get("id"):
                    if self.call["id"]:
                        raise ProtocolError("Duplicate tool ID in stream")
                    self.call["id"] = part["id"]
                for key in ("name", "arguments"):
                    self.call["function"][key] += part["function"].get(key, "")
            self.reason = choice.get("finish_reason")
            if self.reason is not None:
                check_finish(self.reason)
            if delta.get("content"):
                if not isinstance(delta["content"], str):
                    raise ProtocolError("Expected text delta")
                return ChatGenerationChunk(message=AIMessageChunk(content=delta["content"]))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ProtocolError("Malformed SSE data") from exc
