from collections.abc import Callable, Sequence
from typing import Any, Literal

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field, SecretStr, field_validator

from .errors import ContextError, InferenceError, ProtocolError
from .messages import completion, encode, tool_names
from .streaming import EventStream


def _check(response):
    if response.is_success:
        return
    if response.status_code == 400 and "context" in response.text.lower():
        raise ContextError("Prompt exceeds the OpenGP session context")
    raise InferenceError(f"OpenGP returned HTTP {response.status_code}")


def _json(response):
    _check(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise ProtocolError("Expected JSON from OpenGP") from exc
    if not isinstance(data, dict):
        raise ProtocolError("Expected an OpenGP response object")
    if "error" in data:
        raise InferenceError("OpenGP reported a server error")
    return data


class ChatOpenGP(BaseChatModel):
    """One chat turn on a running OpenGP session. Applications execute tools."""

    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1)
    base_url: str = "http://127.0.0.1:8080/v1"
    tool_protocol: Literal["disabled", "native"] = "disabled"
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=512, gt=0)
    enable_thinking: bool | None = None
    timeout: float = Field(default=120, gt=0)
    connect_timeout: float = Field(default=5, gt=0)
    api_key: SecretStr | None = Field(default=None, exclude=True)

    @field_validator("base_url")
    @classmethod
    def _url(cls, value):
        url = httpx.URL(value.rstrip("/"))
        if (url.scheme not in ("http", "https") or not url.host or url.userinfo
                or url.query or url.fragment or not url.path.endswith("/v1")):
            raise ValueError("Expected an HTTP(S) API base URL ending in /v1")
        return str(url)

    @property
    def _llm_type(self):
        return "opengp"

    @property
    def _identifying_params(self):
        return self.model_dump(include={"model", "base_url", "tool_protocol", "temperature",
                                        "max_tokens", "enable_thinking"})

    def _options(self):
        headers = {}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key.get_secret_value()
        return dict(timeout=httpx.Timeout(self.timeout, connect=self.connect_timeout),
                    headers=headers, trust_env=False)

    def check_connection(self):
        """Check connectivity and model identity. Tool support requires a round trip."""
        with httpx.Client(**self._options()) as client:
            health = _json(client.get(self.base_url.removesuffix("/v1") + "/health"))
            models = _json(client.get(self.base_url + "/models"))
        if health.get("status") != "ok" or not any(
                m.get("id") == self.model for m in models.get("data", [])):
            raise ProtocolError("Head unhealthy or configured model unavailable")
        if self.tool_protocol == "native" and health.get("mode") != "distributed":
            raise ProtocolError("Native tools require opengp_executor --role server")
        return health

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind function schemas for a single turn. Only auto and none are supported."""
        schemas = [convert_to_openai_tool(tool) for tool in tools]
        self._validate_tools(schemas, tool_choice)
        return self.bind(tools=schemas, tool_choice=tool_choice, **kwargs)

    def _validate_tools(self, tools, choice):
        if choice not in (None, "auto", "none"):
            raise ValueError("OpenGP supports only auto and none tool choices")
        if tools and self.tool_protocol != "native":
            raise ValueError("Select tool_protocol='native' for a tool-aware executor")
        return tool_names(tools) if choice != "none" else set()

    def _request(self, messages, stop, stream, *, tools=(), tool_choice=None, **options):
        names = self._validate_tools(tools, tool_choice)
        body = dict(model=self.model, messages=encode(messages, self.tool_protocol),
                    temperature=self.temperature, max_tokens=self.max_tokens, stream=stream)
        if self.enable_thinking is not None:
            body["enable_thinking"] = self.enable_thinking
        if stop:
            body["stop"] = stop
        if names:
            body.update(tools=tools, tool_choice="auto")
        allowed = {"temperature", "max_tokens", "top_p", "top_k", "min_p",
                   "repeat_penalty", "seed", "enable_thinking"}
        if unknown := options.keys() - allowed:
            raise ValueError(f"Unsupported OpenGP options: {sorted(unknown)}")
        body.update(options)
        used = {m["tool_call_id"] for m in body["messages"] if m["role"] == "tool"}
        return body, names, used

    def _result(self, response, names, used):
        msg = completion(_json(response), names, self.model, used)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        body, names, used = self._request(messages, stop, False, **kwargs)
        with httpx.Client(**self._options()) as client:
            return self._result(client.post(self.base_url + "/chat/completions", json=body), names, used)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        body, names, used = self._request(messages, stop, False, **kwargs)
        async with httpx.AsyncClient(**self._options()) as client:
            response = await client.post(self.base_url + "/chat/completions", json=body)
            return self._result(response, names, used)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        body, names, used = self._request(messages, stop, True, **kwargs)
        events = EventStream(self.model, names, used)
        with httpx.Client(**self._options()) as client:
            with client.stream("POST", self.base_url + "/chat/completions", json=body) as response:
                if not response.is_success:
                    response.read()
                    _check(response)
                for line in response.iter_lines():
                    if chunk := events.feed(line):
                        yield chunk
                    if events.done:
                        return
        raise ProtocolError("Stream closed before [DONE]")

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        body, names, used = self._request(messages, stop, True, **kwargs)
        events = EventStream(self.model, names, used)
        async with httpx.AsyncClient(**self._options()) as client:
            async with client.stream("POST", self.base_url + "/chat/completions", json=body) as response:
                if not response.is_success:
                    await response.aread()
                    _check(response)
                async for line in response.aiter_lines():
                    if chunk := events.feed(line):
                        yield chunk
                    if events.done:
                        return
        raise ProtocolError("Stream closed before [DONE]")
