import asyncio
import json
import unittest
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage, ToolMessage

from examples.langgraph.calculator_graph import build_agent, multiply
from langchain_opengp import ChatOpenGP, ContextError, InferenceError, ProtocolError
from scripts.probe import probe


def call(name="multiply", args='{"a":1500,"b":25}', identifier="c1"):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": args}}


def reply(text=None, calls=None, reason=None):
    msg = {"role": "assistant", "content": text, "reasoning_content": "private"}
    if calls is not None:
        msg["tool_calls"] = calls
    return {"model": "qwen", "choices": [{"message": msg,
            "finish_reason": reason or ("tool_calls" if calls else "stop")}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}


def event(delta, reason=None):
    return "data: " + json.dumps({"model": "qwen", "choices": [
        {"delta": delta, "finish_reason": reason}]}, ensure_ascii=False) + "\n\n"


def tool_stream():
    return (": keepalive\n\n" + event({"role": "assistant"}) +
            event({"reasoning_content": "private"}) +
            event({"tool_calls": [dict(call(args='{"a":1500,'), index=0)]}) +
            event({"tool_calls": [{"index": 0, "function": {"arguments": '"b":25}'}}]}) +
            event({}, "tool_calls"))


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.model = ChatOpenGP(model="qwen", tool_protocol="native")
        self.bound = self.model.bind_tools([multiply])
        self.requests = []
        self.queue = []

        def handle(request):
            self.requests.append(request)
            obj = self.queue.pop(0)
            if callable(obj):
                obj = obj(json.loads(request.content))
            if isinstance(obj, httpx.Response):
                return obj
            if isinstance(obj, str):
                return httpx.Response(200, content=obj.encode())
            return httpx.Response(200, json=obj)

        patcher = patch.object(ChatOpenGP, "_options", return_value={"transport": httpx.MockTransport(handle)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_plain_and_bound(self):
        self.queue.extend([reply(calls=[call()]), reply("37,500"), reply("hello")])
        first = self.bound.invoke("calculate")
        self.assertEqual(first.tool_calls[0]["args"], {"a": 1500, "b": 25})
        self.assertEqual(first.usage_metadata["total_tokens"], 12)
        self.assertNotIn("private", str(first))
        answer = self.bound.invoke([("user", "calculate"), first,
                                    ToolMessage(content="37500", tool_call_id="c1")])
        self.assertEqual(answer.content, "37,500")
        self.model.invoke("hi")
        self.assertEqual(self.requests[1].url.path, "/v1/chat/completions")
        body = json.loads(self.requests[1].content)
        self.assertEqual(body["messages"][-1]["tool_call_id"], "c1")
        self.assertEqual(body["tools"][0]["function"]["name"], "multiply")
        self.assertNotIn("tools", json.loads(self.requests[2].content))

    def test_disabled(self):
        with self.assertRaises(ValueError):
            ChatOpenGP(model="qwen").bind_tools([multiply])
        with self.assertRaises(ValueError):
            self.model.bind_tools([multiply], tool_choice="required")
        with self.assertRaises(ValueError):
            self.model.bind_tools([multiply, multiply])
        self.queue.append(reply(calls=[call()]))
        with self.assertRaises(ProtocolError):
            self.model.bind_tools([multiply], tool_choice="none").invoke("no")
        self.assertNotIn("tools", json.loads(self.requests[0].content))

    def test_invalid_calls(self):
        for calls in ([call("other")], [call(args="[]")], [call(args="{")],
                      [call(identifier="")], [call(), call()], [], [{}]):
            with self.subTest(calls=calls), self.assertRaises(ProtocolError):
                self.queue.append(reply(calls=calls, reason="tool_calls"))
                self.bound.invoke("hi")
        self.queue.append(reply(calls=[call()], reason="stop"))
        with self.assertRaises(ProtocolError):
            self.bound.invoke("hi")

    def test_history(self):
        ai = AIMessage(content="", tool_calls=[dict(name="multiply", args={}, id="c1")])
        result = ToolMessage(content="1", tool_call_id="c1")
        for history in ([result], [ai], [ai, result, result], [ai, result, ai, result],
                        [ai, ToolMessage(content="1", tool_call_id="x")]):
            with self.assertRaises(ProtocolError):
                self.bound.invoke(history)
        self.assertFalse(self.requests)

    def test_errors(self):
        self.queue.extend([reply(calls=[call()], reason="length"),
                           reply(calls=[call()], reason="network_error"),
                           httpx.Response(500), httpx.Response(400, text="exceeds effective context"),
                           {"model": "qwen"}, dict(reply("x"), model="another")])
        for error in [InferenceError, InferenceError, InferenceError, ContextError,
                      ProtocolError, ProtocolError]:
            with self.assertRaises(error):
                self.bound.invoke("test")

    def test_stream(self):
        self.queue.extend([tool_stream() + "data: [DONE]\n\n", tool_stream(),
                           event({}, "network_error"), 'data: {"error":{}}\n\n'])
        chunks = list(self.bound.stream("test"))
        self.assertEqual(chunks[0].tool_calls[0]["args"]["b"], 25)
        self.assertNotIn("private", str(chunks))
        with self.assertRaises(ProtocolError):
            next(self.bound.stream("test"))
        for _ in range(2):
            with self.assertRaises(InferenceError):
                list(self.bound.stream("test"))

    def test_probe(self):
        self.queue.extend([{"status": "ok", "mode": "distributed"}, {"data": [{"id": "qwen"}]},
                           reply(calls=[call("get_stock_count", json.dumps({"product": "apples"}))]),
                           lambda body: reply(body["messages"][-1]["content"])])
        probe(self.model)
        self.assertEqual([r.url.path for r in self.requests[:2]], ["/health", "/v1/models"])

    def test_standalone(self):
        self.queue.extend([{"status": "ok"}, {"data": [{"id": "qwen"}]}])
        with self.assertRaises(ProtocolError):
            self.model.check_connection()

    def test_async(self):
        async def run():
            self.queue.extend([reply("hello"), event({"content": "α"}) +
                               event({"content": "β"}) + event({}, "stop") + "data: [DONE]\n\n"])
            self.assertEqual((await self.model.ainvoke("hi")).content, "hello")
            self.assertEqual("".join([c.content async for c in self.model.astream("hi")]), "αβ")
        asyncio.run(run())

    def test_graph(self):
        async def run():
            self.queue.extend([reply(calls=[call()]), reply("37500"), reply("direct"),
                               reply(calls=[call()]), reply(calls=[call(args='{"a":"1","b":2}')])])
            agent = build_agent(self.model)
            inputs = {"messages": [("user", "multiply")]}
            result = await agent.ainvoke(inputs)
            self.assertEqual(result["calls"], 1)
            self.assertEqual(result["messages"][-2].content, "37500")
            self.assertEqual((await agent.ainvoke(inputs))["turns"], 1)
            with self.assertRaises(RuntimeError):
                await build_agent(self.model, max_turns=1).ainvoke(inputs)
            with self.assertRaises(ValueError):
                await agent.ainvoke(inputs)
        asyncio.run(run())

    def test_reused_call_id(self):
        self.queue.extend([reply(calls=[call()]), reply(calls=[call()])])
        ai = self.bound.invoke("hi")
        with self.assertRaises(ProtocolError):
            self.bound.invoke([ai, ToolMessage(content="37500", tool_call_id="c1")])

    def test_fragmented_utf8(self):
        class Bytes(httpx.SyncByteStream):
            def __iter__(self):
                raw = (event({"content": "🇱🇰"}) + event({}, "stop") + "data: [DONE]\n\n").encode()
                for byte in raw:
                    yield bytes([byte])

        self.queue.append(httpx.Response(200, stream=Bytes()))
        self.assertEqual("".join(c.content for c in self.model.stream("test")), "🇱🇰")

    def test_cancel_stream(self):
        async def run():
            waiting = asyncio.Event()
            closed = asyncio.Event()

            class Pending(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield tool_stream().encode()
                    waiting.set()
                    await asyncio.Event().wait()

                async def aclose(self):
                    closed.set()

            self.queue.append(httpx.Response(200, stream=Pending()))
            task = asyncio.create_task(anext(self.bound.astream("test")))
            await asyncio.wait_for(waiting.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(closed.is_set())
        asyncio.run(run())
