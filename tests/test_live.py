"""Explicitly opt in to requests against a running OpenGP executor."""

import os
import unittest

from examples.langgraph.calculator_graph import build_agent
from langchain_opengp import ChatOpenGP
from scripts.probe import probe


@unittest.skipUnless(os.getenv("OPENGP_LIVE") == "1", "Requires a running head")
class LiveHead(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = ChatOpenGP(model=os.environ["OPENGP_MODEL"], tool_protocol="native",
                               base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"))

    def test_random_result(self):
        probe(self.model)

    async def test_calculator(self):
        self.model.check_connection()
        result = await build_agent(self.model).ainvoke(
            {"messages": [("user", "Use multiply to calculate 1500 times 25.")]})
        self.assertEqual(result.get("calls"), 1)
        self.assertEqual(result["messages"][-2].content, "37500")
        self.assertIn("37500", result["messages"][-1].content.replace(",", ""))

    async def test_text_stream(self):
        chunks = [chunk async for chunk in self.model.astream("Say hello.")]
        self.assertTrue("".join(chunk.content for chunk in chunks).strip())
        self.assertFalse(any(chunk.tool_calls for chunk in chunks))
