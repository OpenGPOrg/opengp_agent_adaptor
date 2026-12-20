import os
import subprocess
import unittest
from unittest.mock import patch

import httpx

from examples.langgraph.calculator_graph import build_agent
from langchain_opengp import ChatOpenGP


@unittest.skipUnless(os.getenv("OPENGP_CONTRACT"), "Run scripts/test_executor.sh")
class ExecutorContract(unittest.IsolatedAsyncioTestCase):
    async def test_native_roundtrip(self):
        def exchange(request):
            raw = subprocess.check_output([os.environ["OPENGP_CONTRACT"]], input=request.content)
            return httpx.Response(200, content=raw)

        model = ChatOpenGP(model="qwen.gguf", tool_protocol="native")
        with patch.object(ChatOpenGP, "_options", return_value={"transport": httpx.MockTransport(exchange)}):
            result = await build_agent(model).ainvoke({"messages": [("user", "Multiply 1500 by 25")]})
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["turns"], 2)
        self.assertEqual(result["messages"][-1].content, "37500")
