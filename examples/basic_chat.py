"""Basic ChatOpenGP usage: single turn, streaming, and multi-turn history."""

import os
import sys

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from langchain_opengp import ChatOpenGP, OpenGPError


def main():
    model_name = os.getenv("OPENGP_MODEL")
    if not model_name:
        print("Error: set OPENGP_MODEL before running this example.", file=sys.stderr)
        raise SystemExit(1)

    model = ChatOpenGP(
        model=model_name,
        base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"),
        temperature=0.0,
        max_tokens=512,
        enable_thinking=False,
    )
    try:
        health = model.check_connection()
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"Connection check failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Connected: mode={health.get('mode')} model={model.model}\n")

    # 1. Single synchronous turn with per-call sampling options.
    try:
        reply = model.invoke("Name one prime number between 10 and 20.", seed=7, max_tokens=256)
        print("Single turn:", reply.content)
        if reply.usage_metadata:
            print("Usage:", reply.usage_metadata)
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"Single turn failed: {exc}", file=sys.stderr)

    # 2. Streaming response token by token.
    try:
        print("\nStreaming: ", end="", flush=True)
        for chunk in model.stream("Explain what a prime number is in one sentence."):
            print(chunk.content, end="", flush=True)
        print()
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"\nStreaming failed: {exc}", file=sys.stderr)

    # 3. Multi-turn conversation with explicit message history.
    try:
        history = [
            SystemMessage(content="You are a concise assistant. Keep answers under two sentences."),
            HumanMessage(content="Remember this code word: BLUEJAY."),
        ]
        first = model.invoke(history)
        history.append(first)
        history.append(HumanMessage(content="What code word did I ask you to remember?"))
        second = model.invoke(history)
        print("\nMulti-turn recall:", second.content)
    except (OpenGPError, httpx.HTTPError) as exc:
        print(f"Multi-turn recall failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
