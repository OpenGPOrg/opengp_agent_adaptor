"""Basic ChatOpenGP usage: single turn, streaming, and multi-turn history."""

import os

from langchain_core.messages import HumanMessage, SystemMessage

from langchain_opengp import ChatOpenGP


def main():
    model = ChatOpenGP(
        model=os.environ["OPENGP_MODEL"],
        base_url=os.getenv("OPENGP_BASE_URL", "http://127.0.0.1:8080/v1"),
        temperature=0.0,
        max_tokens=256,
    )
    health = model.check_connection()
    print(f"Connected: mode={health.get('mode')} model={model.model}\n")

    # 1. Single synchronous turn with per-call sampling options.
    reply = model.invoke("Name one prime number between 10 and 20.", seed=7, max_tokens=64)
    print("Single turn:", reply.content)
    if reply.usage_metadata:
        print("Usage:", reply.usage_metadata)

    # 2. Streaming response token by token.
    print("\nStreaming: ", end="", flush=True)
    for chunk in model.stream("Explain what a prime number is in one sentence."):
        print(chunk.content, end="", flush=True)
    print()

    # 3. Multi-turn conversation with explicit message history.
    history = [
        SystemMessage(content="You are a concise assistant. Keep answers under two sentences."),
        HumanMessage(content="Remember this code word: BLUEJAY."),
    ]
    first = model.invoke(history)
    history.append(first)
    history.append(HumanMessage(content="What code word did I ask you to remember?"))
    second = model.invoke(history)
    print("\nMulti-turn recall:", second.content)


if __name__ == "__main__":
    main()
