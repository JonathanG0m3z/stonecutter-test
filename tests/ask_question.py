#!/usr/bin/env python3
"""Test: asks the agent a question end to end.

Flow:
  1. Create a new conversation.
  2. Send the question to the agent.
  3. Print each tool call (e.g. run_sql), its result, and the model's final
     answer in streaming.
  4. Delete the created conversation.

Run from the project root (the question is optional):
    uv run python tests/ask_question.py
    uv run python tests/ask_question.py "How many products does GlowHaven have?"
"""

import asyncio
import os
import sys

# Allows importing the `agent` package no matter where it is run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import create_conversation, delete_conversation, send_message

DEFAULT_QUESTION = (
    "Review this bullet point for our joint supplement: 'Treats hip and joint pain in dogs of all ages.' Is this compliant?"
)


async def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    conversation_id = create_conversation()
    print(f"Conversation created: {conversation_id}")
    print(f"Question: {question}\n")

    try:
        print("=== ANSWER (streaming) ===")
        # send_message now emits events: token / tool_call / tool_result.
        stream = await send_message(conversation_id=conversation_id, message=question)
        async for event in stream:
            if event["type"] == "token":
                print(event["content"], end="", flush=True)
            elif event["type"] == "tool_call":
                print("\n" + "-" * 60)
                print(f"🔧 TOOL CALL: {event['name']}")
                print(f"   args: {event['arguments']}")
            elif event["type"] == "tool_result":
                result = event["result"]
                preview = result if len(result) <= 800 else result[:800] + " …(truncated)"
                print(f"   result: {preview}")
                print("-" * 60)
        print("\n=== END ===")
    finally:
        delete_conversation(conversation_id)
        print(f"\nConversation {conversation_id} deleted.")


if __name__ == "__main__":
    asyncio.run(main())
