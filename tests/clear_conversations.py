#!/usr/bin/env python3
"""Test/utility: deletes ALL conversations from the database.

Run from the project root:
    uv run python tests/clear_conversations.py
"""

import os
import sys

# Allows importing the `agent` package no matter where it is run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import clear_conversations, list_conversations


def main() -> None:
    before = list_conversations()
    print(f"Conversations before clearing: {len(before)}")

    clear_conversations()

    after = list_conversations()
    print(f"Conversations after clearing: {len(after)}")
    print("✓ Conversations database emptied." if not after else "✗ Conversations remained.")


if __name__ == "__main__":
    main()
