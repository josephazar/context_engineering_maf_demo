"""
Workshop pre-flight check.

Run this once before the workshop to confirm your environment is ready:

    source ../venv/bin/activate
    python validate_setup.py

It does two things:
  1. OFFLINE — imports every Agent Framework API the notebooks use and builds the
     clients/agents/strategies/workflows. This catches install problems with no network.
  2. ONLINE  — if Azure OpenAI credentials are present in .env, it makes one tiny real
     call to prove the deployment + key + endpoint are wired correctly.
"""

from __future__ import annotations

import asyncio
import os
import warnings

# Silence the framework's experimental-feature notices (they print absolute file paths).
warnings.filterwarnings("ignore", message=r".*experimental.*")

OK = "\033[92m✓\033[0m"
BAD = "\033[91m✗\033[0m"


def offline_checks() -> None:
    print("\n=== OFFLINE checks (no network) ===")

    # Core surface used across the four notebooks.
    from agent_framework import (  # noqa: F401
        Agent,
        AgentSession,
        ContextProvider,
        SessionContext,
        SummarizationStrategy,
        SlidingWindowStrategy,
        TruncationStrategy,
        ToolResultCompactionStrategy,
        apply_compaction,
        WorkflowBuilder,
        Message,
        tool,
    )
    from agent_framework.orchestrations import (  # noqa: F401
        ConcurrentBuilder,
        SequentialBuilder,
        HandoffBuilder,
    )
    print(f"{OK} imports (agent_framework core + orchestrations)")

    from maf_utils import get_chat_client, get_embedding_client

    # Build clients (does NOT call the network).
    chat = get_chat_client()
    inner = getattr(chat, "client", None) or getattr(chat, "_client", None)
    base = str(getattr(inner, "base_url", ""))
    assert "deployments" in base, base
    print(f"{OK} chat client -> {base}")

    emb = get_embedding_client()
    einner = getattr(emb, "client", None) or getattr(emb, "_client", None)
    print(f"{OK} embedding client -> {getattr(einner, 'base_url', '?')}")

    # A function tool with the default approval mode (auto-executes, no prompt).
    @tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    print(f"{OK} @tool decorator (approval_mode={getattr(add, 'approval_mode', '?')})")

    # Sessions carry a mutable state dict — the Agent Framework 'scratchpad'.
    session = AgentSession(session_id="check")
    session.state["k"] = "v"
    assert session.state == {"k": "v"}
    print(f"{OK} AgentSession.state scratchpad")

    # Compaction runs fully offline with a local summarizer (see notebook 3).
    asyncio.run(_compaction_offline())
    print(f"{OK} apply_compaction + SummarizationStrategy (offline)")


async def _compaction_offline() -> None:
    from typing import Any

    from agent_framework import ChatResponse, Message, SummarizationStrategy, apply_compaction

    class LocalSummarizer:
        async def get_response(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
            return ChatResponse(messages=[Message(role="assistant", contents=["(summary)"])])

    history = [Message(role="system", contents=["You are helpful."])]
    for i in range(8):
        history.append(Message(role="user", contents=[f"message {i}"]))
        history.append(Message(role="assistant", contents=[f"reply {i}"]))

    projected = await apply_compaction(
        history, strategy=SummarizationStrategy(client=LocalSummarizer(), target_count=4, threshold=2)
    )
    assert len(projected) < len(history), (len(projected), len(history))


async def online_check() -> None:
    print("\n=== ONLINE check (one real Azure OpenAI call) ===")
    if not os.getenv("AZURE_OPENAI_API_KEY") or not os.getenv("AZURE_OPENAI_ENDPOINT"):
        print(f"{BAD} Skipped: set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT in ../.env to run this.")
        return

    from agent_framework import Agent

    from maf_utils import get_chat_client

    agent = Agent(client=get_chat_client(), instructions="Reply with exactly one word.")
    try:
        result = await agent.run("Say hello.")
        print(f"{OK} Live call succeeded. Agent replied: {result.text!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"{BAD} Live call failed: {type(exc).__name__}: {exc}")
        print("    (A 401 means the request reached Azure but the key is wrong;")
        print("     a 404 means the deployment name does not exist on this endpoint.)")


def main() -> None:
    offline_checks()
    asyncio.run(online_check())
    print("\nDone.")


if __name__ == "__main__":
    main()
