"""
Workshop pre-flight check.

Run this once before the workshop to confirm your environment is ready:

    python context_engineering_maf/validate_setup.py
    python context_engineering_maf/validate_setup.py --live  # optional

It does two things:
  1. OFFLINE — imports every Agent Framework API the notebooks use and builds the
     clients/agents/strategies/workflows. This catches install problems with no network.
  2. ONLINE  — with --live, checks your configured Azure chat and embeddings deployments.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import warnings
from pathlib import Path
from unittest.mock import patch

# Silence the framework's experimental-feature notices (they print absolute file paths).
warnings.filterwarnings("ignore", message=r".*experimental.*")

OK = "\033[92m✓\033[0m"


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
        SelectiveToolCallCompactionStrategy,
        TokenBudgetComposedStrategy,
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

    settings = {
        "azure_endpoint": "https://workshop.invalid",
        "api_key": "offline-test-key",
        "api_version": "2024-12-01-preview",
    }
    with patch("maf_utils.load_dotenv"):
        chat = get_chat_client("chat-test", **settings)
        emb = get_embedding_client("embed-test", **settings)
    assert chat.client.base_url.path == "/openai/deployments/chat-test/"
    assert emb.client.base_url.path == "/openai/deployments/embed-test/"
    print(f"{OK} chat and embedding clients target the Azure deployment paths")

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
    assert AgentSession.from_dict(session.to_dict()).state == session.state
    print(f"{OK} AgentSession.state scratchpad")

    # Compaction runs fully offline with a local summarizer (see notebook 3).
    asyncio.run(_compaction_offline())
    print(f"{OK} apply_compaction + SummarizationStrategy (offline)")

    # Construct the same workflow shapes as notebook 4 without calling the model.
    agents = [Agent(client=chat, name=name) for name in ("Writer", "Reviewer")]
    ConcurrentBuilder(participants=agents).build().as_agent()
    SequentialBuilder(participants=agents).build().as_agent()
    print(f"{OK} concurrent and sequential workflow construction")

    from progressive_tools import EVIDENCE, compare

    eager, progressive = asyncio.run(compare())
    assert eager["answer"] == progressive["answer"] == EVIDENCE
    assert progressive["trace"][0]["tools"] == ["discover_tools"]
    assert progressive["trace"][1]["tools"] == ["preview_runbook", "read_runbook_section"]
    assert progressive["trace"][-1]["tool_result_tokens"] < eager["trace"][-1]["tool_result_tokens"]
    assert progressive["estimated_total_input"] < eager["estimated_total_input"]
    print(f"{OK} progressive tools expanded mid-run and returned only the requested section")

    from IPython.core.inputtransformer2 import TransformerManager
    import nbformat

    transform = TransformerManager().transform_cell
    notebooks = sorted(Path(__file__).resolve().parent.glob("*.ipynb"))
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for i, cell in enumerate(notebook.cells, start=1):
            if cell.cell_type == "code":
                compile(transform(cell.source), f"{path.name}:cell {i}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    print(f"{OK} validated and compiled {len(notebooks)} notebooks")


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
    print("\n=== ONLINE checks (two Azure OpenAI requests) ===")

    from agent_framework import Agent

    from maf_utils import embed_texts, get_chat_client

    agent = Agent(client=get_chat_client(), instructions="Reply with exactly one word.")
    result = await agent.run("Say hello.")
    print(f"{OK} Azure chat replied: {result.text!r}")
    vectors = await embed_texts(["workshop setup check"])
    assert len(vectors) == 1 and vectors[0]
    print(f"{OK} Azure embeddings returned a vector of length {len(vectors[0])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="also call Azure chat and embeddings")
    args = parser.parse_args()
    offline_checks()
    if args.live:
        asyncio.run(online_check())
    print("\nDone.")


if __name__ == "__main__":
    main()
