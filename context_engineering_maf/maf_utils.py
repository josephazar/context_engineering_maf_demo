"""
Shared helpers for the **Context Engineering with the Microsoft Agent Framework** workshop.

Everything in this module is deliberately small and readable — it is meant to be
*teaching* code. The two things you will use in almost every notebook are:

    from maf_utils import get_chat_client, get_embedding_client

`get_chat_client()` returns a Microsoft Agent Framework chat client that is wired to
**Azure OpenAI** using the credentials in your `.env` file. Under the hood the Agent
Framework detects the `azure_endpoint` argument and builds an `openai.AsyncAzureOpenAI`
client that routes to your *deployment* (e.g. `gpt-4.1-mini`), so everything you build on
top of it talks to Azure OpenAI / Microsoft Foundry — not the public OpenAI API.

The rest of the helpers are pretty-printers (built on `rich`) and a token counter so the
notebooks can *show* what context engineering does to the prompt.
"""

from __future__ import annotations

import os
import warnings

# Silence the framework's "experimental feature" notices. They print absolute file paths
# (e.g. /Users/<you>/.../agent_framework/_skills.py) and clutter notebook output. This must
# run BEFORE agent_framework is imported — which is why every notebook imports maf_utils first.
warnings.filterwarnings("ignore", message=r".*experimental.*")

from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Agent Framework chat + embedding clients (these ship in `agent-framework-openai`)
from agent_framework.openai import OpenAIChatCompletionClient, OpenAIEmbeddingClient

console = Console()

# --------------------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------------------

# Load the repo-root .env once on import. The workshop keeps a single .env at the project
# root (one directory above this file) so every notebook shares the same credentials.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _REPO_ROOT / ".env"
# override=True so a corrected .env wins over any stale value already in the shell
# (you still must RESTART THE KERNEL after editing .env — these are read once at import).
load_dotenv(_ENV_PATH, override=True)

# The exact variable names the user already has in their Azure OpenAI / Foundry resource.
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")


def _require(name: str, value: str | None) -> str:
    if not value:
        raise RuntimeError(
            f"Environment variable {name!r} is not set.\n"
            f"Add it to {_ENV_PATH} (see .env.example) and RESTART THE KERNEL."
        )
    # Catch the un-replaced placeholder so you get a clear message, not a cryptic 401.
    if "<" in value or ">" in value or value.strip() in {"<KEY>", "your-azure-openai-key"}:
        raise RuntimeError(
            f"{name} still looks like a PLACEHOLDER (got {value!r}).\n"
            f"Edit {_ENV_PATH} and replace it with your real value, then RESTART THE KERNEL.\n"
            f"(Do not wrap the value in quotes, and remove any < > angle brackets.)"
        )
    return value.strip()


# --------------------------------------------------------------------------------------
# Clients
# --------------------------------------------------------------------------------------

def get_chat_client(
    deployment: str | None = None,
    **overrides: Any,
) -> OpenAIChatCompletionClient:
    """Return an Agent Framework chat client wired to **Azure OpenAI**.

    We use ``OpenAIChatCompletionClient`` (the Chat Completions API) because it is the
    most broadly compatible surface for Azure OpenAI + the ``2024-12-01-preview`` API
    version. When you pass ``azure_endpoint`` + ``api_version``, the Agent Framework
    builds an ``AsyncAzureOpenAI`` client internally, so ``model`` here is your Azure
    **deployment name**, not a public model id.

    Why not ``AzureOpenAIChatClient``? In the current package split that dedicated class
    lives in a separate, lagging package. Driving Azure OpenAI through
    ``OpenAIChatCompletionClient`` is the version-stable path and needs no extra installs.
    """
    return OpenAIChatCompletionClient(
        model=deployment or _require("AZURE_OPENAI_DEPLOYMENT_NAME", AZURE_OPENAI_DEPLOYMENT_NAME),
        api_key=_require("AZURE_OPENAI_API_KEY", AZURE_OPENAI_API_KEY),
        azure_endpoint=_require("AZURE_OPENAI_ENDPOINT", AZURE_OPENAI_ENDPOINT),
        api_version=AZURE_OPENAI_API_VERSION,
        **overrides,
    )


def get_embedding_client(deployment: str | None = None, **overrides: Any) -> OpenAIEmbeddingClient:
    """Return an Agent Framework embedding client wired to your Azure embedding deployment."""
    return OpenAIEmbeddingClient(
        model=deployment or _require("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", AZURE_OPENAI_EMBEDDING_DEPLOYMENT),
        api_key=_require("AZURE_OPENAI_API_KEY", AZURE_OPENAI_API_KEY),
        azure_endpoint=_require("AZURE_OPENAI_ENDPOINT", AZURE_OPENAI_ENDPOINT),
        api_version=AZURE_OPENAI_API_VERSION,
        **overrides,
    )


async def embed_texts(texts: list[str], client: OpenAIEmbeddingClient | None = None) -> list[list[float]]:
    """Embed a list of strings and return plain Python vectors (one per input)."""
    client = client or get_embedding_client()
    generated = await client.get_embeddings(texts)
    # `GeneratedEmbeddings` is list-like; each item is an `Embedding` with a `.vector`.
    return [list(item.vector) for item in generated]


# --------------------------------------------------------------------------------------
# Token counting (so notebooks can *measure* compression)
# --------------------------------------------------------------------------------------

def count_tokens(text: str, model_hint: str = "gpt-4o") -> int:
    """Approximate token count using tiktoken. Good enough for before/after comparisons."""
    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model(model_hint)
        except KeyError:
            enc = tiktoken.get_encoding("o200k_base")
        return len(enc.encode(text))
    except Exception:
        # Fall back to a rough heuristic (~4 chars/token) if tiktoken is unavailable.
        return max(1, len(text) // 4)


def _content_payload(content: Any) -> str:
    """Best-effort text payload of a single Content (handles tool calls/results)."""
    text = getattr(content, "text", None)
    if text:
        return text
    result = getattr(content, "result", None)
    if result is not None:
        return str(result)
    name = getattr(content, "name", None)
    args = getattr(content, "arguments", None)
    if name or args:
        return f"{name or ''}({args or ''})"
    return ""


def message_payload(message: Any) -> str:
    """Full textual payload of a Message, INCLUDING tool-call/result content.

    Plain `message.text` is empty for tool messages, which would make a token count
    undercount big retrieved documents. This counts the actual payload so before/after
    comparisons in the Compress notebook are honest.
    """
    text = getattr(message, "text", None)
    if text:
        return text
    return " ".join(_content_payload(c) for c in (getattr(message, "contents", []) or []))


def count_message_tokens(messages: Iterable[Any]) -> int:
    """Sum approximate tokens across `Message` objects, counting tool payloads too."""
    return sum(count_tokens(message_payload(m)) for m in messages)


# --------------------------------------------------------------------------------------
# Pretty printing
# --------------------------------------------------------------------------------------

_ROLE_STYLE = {
    "system": ("⚙️  System", "white"),
    "user": ("🧑 User", "blue"),
    "assistant": ("🤖 Assistant", "green"),
    "tool": ("🔧 Tool", "yellow"),
}


def _message_text(message: Any) -> str:
    """Best-effort human-readable rendering of a Message (incl. tool calls/results)."""
    text = getattr(message, "text", None)
    if text:
        return text
    # No plain text — describe the structured contents (e.g. function calls / results).
    parts: list[str] = []
    for content in getattr(message, "contents", []) or []:
        ctype = getattr(content, "type", content.__class__.__name__)
        if ctype == "function_call":
            parts.append(f"🔧 calls {getattr(content, 'name', '?')}({getattr(content, 'arguments', '')})")
        elif ctype == "function_result":
            result = getattr(content, "result", "")
            parts.append(f"↩️  tool result: {result}")
        else:
            payload = _content_payload(content)
            parts.append(payload if payload else f"<{ctype}>")
    return "\n".join(parts) or "(no text content)"


def _panel(content: str, title: str, color: str):
    """A Rich panel whose BODY is rendered literally (brackets in LLM/tool output are
    not misinterpreted as Rich markup); the title keeps markup for emoji/labels."""
    from rich.text import Text

    return Panel(Text(content), title=title, border_style=color, expand=True)


def render_messages(messages_or_response: Any, title: str | None = None) -> None:
    """Pretty-print a list of `Message` objects, or an `AgentResponse`, with Rich panels."""
    # Accept an AgentResponse directly.
    messages = getattr(messages_or_response, "messages", None)
    if messages is None:
        messages = messages_or_response

    if title:
        console.rule(f"[bold]{title}")

    for m in messages:
        role = str(getattr(m, "role", "")).lower().split(".")[-1]
        label, color = _ROLE_STYLE.get(role, (f"📝 {role or 'message'}", "white"))
        author = getattr(m, "author_name", None)
        if author:
            label = f"{label} · {author}"
        console.print(_panel(_message_text(m), label, color))


def render_response(response: Any, title: str | None = None) -> None:
    """Print just the final text of an AgentResponse inside a single panel."""
    if title:
        console.rule(f"[bold]{title}")
    console.print(_panel(str(getattr(response, "text", response)), "🤖 Assistant", "green"))


def compare_token_counts(before: int, after: int, label_before: str = "Before", label_after: str = "After") -> None:
    """Render a small table comparing two token counts (used in the Compress notebook)."""
    table = Table(title="Context size", show_header=True, header_style="bold")
    table.add_column("Stage")
    table.add_column("Tokens", justify="right")
    table.add_row(label_before, f"{before:,}")
    table.add_row(label_after, f"{after:,}")
    if before:
        saved = before - after
        pct = 100 * saved / before
        table.add_row("Saved", f"{saved:,}  ({pct:.0f}%)")
    console.print(table)


def section(title: str) -> None:
    """A bold rule used to visually separate steps in a notebook cell."""
    console.rule(f"[bold cyan]{title}")
