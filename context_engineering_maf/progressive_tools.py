"""Trace the real MAF tool loop with either scripted replies or live Azure."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import Literal

import httpx
from agent_framework import FunctionInvocationContext, tool
from agent_framework.openai import OpenAIChatCompletionClient
from openai import AsyncAzureOpenAI

HANDLE = "polaris-runbook"
QUESTION = "Using the Polaris runbook, what condition requires pausing the backfill?"
EVIDENCE = "Pause the backfill when ledger reconciliation is more than 15 minutes behind."
SECTIONS = {
    "overview": "Project Polaris is migrating the billing platform with dual writes during validation.",
    "recovery": EVIDENCE,
    "appendix": "\n".join(
        f"Rehearsal {i}: Recorded a routine handoff; no reconciliation trigger was evaluated."
        for i in range(1, 121)
    ),
}


@tool
def preview_runbook() -> str:
    """Read a short runbook preview with a handle and the available section names."""
    return json.dumps({"handle": HANDLE, "sections": list(SECTIONS), "preview": SECTIONS["overview"]})


@tool
def read_runbook_section(handle: str, section: Literal["overview", "recovery", "appendix"]) -> str:
    """Read one section of the Polaris runbook using its handle."""
    if handle != HANDLE:
        return "Unknown handle."
    return SECTIONS[section]


@tool
def discover_tools(topic: Literal["release", "scheduling"], ctx: FunctionInvocationContext) -> str:
    """Load the relevant specialist tools for the next step of this run."""
    if topic == "release":
        ctx.add_tools([preview_runbook, read_runbook_section])
        ctx.remove_tools("discover_tools")
        return "The runbook tools are available now. Call preview_runbook first."
    ctx.add_tools(team_hours)
    return "The team_hours tool is available now."


@tool
def full_runbook() -> str:
    """Read the entire Polaris runbook, including all appendices."""
    return "\n\n".join(f"[{name}]\n{text}" for name, text in SECTIONS.items())


@tool
def team_hours() -> str:
    """Return the team's ordinary office hours."""
    return "09:00-17:00"


@tool
def list_environments() -> str:
    """List non-production environments."""
    return "demo, staging"


def scripted_reply(request: httpx.Request) -> httpx.Response:
    """A predictable model for teaching and testing the framework's actual tool loop."""
    payload = json.loads(request.content)
    tools = {item["function"]["name"] for item in payload.get("tools", [])}
    results = [msg["content"] for msg in payload["messages"] if msg["role"] == "tool"]
    call = None
    if not results:
        call = ("discover_tools", {"topic": "release"}) if "discover_tools" in tools else ("full_runbook", {})
    elif "full_runbook" not in tools and len(results) == 1:
        call = ("preview_runbook", {})
    elif "full_runbook" not in tools and len(results) == 2:
        call = ("read_runbook_section", {"handle": HANDLE, "section": "recovery"})
    if call:
        name, arguments = call
        if name not in tools:
            raise AssertionError(f"Expected {name} to be exposed, got {sorted(tools)}.")
        message = {"role": "assistant", "tool_calls": [{
            "id": f"call_{len(results)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}
    else:
        assert EVIDENCE in results[-1], "The model did not receive the evidence."
        message = {"role": "assistant", "content": EVIDENCE}
    return httpx.Response(200, json={
        "id": "polaris", "object": "chat.completion", "created": 1, "model": "scripted",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if call else "stop"}],
    })


def estimate_tokens(value: list) -> int:
    return (len(json.dumps(value).encode("utf-8")) + 3) // 4 if value else 0


async def run_demo(mode: Literal["eager", "progressive"], *, live: bool = False) -> dict:
    if mode not in ("eager", "progressive"):
        raise ValueError(f"Unknown mode: {mode}")
    trace = []

    async def observe(request: httpx.Request) -> None:
        payload = json.loads(request.content)
        tools = payload.get("tools", [])
        messages = payload["messages"]
        result_messages = [msg["content"] for msg in messages if msg["role"] == "tool"]
        trace.append({
            "call": len(trace) + 1,
            "tools": [item["function"]["name"] for item in tools],
            "tool_result_tokens": estimate_tokens(result_messages),
            "estimated_input_tokens": estimate_tokens(messages) + estimate_tokens(tools),
        })

    if live:
        from dotenv import load_dotenv
        from pathlib import Path

        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        endpoint, key = os.environ["AZURE_OPENAI_ENDPOINT"], os.environ["AZURE_OPENAI_API_KEY"]
        deployment = os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"]
        version = os.getenv("AZURE_OPENAI_API_VERSION") or "2024-12-01-preview"
    else:
        endpoint, key, deployment, version = "https://example.invalid", "offline", "scripted", "2024-12-01-preview"

    transport = None if live else httpx.MockTransport(scripted_reply)
    async with httpx.AsyncClient(transport=transport, event_hooks={"request": [observe]}) as http:
        async with AsyncAzureOpenAI(
            azure_endpoint=endpoint, azure_deployment=deployment, api_key=key, api_version=version,
            http_client=http, timeout=60, max_retries=0,
        ) as sdk:
            client = OpenAIChatCompletionClient(model=deployment, async_client=sdk)
            if mode == "eager":
                tools, guide = [full_runbook, team_hours, list_environments], "Call full_runbook to read the evidence."
            else:
                tools = [discover_tools]
                guide = "Discover release tools. Preview the runbook, then read only its recovery section."
            agent = client.as_agent(
                tools=tools, instructions=f"{guide} Answer using only the tool evidence, in one sentence."
            )
            response = await agent.run(QUESTION)
            usage = response.usage_details
    return {
        "mode": mode, "model": "live Azure" if live else "scripted (no network)", "answer": response.text,
        "trace": trace, "estimated_total_input": sum(row["estimated_input_tokens"] for row in trace),
        "provider_input_tokens": (usage or {}).get("input_token_count"),
    }


async def compare(*, live: bool = False) -> list[dict]:
    return [await run_demo("eager", live=live), await run_demo("progressive", live=live)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use the configured Azure chat deployment")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(compare(live=args.live)), indent=2))


if __name__ == "__main__":
    main()
