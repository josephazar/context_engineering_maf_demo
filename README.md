# 🧱 Context Engineering with the Microsoft Agent Framework

A hands-on workshop that teaches **context engineering** — the discipline of putting *just the right information* in an agent's context window at each step — using the **Microsoft Agent Framework (MAF)** on **Azure OpenAI / Microsoft Foundry**.

Agents need context (instructions, knowledge, tool feedback) to do their job. The context window is finite, so curating what goes into it — at each step of the agent's trajectory — is the core engineering problem. This repo covers the four complementary strategies for doing that:

| Strategy | One-line idea |
|----------|---------------|
| ✍️ **Write** | Save context **outside** the window so it's available on demand |
| 🎯 **Select** | Pull the **right** context **into** the window for this step |
| 🗜️ **Compress** | Keep only the **tokens required** to perform the task |
| 🧩 **Isolate** | **Split** context across agents / environments so each stays focused |

Each strategy is taught in its own notebook, with heavy markdown explanation and runnable Azure OpenAI demos.

---

## 📓 The notebooks

All notebooks live in [`context_engineering_maf/`](context_engineering_maf/). Work through them in order:

| Notebook | Strategy | What you build |
|----------|----------|----------------|
| [`0_setup_and_intro.ipynb`](context_engineering_maf/0_setup_and_intro.ipynb) | — | Orientation, the OS/RAM mental model, your first Azure OpenAI agent |
| [`1_write_context.ipynb`](context_engineering_maf/1_write_context.ipynb) | ✍️ Write | Scratchpad (`AgentSession`), long-term memory (`ContextProvider`) |
| [`2_select_context.ipynb`](context_engineering_maf/2_select_context.ipynb) | 🎯 Select | Memory selection, tool "loadout", RAG over Azure embeddings |
| [`3_compress_context.ipynb`](context_engineering_maf/3_compress_context.ipynb) | 🗜️ Compress | `apply_compaction`, `SummarizationStrategy`, tool-output compaction |
| [`4_isolate_context.ipynb`](context_engineering_maf/4_isolate_context.ipynb) | 🧩 Isolate | Multi-agent orchestration, keeping heavy state out of the window |

Supporting files in the same folder:

- `maf_utils.py` — shared helpers (`get_chat_client()`, `get_embedding_client()`, token counting, Rich rendering)
- `validate_setup.py` — environment pre-flight check
- `README.md` — facilitator notes

**Advanced lab:** [Discover tools mid-run](context_engineering_maf/5_progressive_tool_discovery.ipynb)
compares eager tool exposure and a full runbook with progressive discovery and
read-by-section handles. The default trace exercises MAF against scripted model
responses; `python context_engineering_maf/progressive_tools.py --live` uses Azure.
The companion [LangGraph and MAF workshop](https://github.com/josephazar/agentic-ai-langchain-maf-workshop)
uses the same Polaris scenario for context-policy, retrieval, and durable-approval labs.

---

## 🚀 Quickstart

```bash
# 1. Create and activate a virtual environment (Python 3.11+; 3.12 recommended)
python3.12 -m venv .venv
source .venv/bin/activate           # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install the Microsoft Agent Framework stack
python -m pip install -r requirements.txt

# 3. Configure Azure OpenAI credentials
cp .env.example .env                # then edit .env with your values

# 4. (Optional) register a Jupyter kernel for the venv
python -m ipykernel install --user --name maf-workshop --display-name "Python (MAF workshop)"

# 5. Pre-flight check, then launch
python context_engineering_maf/validate_setup.py         # no credentials or network
python context_engineering_maf/validate_setup.py --live  # optional: one chat + one embedding request
cd context_engineering_maf
jupyter lab                         # select the "Python (MAF workshop)" kernel
```

### Environment variables

Copy `.env.example` to `.env` and fill in your Azure OpenAI / Microsoft Foundry values:

```
AZURE_OPENAI_API_KEY=your-azure-openai-key
AZURE_OPENAI_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4.1-mini
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=<your-embedding-deployment>
```

> These notebooks use **API-key** authentication (no `az login` required). The chat client is driven through `OpenAIChatCompletionClient`, which targets your Azure **deployment** when an `azure_endpoint` is supplied.

---

## 🗺️ How MAF maps to the concepts

| Concept | Microsoft Agent Framework primitive |
|---------|--------------------------------------|
| Short-term scratchpad | `AgentSession` (history + mutable `.state`) |
| Long-term memory | `ContextProvider` + `MemoryStore` / Redis / Mem0 / Cosmos providers |
| Inject context per step | `ContextProvider.before_run` → `extend_instructions` / `extend_tools` / `extend_messages` |
| Knowledge retrieval (RAG) | a function `@tool` doing embedding search via `OpenAIEmbeddingClient` |
| Conversation summarization | `SummarizationStrategy` + `apply_compaction` |
| Trim / drop old turns | `SlidingWindowStrategy`, `TruncationStrategy` |
| Compress tool output | `SelectiveToolCallCompactionStrategy`, `ToolResultCompactionStrategy` |
| Multi-agent | `agent_framework.orchestrations` (`Sequential` / `Concurrent` / `Handoff` / `Magentic`), `WorkflowBuilder` |

---

## Requirements

- Python 3.11+ (tested on 3.12)
- An Azure OpenAI / Microsoft Foundry resource with a chat deployment (e.g. `gpt-4.1-mini`) and an embedding deployment

See [`requirements.txt`](requirements.txt) for the pinned package versions.

### Updating dependencies

Refresh the exact MAF subpackage pins together in a fresh environment, run
`python -m pip check` and the offline validator, then run `--live` and the changed
notebooks with your Azure deployments. The offline checks run on pushes and PRs.
Use the named subpackages rather than the `agent-framework` metapackage,
following [Microsoft's package guidance](https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-repository-update/).

---

## Author

Joseph Azar
