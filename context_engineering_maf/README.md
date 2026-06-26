# 🧱 Context Engineering with the Microsoft Agent Framework

A hands-on workshop that teaches **context engineering** — the discipline of putting *just the right information* in an agent's context window at each step — using the **Microsoft Agent Framework (MAF)** on **Azure OpenAI / Microsoft Foundry**.

It is a re-implementation of the classic LangGraph "context engineering" material (in `../context_engineering/`) for teams building on Microsoft Foundry. Same concepts, Microsoft primitives.

---

## The four strategies

| Notebook | Strategy | What you build |
|----------|----------|----------------|
| `0_setup_and_intro.ipynb` | — | Orientation, the OS/RAM mental model, your first Azure OpenAI agent |
| `1_write_context.ipynb` | ✍️ **Write** | Scratchpad (`AgentSession`), long-term memory (`ContextProvider`) |
| `2_select_context.ipynb` | 🎯 **Select** | Memory selection, tool "loadout", RAG over Azure embeddings |
| `3_compress_context.ipynb` | 🗜️ **Compress** | `apply_compaction`, `SummarizationStrategy`, tool-output compaction |
| `4_isolate_context.ipynb` | 🧩 **Isolate** | Multi-agent orchestration, keeping heavy state out of the window |

Work through them in order — each builds on the last.

---

## Setup

From the **repo root** (one level up):

```bash
# 1. Create & activate the virtual environment (Python 3.10+)
python -m venv venv
source venv/bin/activate                # Windows: venv\Scripts\activate

# 2. Install the Microsoft Agent Framework stack
pip install -r requirements.txt

# 3. Add your Azure OpenAI credentials to .env (replace <KEY> with your real key)
#    AZURE_OPENAI_API_KEY=<KEY>
#    AZURE_OPENAI_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
#    AZURE_OPENAI_API_VERSION=2024-12-01-preview
#    AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4.1-mini
#    AZURE_OPENAI_EMBEDDING_DEPLOYMENT=textembedding-test-exquitech

# 4. Pre-flight check (offline checks + one real Azure call if your key is set)
cd context_engineering_maf
python validate_setup.py

# 5. Launch
jupyter lab        # or: jupyter notebook
```

> **No Azure AD / `az login` needed.** These notebooks use **API-key** auth. `maf_utils.get_chat_client()` reads your `.env` and points the Agent Framework's chat client at your Azure **deployment**.

---

## How MAF maps to the concepts

| Concept | Microsoft Agent Framework primitive |
|---------|--------------------------------------|
| Short-term scratchpad | `AgentSession` (history + mutable `.state`) |
| Long-term memory | `ContextProvider` + `MemoryStore` / Redis / Mem0 / Cosmos providers |
| Inject context per step | `ContextProvider.before_run` → `context.extend_instructions / extend_tools / extend_messages` |
| Knowledge retrieval (RAG) | a function `@tool` doing embedding search via `OpenAIEmbeddingClient` |
| Conversation summarization | `SummarizationStrategy` + `apply_compaction` |
| Trim / drop old turns | `SlidingWindowStrategy`, `TruncationStrategy` |
| Compress tool output | `SelectiveToolCallCompactionStrategy`, `ToolResultCompactionStrategy` |
| Multi-agent | `agent_framework.orchestrations` (`Sequential/Concurrent/Handoff/Magentic`), `WorkflowBuilder` |
| Sandboxed execution | `HostedCodeInterpreterTool`, `agent_framework.hyperlight` |

---

## Files

| File | Purpose |
|------|---------|
| `0…4_*.ipynb` | The five teaching notebooks |
| `maf_utils.py` | Shared helpers — `get_chat_client()`, `get_embedding_client()`, token counting, Rich rendering |
| `validate_setup.py` | Environment pre-flight check (run before the workshop) |

---

## Facilitator notes

- **Budget ~90 minutes.** Notebook 0 (15 min) → one notebook per strategy (~15–20 min each).
- **The model.** Demos use the deployment in `AZURE_OPENAI_DEPLOYMENT_NAME` (e.g. `gpt-4.1-mini`). Any chat deployment works.
- **Cost is tiny.** Prompts are small; the most expensive cell is the summarization demo in notebook 3.
- **Offline-runnable cells.** All compaction *structure* demos (notebook 3, Steps 3–4) and the validator's offline checks run **without** any API call — useful for explaining mechanics even if the key isn't live yet.
- **`@tool` auto-executes** (`approval_mode="never_require"` by default), so tool demos won't pause for approval. In production, set `approval_mode="always_require"` for human confirmation.
