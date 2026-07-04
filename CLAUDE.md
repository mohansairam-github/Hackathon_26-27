# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A multi-turn IT knowledge-assistant chatbot ("Nova" / "Knowledge Hub") built on
**Azure AI Search agentic retrieval**. The core design decision that shapes
everything: there is **no generation LLM in our pipeline**. A single Azure AI
Search **Knowledge base (`nova-kb`)** does query planning → calls its MCP-server
knowledge sources (ServiceNow, Confluence) → and synthesizes the final answer
with inline `[ref_id:N]` citations, all server-side, in one `retrieve()` call.
Our code only orchestrates the turn, persists history, and renders the UI.

## Commands

```bash
# Install — the knowledgebases module is PREVIEW-only, so --pre is mandatory:
pip install --pre azure-search-documents
pip install -r requirements.txt
cp .env.example .env      # then fill in real values

python smoke_test.py "Show me open ServiceNow incidents"   # retrieval only, no UI/Cosmos
streamlit run app.py                                        # full chatbot
python eval/run_eval.py [dataset.jsonl] [--out results.csv] # offline scoring
```

There is no test suite, linter, or build step. `smoke_test.py` is the fastest
way to verify a change to retrieval end-to-end (it hits the live Knowledge base
but skips Cosmos and the UI). `eval/run_eval.py` runs `eval/dataset.jsonl`
through retrieval and scores with RAGAS, falling back to an LLM-as-judge if
RAGAS can't be wired up.

## Architecture / data flow

```
Streamlit UI (app.py)  ── question + session_id ──►  LangGraph (graph.py)
                                                       load_history → retrieve → persist
                                                            │            │           │
                                                        memory.py  knowledge_base.py  memory.py
                                                        (Cosmos)   (nova-kb retrieve)  (Cosmos)
```

- **`knowledge_base.py`** is the heart. `retrieve(messages, sources=None)` sends
  the conversation window as `messages` (so the base's planner resolves
  follow-ups) and returns `{"answer", "citations", "activity", "error"}`. On an
  `HttpResponseError` it returns a friendly `error` string instead of raising —
  the UI must stay usable. Answer/citations are parsed defensively from the SDK
  response objects (see `_extract_answer` / `_extract_citations`).

- **Knowledge-source "kind" matching is a real constraint**: each source
  declares a kind (`searchIndex` / `mcpServer` / `web`) and the retrieve request
  must send params of the matching class, or the service rejects it with
  `InvalidRequestParameter`. `_source_kinds()` discovers kinds from the service
  and `_build_ks_params()` maps each to `_PARAMS_BY_KIND`, defaulting to
  `SearchIndexKnowledgeSourceParams`. When adding a new source kind, extend
  `_PARAMS_BY_KIND` and import the matching params class.

- **`graph.py`** is deliberately thin (no generation node). Two compiled graphs:
  `build_graph()` includes the `persist` node (used by `run_once()` for eval);
  `_retrieval_graph()` omits it. The UI helper `answer()` uses the
  no-persist graph, then `_chunk()`s the already-complete answer into pieces so
  Streamlit *renders* progressively — there is no server-side token stream. It
  persists to Cosmos only after the generator fully emits.

- **`memory.py`** — Cosmos DB, one document per session (partition key
  `/session_id`) with an appended `messages` array. `history_window` (env, default
  8) bounds how many turns are sent back to the base each turn; full history stays
  in Cosmos. `list_recent()` does a cross-partition query for the sidebar.

- **`config.py`** — all settings come from env/`.env` via the frozen `settings`
  dataclass; import as `from config import settings`. It auto-configures the
  corporate CA bundle on import (`REQUESTS_CA_BUNDLE` + `SSL_CERT_FILE`) — needed
  behind the TLS-inspecting proxy. `KNOWLEDGE_BASE_NAME` alone is enough to route
  questions; `KNOWLEDGE_SOURCES` only restricts to a subset.

- **`tracing.py`** — optional LangSmith. The base's steps happen server-side and
  are invisible to LangSmith, so `emit_activity_runs()` replays the response's
  `activity` breakdown (query planning, each MCP call, synthesis) as child runs
  with correct `usage_metadata` token accounting. Entirely no-op and
  failure-swallowing when LangSmith is absent or tracing is off — observability
  must never break retrieval. `knowledge_base.retrieve` is wrapped in a
  `@traceable` that is likewise a no-op passthrough when LangSmith is missing.

- **`llm.py`** — Azure OpenAI client used **only** by the eval harness (judge
  model). The chatbot does not call it.

## Conventions & gotchas

- **Auth mode**: `AUTH_MODE=key` (default) uses API keys; `identity` uses
  `DefaultAzureCredential`. Every client factory (`knowledge_base`, `memory`,
  `llm`) branches on `settings.use_identity` — follow that pattern for new clients.
- Client factories are `@lru_cache(maxsize=1)` singletons; don't construct clients
  per-call.
- **Source status** (from README): `nova-snow-mcp-ks-ext` (ServiceNow) works;
  `nova-confluence-ks-ext` is missing its Confluence cloud ID (degrades to a
  clarifying reply, no crash); no Kibana source exists yet. New sources added to
  `nova-kb` in Foundry are picked up automatically — `base_source_names()` reads
  the base's own source list rather than trusting the env var.
- The UI's `SOURCE_CATALOG` maps raw source names to friendly labels/badges via
  substring rules in `_SOURCE_STYLES` (first match wins, ordered specific →
  general). Sidebar toggles pass a restricted `sources` list into retrieval;
  disabling all sources is blocked.
