# Knowledge Assistant — chatbot over Azure AI Search (agentic retrieval)

A multi-turn chatbot backed by the Azure AI Search **Knowledge base `nova-kb`**
(agentic retrieval). The base plans queries, calls its **MCP-server knowledge
sources** (ServiceNow, Confluence) with `gpt-5.4-nano`, and returns a
**synthesized answer with inline `[ref_id:N]` citations**. **LangGraph**
orchestrates the turn; **Azure Cosmos DB** persists conversation history;
**Streamlit** is the UI.

## Architecture

```
Streamlit UI (app.py)
      │  question + session_id
      ▼
LangGraph StateGraph (graph.py)
  load_history ──► retrieve ──► persist
      │              │             │
  memory.py    knowledge_base.py  memory.py
 (Cosmos DB)   (nova-kb agentic   (Cosmos DB)
               retrieval + synth)
```

- **Retrieval + answer**: one `KnowledgeBaseRetrievalClient.retrieve()` call. We
  pass the conversation history as `messages` so the base's query planner
  resolves follow-ups. The base does planning → MCP tool calls → **answer
  synthesis**, so there is **no separate generation LLM** on our side.
- **Citations**: taken from the response `references` (ref_id, title, tool_name,
  score); the source label (ServiceNow/Confluence) is resolved from the
  `activity` records.
- **Memory**: Cosmos DB is the source of truth; a bounded window of history is
  sent to the base each turn.
- **Streaming**: the base returns the full answer in one response, so the UI
  renders it progressively in chunks (no server-side token stream).
- **Evaluation**: `eval/run_eval.py` scores answers offline (RAGAS / LLM-as-judge).
  This is the only component that still uses Azure OpenAI (as the judge model).

## Files

| File | Purpose |
|------|---------|
| `config.py` | Env-driven settings; auto-configures the corporate CA bundle |
| `knowledge_base.py` | `nova-kb` agentic retrieval (answer + citations + error handling) |
| `memory.py` | Cosmos DB conversation thread load/save |
| `graph.py` | LangGraph StateGraph + `answer()` UI helper |
| `app.py` | Streamlit chat UI |
| `llm.py` | Azure OpenAI client (eval judge only) |
| `smoke_test.py` | Retrieval-only smoke test |
| `eval/` | Offline evaluation harness + test dataset |

## Setup

```bash
# knowledgebases module is preview-only:
pip install --pre azure-search-documents
pip install -r requirements.txt
cp .env.example .env      # then fill in real values
```

Fill in `.env`:
- `AZURE_SEARCH_ENDPOINT` = `https://<search-service>.search.windows.net`
- `AZURE_SEARCH_KEY` (or `AUTH_MODE=identity`)
- `KNOWLEDGE_BASE_NAME=nova-kb` — this alone is enough; the base routes each
  question to the right source.
- `KNOWLEDGE_SOURCES=` — leave blank (only set it to force a subset of sources).
- `COSMOS_ENDPOINT`, `COSMOS_KEY` (needed only for the full app's history).
- `AZURE_OPENAI_*` (needed only to run the eval harness).
- On the corporate network, TLS is auto-handled via
  `C:\COLRUYT\CERTIFICATEBUNDLE\ca-bundle.pem`; override with `CA_BUNDLE=` if needed.

### ⚠️ Knowledge-source status
`nova-kb` has two MCP sources:
- **`nova-snow-mcp-ks-ext`** (ServiceNow) — **working**.
- **`nova-confluence-ks-ext`** (Confluence) — **missing its Confluence cloud ID /
  site URL**. Confluence questions come back as a "which cloudId?" clarifying
  reply (it degrades gracefully, no crash). Fix the cloud ID / site URL on that
  knowledge source in Foundry to enable it. No `KNOWLEDGE_SOURCES` change needed.
- **No Kibana source** exists yet — add one to `nova-kb` in Foundry to include it.

## Run

```bash
python smoke_test.py "Show me open ServiceNow incidents"   # retrieval only
streamlit run app.py                                        # full chatbot
python eval/run_eval.py                                     # offline scores
```

## Verification checklist

1. `smoke_test.py` prints a synthesized answer + references (verified against
   ServiceNow — returns live incidents).
2. In the UI, ask a ServiceNow question → answer + Sources panel.
3. Ask a follow-up → the base's planner uses the passed history.
4. Restart, re-enter the same **Session ID** → history rehydrates from Cosmos.
5. Once Confluence is fixed / Kibana added, they're picked up automatically.
