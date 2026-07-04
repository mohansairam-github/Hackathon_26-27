"""Central configuration, loaded from environment variables / .env.

Import `settings` anywhere: `from config import settings`.

Retrieval uses Azure AI Search **agentic retrieval**: a Knowledge base
(formerly "knowledge agent") that fronts one or more knowledge sources
(ServiceNow / Confluence / Kibana). We call its retrieve endpoint instead of
querying indexes directly.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _configure_ca_bundle() -> None:
    """Point HTTP clients at a corporate CA bundle (TLS-inspecting proxy).

    Uses CA_BUNDLE from env if set, else the known Colruyt bundle if present.
    Sets REQUESTS_CA_BUNDLE (azure-core/requests, cosmos) and SSL_CERT_FILE
    (openai/httpx) so calls don't fail with self-signed-cert errors.
    """
    ca = _get("CA_BUNDLE")
    if not ca:
        default = r"C:\COLRUYT\CERTIFICATEBUNDLE\ca-bundle.pem"
        if os.path.exists(default):
            ca = default
    if ca:
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
        os.environ.setdefault("SSL_CERT_FILE", ca)


_configure_ca_bundle()


def _get_int(name: str, default: int) -> int:
    raw = _get(name)
    return int(raw) if raw else default


def _get_float(name: str, default: float) -> float:
    raw = _get(name)
    return float(raw) if raw else default


def _get_bool(name: str, default: bool = False) -> bool:
    raw = _get(name).lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _get_list(name: str) -> tuple[str, ...]:
    raw = _get(name)
    return tuple(s.strip() for s in raw.split(",") if s.strip())


def _get_json(name: str) -> dict:
    raw = _get(name)
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


@dataclass(frozen=True)
class Settings:
    # Auth: "key" -> use API keys below; "identity" -> DefaultAzureCredential.
    auth_mode: str = _get("AUTH_MODE", "key").lower()

    # --- Azure AI Search (agentic retrieval) ---
    search_endpoint: str = _get("AZURE_SEARCH_ENDPOINT")
    search_key: str = _get("AZURE_SEARCH_KEY")
    # Optional preview API version override (e.g. 2026-05-01-preview for answer
    # synthesis). Leave blank to use the SDK default.
    search_api_version: str = _get("AZURE_SEARCH_API_VERSION")

    # The Knowledge base name (from Foundry > Agentic retrieval > Knowledge bases).
    knowledge_base_name: str = _get("KNOWLEDGE_BASE_NAME")
    # Optional: restrict/target specific knowledge sources under the base.
    # Comma-separated. Empty = query all sources the base is configured with.
    knowledge_sources: tuple[str, ...] = _get_list("KNOWLEDGE_SOURCES")

    # Optional per-request headers for MCP-server knowledge sources that need
    # downstream auth. Provide as a JSON object matching the retrieve() headers
    # contract, e.g.:
    #   {"nova-snow-mcp-ks-ext-header-name": "Authorization",
    #    "nova-snow-mcp-ks-ext-header-value": "Bearer <token>"}
    kb_retrieve_headers: dict = field(default_factory=lambda: _get_json("KNOWLEDGE_SOURCE_HEADERS"))

    # --- Azure OpenAI (eval harness judge model only; not used by the chatbot) ---
    aoai_endpoint: str = _get("AZURE_OPENAI_ENDPOINT")
    aoai_key: str = _get("AZURE_OPENAI_KEY")
    aoai_api_version: str = _get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    chat_deployment: str = _get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")

    # --- Cosmos DB (conversation history) ---
    cosmos_endpoint: str = _get("COSMOS_ENDPOINT")
    cosmos_key: str = _get("COSMOS_KEY")
    cosmos_db: str = _get("COSMOS_DB", "chatbot")
    cosmos_container: str = _get("COSMOS_CONTAINER", "conversations")

    # --- Prompt tuning ---
    # How many prior turns to include when building the LLM/retrieval messages
    # (full history stays in Cosmos).
    history_window: int = _get_int("HISTORY_WINDOW", 8)

    # --- Retrieval relevance / determinism tuning ---
    # All optional; blank/0/false reproduces the original bare-request behavior.
    #
    # Per-source relevance knobs (sent on every knowledge-source params object):
    #   reranker_threshold  – drop retrieved docs below this reranker score
    #                         (Azure semantic reranker scale, ~0–4). 0 = unset.
    #   max_output_documents – cap docs per source AND on the overall request.
    #                         Service requires 50-200 when sent; 0 = unset.
    #   always_query_source – bypass source selection so every source is queried.
    reranker_threshold: float = _get_float("RERANKER_THRESHOLD", 0.0)
    max_output_documents: int = _get_int("MAX_OUTPUT_DOCUMENTS", 0)
    always_query_source: bool = _get_bool("ALWAYS_QUERY_SOURCE", False)

    # Query rewriting: resolve follow-ups / normalize the question with an Azure
    # OpenAI call (llm.py) BEFORE retrieval, for consistent standalone queries.
    #   send_query_as_intent – also pass the rewritten query as an explicit
    #                          `intents` entry, bypassing the KB's query planner.
    enable_query_rewrite: bool = _get_bool("ENABLE_QUERY_REWRITE", False)
    send_query_as_intent: bool = _get_bool("SEND_QUERY_AS_INTENT", False)

    # Confidence gating: if the best citation's reranker score is below this
    # (or there are no citations), return a low-confidence reply instead of a
    # possibly-wrong synthesized answer. 0 = off.
    min_reranker_score: float = _get_float("MIN_RERANKER_SCORE", 0.0)

    # Answer cache: identical (normalized) questions return identical answers.
    enable_answer_cache: bool = _get_bool("ENABLE_ANSWER_CACHE", False)
    answer_cache_size: int = _get_int("ANSWER_CACHE_SIZE", 256)

    @property
    def use_identity(self) -> bool:
        return self.auth_mode == "identity"


settings = Settings()
