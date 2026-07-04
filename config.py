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

    # --- Azure OpenAI (used for our streaming answer synthesis) ---
    aoai_endpoint: str = _get("AZURE_OPENAI_ENDPOINT")
    aoai_key: str = _get("AZURE_OPENAI_KEY")
    aoai_api_version: str = _get("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    chat_deployment: str = _get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
    # Embeddings are NOT needed for retrieval (the Knowledge base handles it).
    # Kept only for the offline eval harness (RAGAS context metrics).
    embed_deployment: str = _get("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")

    # --- Cosmos DB (conversation history) ---
    cosmos_endpoint: str = _get("COSMOS_ENDPOINT")
    cosmos_key: str = _get("COSMOS_KEY")
    cosmos_db: str = _get("COSMOS_DB", "chatbot")
    cosmos_container: str = _get("COSMOS_CONTAINER", "conversations")

    # --- Prompt tuning ---
    # How many prior turns to include when building the LLM/retrieval messages
    # (full history stays in Cosmos).
    history_window: int = _get_int("HISTORY_WINDOW", 8)

    @property
    def use_identity(self) -> bool:
        return self.auth_mode == "identity"


settings = Settings()
