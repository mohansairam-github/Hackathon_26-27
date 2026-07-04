"""Conversation history in Azure Cosmos DB.

Model: one document per session (partition key = /session_id) holding an
appended `messages` array. Simple to load/save for hackathon scale. If threads
grow very large, switch to one document per message with the same partition key.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache

from azure.cosmos import CosmosClient, PartitionKey, exceptions

from config import settings


def _credential():
    if settings.use_identity:
        from azure.identity import DefaultAzureCredential

        return DefaultAzureCredential()
    return settings.cosmos_key


@lru_cache(maxsize=1)
def _container():
    client = CosmosClient(settings.cosmos_endpoint, credential=_credential())
    db = client.create_database_if_not_exists(settings.cosmos_db)
    return db.create_container_if_not_exists(
        id=settings.cosmos_container,
        partition_key=PartitionKey(path="/session_id"),
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_thread(session_id: str) -> list[dict]:
    """Return the message list for a session, oldest first. Empty if none."""
    try:
        doc = _container().read_item(item=session_id, partition_key=session_id)
    except exceptions.CosmosResourceNotFoundError:
        return []
    return doc.get("messages", [])


def list_recent(limit: int = 8) -> list[dict]:
    """Return recent conversation threads, newest first.

    Cross-partition query ordered by `updated`. Each entry is
    ``{"session_id", "title", "updated"}`` where `title` is the first user
    message (truncated) or a fallback. Cross-partition queries carry extra RU
    cost but are fine at hackathon scale. Returns [] on any query error so the
    sidebar stays usable.
    """
    query = (
        "SELECT TOP @limit c.session_id, c.updated, c.messages "
        "FROM c ORDER BY c.updated DESC"
    )
    try:
        docs = list(
            _container().query_items(
                query=query,
                parameters=[{"name": "@limit", "value": limit}],
                enable_cross_partition_query=True,
            )
        )
    except exceptions.CosmosHttpResponseError:
        return []

    recent: list[dict] = []
    for doc in docs:
        title = "New conversation"
        for m in doc.get("messages", []):
            if m.get("role") == "user" and m.get("content"):
                text = m["content"].strip()
                title = text[:40] + ("…" if len(text) > 40 else "")
                break
        recent.append(
            {
                "session_id": doc.get("session_id", ""),
                "title": title,
                "updated": doc.get("updated", ""),
            }
        )
    return recent


def save_message(
    session_id: str,
    role: str,
    content: str,
    citations: list[dict] | None = None,
) -> None:
    """Append a message to the session thread (create the thread if new)."""
    container = _container()
    message = {
        "role": role,
        "content": content,
        "citations": citations or [],
        "ts": _now_iso(),
    }
    try:
        doc = container.read_item(item=session_id, partition_key=session_id)
    except exceptions.CosmosResourceNotFoundError:
        doc = {
            "id": session_id,
            "session_id": session_id,
            "created": _now_iso(),
            "messages": [],
        }
    doc["messages"].append(message)
    doc["updated"] = _now_iso()
    container.upsert_item(doc)
