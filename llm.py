"""Azure OpenAI client factory.

The chatbot itself no longer calls Azure OpenAI for generation — the Knowledge
base (nova-kb) synthesizes answers with its own model (gpt-5.4-nano). This
client is used ONLY by the offline eval harness (LLM-as-judge / RAGAS).
"""
from __future__ import annotations

from functools import lru_cache

from openai import AzureOpenAI

from config import settings


@lru_cache(maxsize=1)
def client() -> AzureOpenAI:
    if settings.use_identity:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(),
            "https://cognitiveservices.azure.com/.default",
        )
        return AzureOpenAI(
            azure_endpoint=settings.aoai_endpoint,
            api_version=settings.aoai_api_version,
            azure_ad_token_provider=token_provider,
        )
    return AzureOpenAI(
        azure_endpoint=settings.aoai_endpoint,
        api_version=settings.aoai_api_version,
        api_key=settings.aoai_key,
    )
