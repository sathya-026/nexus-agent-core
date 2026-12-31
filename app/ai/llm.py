from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


from app.ai.prompts import build_system_prompt
from app.common.constants import AIProviderType
from app.config import settings

PROVIDER_MAP: dict[AIProviderType, str] = {
    AIProviderType.OPENAI: "openai",
    AIProviderType.GEMINI: "google_genai",
}

# The SDKs retry on their own by default (Gemini 5 times, OpenAI twice), so a failing
# provider made the user wait 20-30 seconds for an error. We turn that off and own the
# retry policy (agent/retry.py). Timeouts are per request phase, not for the whole reply.
CLIENT_POLICY: dict[str, Any] = {"max_retries": 0, "timeout": 30}

PROVIDER_KWARGS: dict[AIProviderType, dict[str, Any]] = {
    AIProviderType.OPENAI: {"stream_usage": True, "api_key": settings.openai_api_key, **CLIENT_POLICY},
    AIProviderType.GEMINI: {"api_key": settings.gemini_api_key, **CLIENT_POLICY},
}


def get_provider(llm_provider: str, llm_model: str, **overrides: Any) -> BaseChatModel:
    key: AIProviderType = AIProviderType(llm_provider.lower())
    provider: str | None = PROVIDER_MAP.get(key)
    if provider is None:
        raise ValueError(f"Unsupported llm_provider: {llm_provider}")

    thinking: dict[str, Any] = {}
    if key is AIProviderType.GEMINI:
        thinking = {"include_thoughts": True}
    elif key is AIProviderType.OPENAI and llm_model.startswith("gpt-6"):
        thinking = {"reasoning": {"effort": "low", "summary": "auto"}}

    kwargs: dict[str, Any] = {**PROVIDER_KWARGS.get(key, {}), **thinking, **overrides}
    return init_chat_model(model=llm_model, model_provider=provider, **kwargs)
