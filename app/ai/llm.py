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

PROVIDER_KWARGS: dict[AIProviderType, dict[str, Any]] = {
    AIProviderType.OPENAI: {"stream_usage": True, "api_key": settings.openai_api_key},
    AIProviderType.GEMINI: {"api_key": settings.gemini_api_key},
}


def get_provider(llm_provider: str, llm_model: str, **overrides) -> BaseChatModel:
    key = AIProviderType(llm_provider.lower())  # ValueError on unknown value
    provider = PROVIDER_MAP.get(key)
    if provider is None:
        raise ValueError(f"Unsupported llm_provider: {llm_provider}")
    kwargs = {**PROVIDER_KWARGS.get(key, {}), **overrides}
    return init_chat_model(model=llm_model, model_provider=provider, **kwargs)
