"""LLM access layer. Everything that talks to a model goes through ``LLMClient``."""

from paperclip.llm.client import (
    Backend,
    BackendResponse,
    Completion,
    LiteLLMBackend,
    LLMClient,
    LLMError,
    LLMRequest,
    MissingAPIKeyError,
    TransientLLMError,
    require_api_key,
)

__all__ = [
    "Backend",
    "BackendResponse",
    "Completion",
    "LLMClient",
    "LLMError",
    "LLMRequest",
    "LiteLLMBackend",
    "MissingAPIKeyError",
    "TransientLLMError",
    "require_api_key",
]
