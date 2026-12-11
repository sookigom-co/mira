"""LLM provider package — factory entry point."""

from __future__ import annotations

from mira.config import LLMConfig, LLMFailoverConfig
from mira.llm.base import LLMProviderProtocol


def create_llm(config: LLMConfig) -> LLMProviderProtocol:
    """Create the configured provider, wrapped for usage-limit failover when set."""
    if not isinstance(config.failover, LLMFailoverConfig):
        return _create_provider(config)
    from mira.llm.failover import FailoverLLM, failover_llm_config

    primary = _create_provider(config.model_copy(update={"failover": None}))
    secondary = _create_provider(failover_llm_config(config))
    return FailoverLLM(primary, secondary, config)  # type: ignore[return-value]


def _create_provider(config: LLMConfig) -> LLMProviderProtocol:
    """Create the appropriate LLM provider based on config.provider."""
    if config.provider == "bedrock":
        from mira.llm.bedrock import BedrockProvider

        return BedrockProvider(config)

    if config.provider in {"codex-cli", "codex_cli", "codex"}:
        from mira.llm.codex_cli import CodexCLIProvider

        return CodexCLIProvider(config)

    if config.provider in {"claude-cli", "claude_cli", "claude-code"}:
        from mira.llm.claude_cli import ClaudeCLIProvider

        return ClaudeCLIProvider(config)

    if config.api_style == "responses":
        from mira.llm.responses import ResponsesProvider

        return ResponsesProvider(config)

    # Default: OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama, etc.)
    from mira.llm.provider import LLMProvider

    return LLMProvider(config)
