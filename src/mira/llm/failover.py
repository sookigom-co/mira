"""Switch to a secondary LLM connection while the primary one is out of usage limit."""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import UTC, datetime
from typing import Any

from mira.config import LLMConfig

logger = logging.getLogger(__name__)

_USAGE_LIMIT_RE = re.compile(
    r"usage limit"
    r"|hit your limit"
    r"|\b(?:hour|daily|weekly|session|opus|sonnet) limit reached"
    r"|out of extra usage"
    r"|rate_limit_error"
    r"|credit balance is too low"
    r"|insufficient_quota"
    r"|exceeded your current quota"
    r"|(?:api error|status)\W{0,3}429\b",
    re.IGNORECASE,
)
_RESET_EPOCH_RE = re.compile(r"limit reached\|(\d{9,11})", re.IGNORECASE)
_MAX_RESET_WAIT_SECONDS = 7 * 24 * 3600

# Primary connection key -> epoch seconds until which the primary is skipped.
_primary_unavailable_until: dict[str, float] = {}


def is_usage_limit_text(text: str) -> bool:
    return bool(_USAGE_LIMIT_RE.search(text or ""))


def _error_texts(exc: BaseException) -> list[str]:
    texts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(texts) < 8:
        seen.add(id(current))
        texts.append(str(current))
        current = current.__cause__ or current.__context__
    return texts


def is_usage_limit_error(exc: BaseException) -> bool:
    if getattr(exc, "code", None) == "claude_usage_limit":
        return True
    return any(is_usage_limit_text(text) for text in _error_texts(exc))


def _reset_time(exc: BaseException, now: float) -> float | None:
    for text in _error_texts(exc):
        match = _RESET_EPOCH_RE.search(text)
        if match:
            reset = float(match.group(1))
            if now < reset <= now + _MAX_RESET_WAIT_SECONDS:
                return reset
    return None


def _connection_key(config: LLMConfig) -> str:
    return "|".join(
        (config.provider, config.base_url, config.api_key_env, config.claude_oauth_token_env)
    )


def _label(config: LLMConfig) -> str:
    if config.provider in {"claude-cli", "claude_cli", "claude-code"}:
        return f"{config.provider} ({config.model})"
    return f"{config.provider} {config.base_url} ({config.model})"


def failover_llm_config(config: LLMConfig) -> LLMConfig:
    """The secondary connection's config, inheriting every unset field from the primary."""
    failover = config.failover
    assert failover is not None
    model = failover.model_map.get(config.model) or failover.model or config.model
    return config.model_copy(
        update={
            "provider": failover.provider,
            "api_style": failover.api_style,
            "base_url": failover.base_url,
            "api_key_env": failover.api_key_env,
            "model": model,
            "fallback_model": failover.fallback_model,
            "failover": None,
        }
    )


def reset_failover_state() -> None:
    _primary_unavailable_until.clear()


class FailoverLLM:
    """Provider wrapper that sends calls to the secondary while the primary is exhausted."""

    def __init__(self, primary: Any, secondary: Any, config: LLMConfig) -> None:
        assert config.failover is not None
        self._primary = primary
        self._secondary = secondary
        self._key = _connection_key(config)
        self._cooldown_seconds = config.failover.cooldown_minutes * 60
        self._primary_label = _label(primary.config)
        self._secondary_label = _label(secondary.config)
        key_env = secondary.config.api_key_env
        if key_env and not os.environ.get(key_env):
            logger.warning(
                "LLM failover target %s has no API key: %s is not set",
                self._secondary_label,
                key_env,
            )

    def _active(self) -> Any:
        if _primary_unavailable_until.get(self._key, 0.0) > time.time():
            return self._secondary
        return self._primary

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in {"_primary", "_secondary", "_key"}:
            raise AttributeError(name)
        return getattr(self._active(), name)

    @property
    def total_prompt_tokens(self) -> int:
        return self._primary.total_prompt_tokens + self._secondary.total_prompt_tokens

    @property
    def total_completion_tokens(self) -> int:
        return self._primary.total_completion_tokens + self._secondary.total_completion_tokens

    @property
    def usage(self) -> dict[str, int]:
        prompt, completion = self.total_prompt_tokens, self.total_completion_tokens
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    def count_tokens(self, text: str) -> int:
        return self._active().count_tokens(text)

    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        now = time.time()
        until = _primary_unavailable_until.get(self._key, 0.0)
        if until > now:
            return await getattr(self._secondary, method)(*args, **kwargs)
        if until:
            _primary_unavailable_until.pop(self._key, None)
            logger.info("LLM failover: retrying primary %s", self._primary_label)
        try:
            return await getattr(self._primary, method)(*args, **kwargs)
        except Exception as exc:
            if not is_usage_limit_error(exc):
                raise
            resume = _reset_time(exc, now) or now + self._cooldown_seconds
            _primary_unavailable_until[self._key] = resume
            logger.warning(
                "LLM failover: primary %s hit its usage limit (%.300s); using %s until %s",
                self._primary_label,
                " ".join(str(exc).split()),
                self._secondary_label,
                datetime.fromtimestamp(resume, UTC).isoformat(timespec="minutes"),
            )
        return await getattr(self._secondary, method)(*args, **kwargs)

    async def complete(self, *args: Any, **kwargs: Any) -> str:
        return await self._call("complete", *args, **kwargs)

    async def complete_with_tools(self, *args: Any, **kwargs: Any) -> str:
        return await self._call("complete_with_tools", *args, **kwargs)

    async def complete_agentic(self, *args: Any, **kwargs: Any) -> dict:
        return await self._call("complete_agentic", *args, **kwargs)

    async def review(self, *args: Any, **kwargs: Any) -> str:
        return await self._call("review", *args, **kwargs)

    async def walkthrough(self, *args: Any, **kwargs: Any) -> str:
        return await self._call("walkthrough", *args, **kwargs)
