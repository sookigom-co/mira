"""Switch to a secondary LLM connection while the primary one is out of usage limit."""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from mira.config import LLMConfig

logger = logging.getLogger(__name__)

_USAGE_LIMIT_RE = re.compile(
    r"usage limit"
    r"|hit your (?:[\w-]+ )?limit"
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
# "resets 3pm (Asia/Seoul)", "resets Dec 13, 3:30pm (Asia/Seoul)", "resets 3am".
_RESET_CLOCK_RE = re.compile(
    r"resets\s+(?:([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(?:at\s+)?)?"
    r"(\d{1,2})(?::(\d{2}))?\s*([ap]m)\b(?:\s*\(([^)]+)\))?",
    re.IGNORECASE,
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MAX_RESET_WAIT_SECONDS = 7 * 24 * 3600
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_KEY_ENV = "ANTHROPIC_API_KEY"
# Claude Code accepts these aliases; the API needs full model ids.
_CLAUDE_ALIASES = {
    "fable": "claude-fable-5-2",
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
    "haiku": "claude-haiku-5-5",
}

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


def _clock_reset(match: re.Match[str], now: float) -> float | None:
    month, day, hour, minute, ampm, zone = match.groups()
    try:
        tz = ZoneInfo(zone.strip()) if zone else datetime.now().astimezone().tzinfo
    except (KeyError, ValueError):
        tz = datetime.now().astimezone().tzinfo
    current = datetime.fromtimestamp(now, tz)
    hour24 = int(hour) % 12 + (12 if ampm.lower() == "pm" else 0)
    try:
        if month:
            if month.lower() not in _MONTHS:
                return None
            candidate = current.replace(
                month=_MONTHS.index(month.lower()) + 1,
                day=int(day),
                hour=hour24,
                minute=int(minute or 0),
                second=0,
                microsecond=0,
            )
            if candidate.timestamp() <= now:
                candidate = candidate.replace(year=candidate.year + 1)
        else:
            candidate = current.replace(
                hour=hour24, minute=int(minute or 0), second=0, microsecond=0
            )
            if candidate.timestamp() <= now:
                candidate += timedelta(days=1)
    except ValueError:
        return None
    return candidate.timestamp()


def _reset_time(exc: BaseException, now: float) -> float | None:
    for text in _error_texts(exc):
        reset: float | None = None
        match = _RESET_EPOCH_RE.search(text)
        if match:
            reset = float(match.group(1))
        else:
            clock = _RESET_CLOCK_RE.search(text)
            if clock:
                reset = _clock_reset(clock, now)
        if reset is not None and now < reset <= now + _MAX_RESET_WAIT_SECONDS:
            return reset
    return None


def _failover_key_env(name: str) -> str:
    if name == "" or _ENV_NAME_RE.fullmatch(name):
        return name
    # Never echo the value: it is most likely the secret itself pasted in by mistake.
    logger.error(
        "llm.failover.api_key_env must be the NAME of an environment variable "
        "(e.g. %s), not the key itself; ignoring it and reading %s instead",
        _DEFAULT_KEY_ENV,
        _DEFAULT_KEY_ENV,
    )
    return _DEFAULT_KEY_ENV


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
    model = (
        failover.model_map.get(config.model)
        or failover.model
        or _CLAUDE_ALIASES.get(config.model.lower(), config.model)
    )
    return config.model_copy(
        update={
            "provider": failover.provider,
            "api_style": failover.api_style,
            "base_url": failover.base_url,
            "api_key_env": _failover_key_env(failover.api_key_env),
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
