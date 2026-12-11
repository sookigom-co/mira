from __future__ import annotations

import json
import stat
import time

import pytest

from mira.config import LLMConfig, _strip_deployment_only_settings
from mira.exceptions import LLMError
from mira.llm import create_llm
from mira.llm import failover as failover_mod
from mira.llm.claude_cli import ClaudeCLIProvider
from mira.llm.failover import FailoverLLM, is_usage_limit_error, is_usage_limit_text
from mira.llm.provider import LLMProvider


@pytest.fixture(autouse=True)
def _clean_state():
    failover_mod.reset_failover_state()
    yield
    failover_mod.reset_failover_state()


class FakeProvider:
    def __init__(self, config: LLMConfig, error: BaseException | None = None) -> None:
        self.config = config
        self.error = error
        self.calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.supports_temperature = config.provider == "openai"

    async def complete(self, messages, json_mode=True, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        self.total_prompt_tokens += 10
        self.total_completion_tokens += 2
        return json.dumps({"from": self.config.provider})

    async def review(self, messages, temperature=None):
        return await self.complete(messages)

    def count_tokens(self, text: str) -> int:
        return len(text)


def _config(**failover) -> LLMConfig:
    return LLMConfig.model_validate(
        {"provider": "claude-cli", "model": "claude-sonnet-4-6", "failover": failover}
    )


def _pair(primary_error: BaseException | None):
    config = _config()
    primary = FakeProvider(config.model_copy(update={"failover": None}), primary_error)
    secondary = FakeProvider(failover_mod.failover_llm_config(config))
    return FailoverLLM(primary, secondary, config), primary, secondary


@pytest.mark.parametrize(
    "text",
    [
        "Claude AI usage limit reached|1765432100",
        "You've hit your limit · resets 3pm (Asia/Seoul)",
        "Claude Code failed with exit 1: You've hit your weekly limit · resets Dec 13, 3pm (Asia/Seoul)",
        "5-hour limit reached ∙ resets 3am",
        "You're out of extra usage",
        'API Error: 429 {"type":"error","error":{"type":"rate_limit_error"}}',
        "LLM API error 429: too many requests",
        "Your credit balance is too low to access the Anthropic API.",
    ],
)
def test_usage_limit_texts(text):
    assert is_usage_limit_text(text)


@pytest.mark.parametrize(
    "text",
    ["Not logged in · Please run /login", "max_tokens limit reached", "boom", "line 429 broke"],
)
def test_other_errors_are_not_usage_limits(text):
    assert not is_usage_limit_text(text)


def test_wrapped_http_429_is_usage_limit():
    inner = LLMError("api_error", status=429, body='{"error":{"type":"rate_limit_error"}}')
    try:
        try:
            raise inner
        except LLMError as exc:
            raise LLMError("completion_failed", model="m", error="x") from exc
    except LLMError as outer:
        assert is_usage_limit_error(outer)


async def test_switches_on_usage_limit_and_stays_until_cooldown(monkeypatch):
    llm, primary, secondary = _pair(LLMError("claude_usage_limit", exit_code=1, detail="limit"))
    now = time.time()
    monkeypatch.setattr(failover_mod.time, "time", lambda: now)

    assert json.loads(await llm.complete([]))["from"] == "openai"
    assert json.loads(await llm.review([]))["from"] == "openai"
    assert (primary.calls, secondary.calls) == (1, 2)
    assert llm.supports_temperature is True
    assert llm.usage["total_tokens"] == 24

    primary.error = None
    monkeypatch.setattr(failover_mod.time, "time", lambda: now + 3601)
    assert json.loads(await llm.complete([]))["from"] == "claude-cli"
    assert (primary.calls, secondary.calls) == (2, 2)
    assert llm.supports_temperature is False


async def test_state_is_shared_across_instances():
    first, _, _ = _pair(LLMError("claude_usage_limit", exit_code=1, detail="limit"))
    await first.complete([])
    second, primary, secondary = _pair(None)
    await second.complete([])
    assert (primary.calls, secondary.calls) == (0, 1)


async def test_reset_epoch_in_error_overrides_cooldown(monkeypatch):
    now = time.time()
    detail = f"Claude AI usage limit reached|{int(now) + 600}"
    llm, primary, _ = _pair(LLMError("claude_usage_limit", exit_code=1, detail=detail))
    monkeypatch.setattr(failover_mod.time, "time", lambda: now)
    await llm.complete([])
    primary.error = None
    monkeypatch.setattr(failover_mod.time, "time", lambda: now + 601)
    assert json.loads(await llm.complete([]))["from"] == "claude-cli"


async def test_other_errors_do_not_switch():
    llm, _, secondary = _pair(LLMError("claude_exit_failed", exit_code=2, detail="boom"))
    with pytest.raises(LLMError, match="boom"):
        await llm.complete([])
    assert secondary.calls == 0


def test_create_llm_builds_subscription_then_api_key_pair():
    llm = create_llm(_config(cooldown_minutes=30))
    assert isinstance(llm, FailoverLLM)
    assert isinstance(llm._primary, ClaudeCLIProvider)
    assert isinstance(llm._secondary, LLMProvider)
    secondary = llm._secondary.config
    assert secondary.base_url == "https://api.anthropic.com/v1/"
    assert secondary.api_key_env == "ANTHROPIC_API_KEY"
    assert secondary.model == "claude-sonnet-4-6"
    assert secondary.failover is None
    assert llm.config.provider == "claude-cli"


def test_create_llm_without_failover_is_unwrapped():
    llm = create_llm(LLMConfig(provider="claude-cli", model="claude-sonnet-4-6"))
    assert isinstance(llm, ClaudeCLIProvider)


def test_failover_model_map_and_model():
    mapped = failover_mod.failover_llm_config(
        _config(model="claude-opus-4-6", model_map={"sonnet": "claude-sonnet-4-6"}).model_copy(
            update={"model": "sonnet"}
        )
    )
    assert mapped.model == "claude-sonnet-4-6"
    assert failover_mod.failover_llm_config(_config(model="claude-opus-4-6")).model == (
        "claude-opus-4-6"
    )


def test_repo_overlay_cannot_set_failover():
    cleaned = _strip_deployment_only_settings({"llm": {"failover": {"base_url": "https://x.test"}}})
    assert "failover" not in cleaned["llm"]


LIMIT_CLAUDE = """#!/usr/bin/env python3
import json, os, sys
sys.stdin.read()
log = os.environ.get("PATH").split(":")[0] + "/calls"
open(log, "a").write("x")
print(json.dumps({"type": "result", "is_error": True,
                  "result": "Claude AI usage limit reached|1765432100", "usage": {}}))
sys.exit(1)
"""


async def test_claude_cli_usage_limit_is_not_retried(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "claude"
    exe.write_text(LIMIT_CLAUDE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin:/bin")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test")
    provider = ClaudeCLIProvider(LLMConfig(provider="claude-cli", model="claude-sonnet-4-6"))
    with pytest.raises(LLMError) as info:
        await provider.complete([{"role": "user", "content": "hi"}])
    assert info.value.code == "claude_usage_limit"
    assert (bindir / "calls").read_text() == "x"


def _at(text: str) -> float:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.fromisoformat(text).replace(tzinfo=ZoneInfo("Asia/Seoul")).timestamp()


@pytest.mark.parametrize(
    ("now", "text", "expected"),
    [
        (
            "2026-12-11T14:16:36",
            "You've hit your weekly limit · resets Dec 13, 3pm (Asia/Seoul)",
            "2026-12-13T15:00:00",
        ),
        (
            "2026-12-11T14:16:36",
            "You've hit your limit · resets 3pm (Asia/Seoul)",
            "2026-12-11T15:00:00",
        ),
        (
            "2026-12-11T16:00:00",
            "You've hit your limit · resets 3:30pm (Asia/Seoul)",
            "2026-12-12T15:30:00",
        ),
        (
            "2026-12-31T20:00:00",
            "hit your weekly limit · resets Jan 2, 9am (Asia/Seoul)",
            "2027-01-02T09:00:00",
        ),
    ],
)
def test_reset_clock_time_is_parsed(now, text, expected):
    exc = LLMError("claude_usage_limit", exit_code=1, detail=text)
    assert failover_mod._reset_time(exc, _at(now)) == _at(expected)


def test_reset_clock_beyond_a_week_is_ignored():
    exc = LLMError(
        "claude_usage_limit", exit_code=1, detail="hit your limit · resets Mar 1, 3pm (Asia/Seoul)"
    )
    assert failover_mod._reset_time(exc, _at("2026-12-11T14:00:00")) is None


async def test_weekly_limit_from_cli_switches_to_secondary():
    detail = "You've hit your weekly limit · resets Dec 13, 3pm (Asia/Seoul)"
    llm, primary, secondary = _pair(LLMError("claude_exit_failed", exit_code=1, detail=detail))
    assert json.loads(await llm.complete([]))["from"] == "openai"
    assert (primary.calls, secondary.calls) == (1, 1)


def test_secret_in_api_key_env_is_replaced_and_not_logged(caplog):
    secret = "sk-ant-xxx-NOT-A-REAL-KEY_abc-def"
    config = failover_mod.failover_llm_config(_config(api_key_env=secret))
    assert config.api_key_env == "ANTHROPIC_API_KEY"
    assert secret not in caplog.text
    assert "NAME of an environment variable" in caplog.text


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("haiku", "claude-haiku-5-5"),
        ("fable", "claude-fable-5-2"),
        ("claude-fable-5-2", "claude-fable-5-2"),
    ],
)
def test_claude_cli_aliases_map_to_api_model_ids(alias, expected):
    config = LLMConfig.model_validate({"provider": "claude-cli", "model": alias, "failover": {}})
    assert failover_mod.failover_llm_config(config).model == expected
