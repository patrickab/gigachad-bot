"""How much of each subscription's quota Pi's logins have used, and the redeeming of banked limit resets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import hashlib
import json
import threading
import time
from typing import Any, Literal, get_args

import httpx
from pydantic import AwareDatetime

from config import pi_agent_dir
from lib.foundation.upstream import AnswerModel, ContractModel, UpstreamContractError, tls_context, validate_answer
from lib.model_access import genai_host

_REQUEST_TIMEOUT_SECONDS = 30.0
# Above genai-host's own limits: giving up first would release the account lock while the reset is still being spent.
_REDEEM_TIMEOUT_SECONDS = 90.0
_STALE_REPORT_SECONDS = 60 * 60
_USED_UP_PERCENT = 100
_UNKNOWN_RESET = timedelta(hours=1)

# The fields read of genai-host's `/usage`, named as in `packages/completion-bridge/src/contract.ts`.
UsageWindow = Literal["5h", "7d", "week", "month", "api"]
_WINDOW_ORDER = get_args(UsageWindow)


class UsageLimit(ContractModel):
    window: UsageWindow
    label: str | None = None
    used_percent: float
    resets_at: AwareDatetime | None


class UsageReset(AnswerModel):
    id: str
    kind: Literal["5h", "weekly", "model", "full"]
    count: int
    ends_at: str | None


class UsageReport(ContractModel):
    provider: str
    limits: list[UsageLimit] | None = None
    """None when the provider refused to tell its quota."""
    resets: list[UsageReset] | None = None


class UsageBody(ContractModel):
    reports: list[UsageReport]


@dataclass(frozen=True)
class _GoodReport:
    read_at: float
    login_digest: str | None
    report: dict[str, Any]

    def is_usable(self, now: float, login_digest: str | None) -> bool:
        return self.login_digest == login_digest and now - self.read_at <= _STALE_REPORT_SECONDS

    def aged(self, now: float) -> dict[str, Any]:
        """The report with every reset countdown reduced by the time since it was read."""
        elapsed_minutes = round((now - self.read_at) / 60)
        return {
            **self.report,
            "windows": [
                window if window["resets_in_minutes"] is None
                else {**window, "resets_in_minutes": max(0, window["resets_in_minutes"] - elapsed_minutes)}
                for window in self.report["windows"]
            ],
        }


# Spans the fetch and the `_last_good` update, so concurrent callers apply answers in fetch order.
_lock = threading.Lock()
_last_good: dict[str, _GoodReport] = {}
_logins_reread: tuple[int, ...] | None = None
"""The state of `auth.json` since which genai-host has read the quotas anew, so that its cache holds no older login's."""


class UsageUnavailable(RuntimeError):
    """The quota could not be read."""


def _logins_state() -> tuple[int, ...] | None:
    """Changes with every write of Pi's `auth.json`; None without the file."""
    try:
        stat = (pi_agent_dir() / "auth.json").stat()
    except OSError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _login_digests() -> dict[str, str]:
    """What tells one login of a provider from another, by provider; empty while Pi's `auth.json` is unreadable."""
    try:
        logins = json.loads((pi_agent_dir() / "auth.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(logins, dict):
        return {}
    return {provider: hashlib.sha256(json.dumps(login).encode()).hexdigest() for provider, login in logins.items()}


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error") or {}
        message = error.get("message") if isinstance(error, dict) else error
    except (ValueError, AttributeError):
        message = None
    return f"usage {response.status_code}: {message or response.text[:200]}"


def _fetch(refresh: bool) -> UsageBody:
    """The quotas of the logins `auth.json` holds now, up to a minute old unless *refresh*."""
    global _logins_reread
    logins = _logins_state()
    while True:
        answer = _request_usage(refresh or logins != _logins_reread)
        _logins_reread = logins
        logins_after = _logins_state()
        # Else a login changed during the read, and the answer may be about the one before
        if logins_after == logins:
            return answer
        logins = logins_after


def _request_usage(refresh: bool) -> UsageBody:
    try:
        response = httpx.get(
            f"{genai_host.base_url()}/usage",
            params={"refresh": 1} if refresh else None,
            headers=genai_host.request_headers(),
            timeout=_REQUEST_TIMEOUT_SECONDS,
            verify=tls_context(),
        )
    except (genai_host.GenaiHostUnavailable, httpx.HTTPError) as exc:
        raise UsageUnavailable(f"genai-host does not answer ({exc})") from exc
    if not response.is_success:
        raise UsageUnavailable(_error_message(response))
    try:
        return validate_answer(UsageBody, response.content, label=genai_host.LABEL, path="/usage")
    except UpstreamContractError as exc:
        raise UsageUnavailable(str(exc)) from exc


def used_up_until(provider: str, refresh: bool = False) -> datetime | None:
    """When *provider*'s login can be used again, None while it can. Limits of a single model do not count.

    Raises `UsageUnavailable`, also when the provider refused to tell its quota.
    """
    usage = _fetch(refresh)
    now = datetime.now(UTC)
    ends: list[datetime] = []
    for report in usage.reports:
        if report.provider != provider:
            continue
        if report.limits is None:
            raise UsageUnavailable(f"{provider} did not tell its quota")
        used_up = [limit for limit in report.limits if limit.used_percent >= _USED_UP_PERCENT and not limit.label]
        ends += [limit.resets_at or now + _UNKNOWN_RESET for limit in used_up]
    return max((end for end in ends if end > now), default=None)


def has_window(provider: str, window: UsageWindow) -> bool:
    """Whether *provider*'s login has a limit over *window*, as last reported. Raises `UsageUnavailable` as `used_up_until` does."""
    limits = [limit for report in _fetch(refresh=False).reports if report.provider == provider for limit in report.limits or []]
    if not limits:
        raise UsageUnavailable(f"{provider} did not tell its quota")
    return any(limit.window == window and not limit.label for limit in limits)


def redeem_reset(grant_id: str, request_id: str) -> str:
    """Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...).

    A repeated *request_id* redeems once.
    """
    try:
        response = httpx.post(
            f"{genai_host.base_url()}/usage/reset",
            json={"grant_id": grant_id, "request_id": request_id},
            headers=genai_host.request_headers(),
            timeout=_REDEEM_TIMEOUT_SECONDS,
            verify=tls_context(),
        )
    except (genai_host.GenaiHostUnavailable, httpx.HTTPError) as exc:
        raise UsageUnavailable(f"genai-host does not answer ({exc})") from exc
    if not response.is_success:
        raise UsageUnavailable(_error_message(response))
    try:
        return str(response.json()["result"])
    except (ValueError, KeyError, TypeError) as exc:
        raise UsageUnavailable("genai-host answered the reset unreadably") from exc


def _minutes_until(resets_at: datetime | None, now: float) -> int | None:
    return None if resets_at is None else max(0, round((resets_at.timestamp() - now) / 60))


def _windows(limits: list[UsageLimit], now: float) -> list[dict[str, Any]]:
    """The worst limit per window, of which a provider may have several."""
    worst: dict[UsageWindow, UsageLimit] = {}
    for limit in limits:
        if limit.window not in worst or limit.used_percent > worst[limit.window].used_percent:
            worst[limit.window] = limit
    return [
        {"id": limit.window, "percent": limit.used_percent, "resets_in_minutes": _minutes_until(limit.resets_at, now)}
        for limit in sorted(worst.values(), key=lambda limit: _WINDOW_ORDER.index(limit.window))
    ]


def provider_reports(usage: UsageBody, now: float) -> list[dict[str, Any]]:
    """One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused."""
    reports: list[dict[str, Any]] = []
    for entry in usage.reports:
        if entry.limits is None:
            # Not `no_limits`: the frontend hides providers without limits, a refused one has to stay visible.
            reports.append({"provider": entry.provider, "no_limits": False, "unavailable": True, "windows": []})
            continue
        windows = _windows(entry.limits, now)
        report = {"provider": entry.provider, "no_limits": not windows, "windows": windows}
        if entry.resets:
            report["resets"] = [reset.model_dump() for reset in entry.resets]
        reports.append(report)
    return reports


def forget_report(provider: str) -> None:
    """Stop answering the last good report of *provider*, whose quota has changed since."""
    with _lock:
        _last_good.pop(provider, None)


def provider_usage(refresh: bool = False) -> dict[str, Any]:
    """Usage per provider with a login; *refresh* reads it anew instead of up to a minute old.

    While a quota cannot be read, the last good report of the same login stands in for an hour, then the provider is
    `unavailable`. A renewed token counts as a new login.
    """
    with _lock:
        logins_before = _login_digests()
        now = time.monotonic()
        try:
            fetched = provider_reports(_fetch(refresh), time.time())
        except UsageUnavailable:
            current_logins = _login_digests()
            reports = [
                good.aged(now) for provider, good in _last_good.items() if good.is_usable(now, current_logins.get(provider))
            ]
            if not reports:
                raise
            return {"reports": reports}
        current_logins = _login_digests()
        reports = []
        for report in fetched:
            provider = report["provider"]
            if report.get("unavailable"):
                good = _last_good.get(provider)
                if good and good.is_usable(now, current_logins.get(provider)):
                    reports.append(good.aged(now))
                else:
                    _last_good.pop(provider, None)
                    reports.append(report)
            else:
                login = current_logins.get(provider)
                # Changed during the read: whose quota it is stays open
                if login == logins_before.get(provider):
                    _last_good[provider] = _GoodReport(now, login, report)
                reports.append(report)
        # A provider genai-host no longer reports lost its credential: its last report must not outlive it.
        reported = {report["provider"] for report in reports}
        for provider in [provider for provider in _last_good if provider not in reported]:
            del _last_good[provider]
        return {"reports": reports}
