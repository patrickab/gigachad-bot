"""How much of each subscription's quota Pi's logins have used, and the redeeming of banked limit resets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import hashlib
import json
import threading
import time
from typing import Any

import httpx

from config import pi_agent_dir
from lib.foundation.upstream import tls_context
from lib.model_access import genai_host

_REQUEST_TIMEOUT_SECONDS = 30.0
# Above genai-host's own limits: giving up first would release the account lock while the reset is still being spent.
_REDEEM_TIMEOUT_SECONDS = 90.0
_STALE_REPORT_SECONDS = 60 * 60
_USED_UP_PERCENT = 100
_UNKNOWN_RESET = timedelta(hours=1)
_WINDOW_ORDER = ("5h", "7d", "week", "month", "api")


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


def _fetch(refresh: bool) -> object:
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


def _request_usage(refresh: bool) -> object:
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
        return response.json()
    except ValueError as exc:
        raise UsageUnavailable("genai-host usage returned invalid JSON") from exc


def used_up_until(provider: str, refresh: bool = False) -> datetime | None:
    """When *provider*'s login can be used again, None while it can. Limits of a single model do not count.

    Raises `UsageUnavailable`, also when the provider refused to tell its quota.
    """
    payload = _fetch(refresh)
    reports = payload.get("reports") if isinstance(payload, dict) else None
    own_reports = [report for report in reports or [] if report.get("provider") == provider]
    if any(not isinstance(report.get("limits"), list) for report in own_reports):
        raise UsageUnavailable(f"{provider} did not tell its quota")
    limits = [
        limit
        for report in own_reports
        for limit in report["limits"]
        if limit["usedPercent"] >= _USED_UP_PERCENT and not limit.get("label")
    ]
    now = datetime.now(UTC)
    ends = [datetime.fromisoformat(limit["resetsAt"]) if limit["resetsAt"] else now + _UNKNOWN_RESET for limit in limits]
    return max((end for end in ends if end > now), default=None)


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


def _resets(resets: object) -> list[dict[str, Any]]:
    return [
        {"id": reset["id"], "kind": reset["kind"], "count": reset["count"], "ends_at": reset.get("endsAt")}
        for reset in (resets if isinstance(resets, list) else [])
        if isinstance(reset, dict) and {"id", "kind", "count"} <= reset.keys()
    ]


def _minutes_until(resets_at: object, now: float) -> int | None:
    if not isinstance(resets_at, str):
        return None
    try:
        return max(0, round((datetime.fromisoformat(resets_at).timestamp() - now) / 60))
    except ValueError:
        return None


def _windows(limits: object, now: float) -> list[dict[str, Any]]:
    """The worst limit per window, of which a provider may have several."""
    worst: dict[str, tuple[float, object]] = {}
    for limit in limits if isinstance(limits, list) else []:
        if not isinstance(limit, dict):
            continue
        window_id, percent = limit.get("window"), limit.get("usedPercent")
        if window_id not in _WINDOW_ORDER or not isinstance(percent, (int, float)):
            continue
        if window_id not in worst or percent > worst[window_id][0]:
            worst[window_id] = (percent, limit.get("resetsAt"))
    return [
        {"id": window_id, "percent": float(percent), "resets_in_minutes": _minutes_until(resets_at, now)}
        for window_id, (percent, resets_at) in sorted(worst.items(), key=lambda item: _WINDOW_ORDER.index(item[0]))
    ]


def parse_usage(payload: object, now: float) -> dict[str, Any]:
    """One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused."""
    if not isinstance(payload, dict) or not isinstance(payload.get("reports"), list):
        raise UsageUnavailable("genai-host usage returned an invalid response")
    reports: list[dict[str, Any]] = []
    for entry in payload["reports"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("provider"), str):
            continue
        if isinstance(entry.get("limits"), list):
            windows = _windows(entry["limits"], now)
            report = {"provider": entry["provider"], "account": None, "no_limits": not windows, "windows": windows}
            if resets := _resets(entry.get("resets")):
                report["resets"] = resets
            reports.append(report)
        else:
            # Not `no_limits`: the frontend hides providers without limits, a refused one has to stay visible.
            reports.append(
                {"provider": entry["provider"], "account": None, "no_limits": False, "unavailable": True, "windows": []}
            )
    return {"generated_at": payload.get("fetchedAt"), "reports": reports}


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
            usage = parse_usage(_fetch(refresh), time.time())
        except UsageUnavailable:
            current_logins = _login_digests()
            reports = [
                good.aged(now) for provider, good in _last_good.items() if good.is_usable(now, current_logins.get(provider))
            ]
            if not reports:
                raise
            return {"generated_at": None, "reports": reports}
        current_logins = _login_digests()
        reports = []
        for report in usage["reports"]:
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
        return {"generated_at": usage["generated_at"], "reports": reports}
