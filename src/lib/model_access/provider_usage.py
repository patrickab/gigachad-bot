"""Subscription quota usage of Pi's logins, read from genai-host's `/usage`.

- Consumes `GET /usage` and `POST /usage/reset` on genai-host:
  `{fetchedAt, reports: [{provider, limits?: [{window, label?, usedPercent, resetsAt}], resets?: [{id, kind, count,
  endsAt}], error?: {message, status}}]}`,
  which genai-host caches for 60 s (`?refresh=1` bypasses it); a provider without a credential has no report, one whose
  quota endpoint refuses carries `error` instead of `limits`
- Provides `provider_usage(refresh)`, the route's shape: per provider the worst limit per window, with the last
  good report standing in for an hour while the provider's usage endpoint fails (a rate-limited usage API is
  common), then an `unavailable` report; `redeem_reset` for a banked rate-limit reset; and `forget_report(provider)`
  for a login whose usage no longer is what was read
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import threading
import time
from typing import Any

import httpx

from lib.foundation.upstream import tls_context
from lib.model_access import genai_host

_REQUEST_TIMEOUT_SECONDS = 30.0
# Above genai-host's own limits for a redemption (token renewal, profile, 25 s for the claim): giving up first
# would release the account lock while the reset is still being spent.
_REDEEM_TIMEOUT_SECONDS = 90.0
_STALE_REPORT_SECONDS = 60 * 60
_USED_UP_PERCENT = 100
_UNKNOWN_RESET = timedelta(hours=1)
# Anthropic's windows, then Mistral's budget windows (the Vibe budget's month/week/5h, the API budget's `api`).
_WINDOW_ORDER = ("5h", "7d", "week", "month", "api")

# Spans the fetch and the `_last_good` update, so concurrent callers apply answers in fetch order.
_lock = threading.Lock()
_last_good: dict[str, tuple[float, dict[str, Any]]] = {}


class UsageUnavailable(RuntimeError):
    """genai-host did not answer, or answered something unreadable, and no provider has a recent report."""


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error") or {}
        message = error.get("message") if isinstance(error, dict) else error
    except (ValueError, AttributeError):
        message = None
    return f"usage {response.status_code}: {message or response.text[:200]}"


def _fetch(refresh: bool) -> object:
    """genai-host's `/usage` body. Raises `UsageUnavailable`."""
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
    """When *provider*'s login can be used again, None while it can.

    Only limits of the whole account count, not those of a single model. Raises `UsageUnavailable`, also when the provider
    refused to tell its quota.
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

    Raises `UsageUnavailable`. A repeated *request_id* redeems once.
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
    """The worst limit per window (several 7d limits exist, one per model family)."""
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


def _aged(report: dict[str, Any], elapsed_minutes: int) -> dict[str, Any]:
    """*report* with every window's reset countdown reduced by the minutes since it was read."""
    return {
        **report,
        "windows": [
            window if window["resets_in_minutes"] is None
            else {**window, "resets_in_minutes": max(0, window["resets_in_minutes"] - elapsed_minutes)}
            for window in report["windows"]
        ],
    }


def forget_report(provider: str) -> None:
    """Drop the last good report of *provider*: it belongs to another account now."""
    with _lock:
        _last_good.pop(provider, None)


def provider_usage(refresh: bool = False) -> dict[str, Any]:
    """Usage per provider, the shape the route returns as is.

    `{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
    a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
    additionally carries `"unavailable": true`, with `no_limits` false and no windows, after its last good report
    has stood in for an hour.
    """
    with _lock:
        now = time.monotonic()
        try:
            usage = parse_usage(_fetch(refresh), time.time())
        except UsageUnavailable:
            fresh = {
                provider: (read_at, report)
                for provider, (read_at, report) in _last_good.items()
                if now - read_at <= _STALE_REPORT_SECONDS
            }
            if not fresh:
                raise
            reports = [_aged(report, round((now - read_at) / 60)) for read_at, report in fresh.values()]
            return {"generated_at": None, "reports": reports}
        reports = []
        for report in usage["reports"]:
            provider = report["provider"]
            if report.get("unavailable"):
                good = _last_good.get(provider)
                if good and now - good[0] <= _STALE_REPORT_SECONDS:
                    reports.append(_aged(good[1], round((now - good[0]) / 60)))
                else:
                    _last_good.pop(provider, None)
                    reports.append(report)
            else:
                _last_good[provider] = (now, report)
                reports.append(report)
        # A provider genai-host no longer reports lost its credential: its last report must not outlive it.
        reported = {report["provider"] for report in reports}
        for provider in [provider for provider in _last_good if provider not in reported]:
            del _last_good[provider]
        return {"generated_at": usage["generated_at"], "reports": reports}
