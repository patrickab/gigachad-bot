"""The quota report from genai-host's `/usage`: worst limit per window, refused providers, and which login an answer is about."""

from datetime import UTC, datetime
import json
from pathlib import Path
import ssl

import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes import models
import lib.model_access.provider_usage as usage
from lib.model_access.provider_usage import UsageBody, UsageUnavailable, provider_reports
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

NOW = 1_000_000_000.0


def _iso(seconds_from_now: float) -> str:
    return datetime.fromtimestamp(NOW + seconds_from_now, UTC).isoformat().replace("+00:00", "Z")


def _provider(provider: str, *limits: dict) -> dict:
    return {"provider": provider, "limits": list(limits)}


def _payload(*reports: dict) -> dict:
    return {"fetchedAt": _iso(0), "reports": list(reports)}


def _parsed(*reports: dict) -> list[dict]:
    return provider_reports(UsageBody.model_validate(_payload(*reports)), NOW)


def test_each_login_keeps_its_worst_limit_per_window_and_the_reset_in_minutes():
    [anthropic, mistral] = _parsed(
        _provider(
            "anthropic",
            {"window": "5h", "usedPercent": 22, "resetsAt": _iso(600)},
            {"window": "7d", "usedPercent": 10, "resetsAt": _iso(600)},
            {"window": "7d", "label": "Opus", "usedPercent": 24, "resetsAt": _iso(3600)},
        ),
        _provider(
            "mistral",
            {"window": "month", "usedPercent": 5.04, "resetsAt": _iso(600)},
            {"window": "api", "usedPercent": 100, "resetsAt": _iso(600)},
            {"window": "week", "usedPercent": 30, "resetsAt": _iso(600)},
        ),
    )

    assert (anthropic["provider"], anthropic["no_limits"]) == ("anthropic", False)
    assert [(w["id"], round(w["percent"]), w["resets_in_minutes"]) for w in anthropic["windows"]] == [
        ("5h", 22, 10),
        ("7d", 24, 60),
    ]
    assert [(w["id"], round(w["percent"]), w["resets_in_minutes"]) for w in mistral["windows"]] == [
        ("week", 30, 10),
        ("month", 5, 10),
        ("api", 100, 10),
    ]


def test_a_login_without_limits_is_listed_as_unlimited_and_an_unknown_reset_stays_unknown():
    [unlimited, limited] = _parsed(
        _provider("mistral"), _provider("anthropic", {"window": "5h", "usedPercent": 5, "resetsAt": None})
    )
    assert unlimited["no_limits"] is True
    assert limited["windows"][0]["resets_in_minutes"] is None


def test_a_login_whose_quota_endpoint_refused_is_unavailable():
    [report] = _parsed({"provider": "mistral", "error": {"message": "HTTP 429", "status": 429}})
    assert (report["provider"], report["unavailable"], report["windows"]) == ("mistral", True, [])


@pytest.fixture
def genai_host_usage(monkeypatch, tmp_path):
    """The queue of genai-host's answers to `/usage`, and the requests it got. The wall clock stands still."""
    (tmp_path / "genai-host.token").write_text("host-token\n", encoding="utf-8")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(tmp_path / "genai-host.token"))
    monkeypatch.setenv("GIGACHAD_GENAI_HOST_URL", "http://127.0.0.1:8399")
    monkeypatch.setattr(usage, "_last_good", {})
    monkeypatch.setattr(usage.time, "time", lambda: NOW)
    answers: list[httpx.Response] = []
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return answers.pop(0)

    transport = httpx.MockTransport(handler)
    def get(url: str, verify: ssl.SSLContext, **kwargs) -> httpx.Response:
        return httpx.Client(transport=transport, verify=verify).get(url, **kwargs)

    monkeypatch.setattr(usage.httpx, "get", get)
    return answers, requests


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(httpx.Response(200, text="<html>"), id="no JSON"),
        pytest.param(httpx.Response(200, json=["not", "a", "report"]), id="no report"),
        pytest.param(
            httpx.Response(200, json=_payload(_provider("anthropic"), {"limits": []})), id="one report without a provider"
        ),
        pytest.param(
            httpx.Response(200, json=_payload(_provider("anthropic", {"window": "5h", "usedPercent": 5, "resetsAt": "soon"}))),
            id="unreadable date",
        ),
    ],
)
def test_a_broken_answer_is_unavailable_not_thinned_out(genai_host_usage, answer: httpx.Response):
    answers, _ = genai_host_usage
    answers += [answer, answer]

    with pytest.raises(UsageUnavailable, match="/usage"):
        usage.provider_usage()
    with pytest.raises(UsageUnavailable, match="/usage"):
        usage.used_up_until("anthropic")


def test_refresh_bypasses_genai_hosts_cache_with_the_bearer(genai_host_usage):
    answers, requests = genai_host_usage
    answers.append(httpx.Response(200, json=_payload(_provider("anthropic"))))

    usage.provider_usage(refresh=True)

    assert str(requests[0].url) == "http://127.0.0.1:8399/usage?refresh=1"
    assert requests[0].headers["Authorization"] == "Bearer host-token"


def test_a_failed_provider_serves_its_own_last_report_aged_then_becomes_unavailable(genai_host_usage, monkeypatch):
    answers, _ = genai_host_usage
    answers += [
        httpx.Response(200, json=_payload(_provider("mistral", {"window": "month", "usedPercent": 10, "resetsAt": _iso(120 * 60)}))),
        httpx.Response(200, json=_payload({"provider": "mistral", "error": {"message": "quota endpoint 429", "status": 429}})),
        httpx.Response(200, json=_payload({"provider": "mistral", "error": {"message": "quota endpoint 429", "status": 429}})),
    ]
    clock = iter([0.0, 30 * 60.0, 2 * 3600.0])
    monkeypatch.setattr(usage.time, "monotonic", lambda: next(clock))

    usage.provider_usage()
    [aged] = usage.provider_usage()["reports"]

    assert aged["windows"] == [{"id": "month", "percent": 10.0, "resets_in_minutes": 90}]
    [unavailable] = usage.provider_usage()["reports"]
    assert unavailable["unavailable"] is True


def test_a_worker_never_answers_the_quota_of_an_account_another_worker_switched_away_from(
    genai_host_usage, tmp_path, monkeypatch
):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))

    def sign_in(account: str) -> None:
        (tmp_path / "auth.json").write_text(json.dumps({"anthropic": {"type": "oauth", "access": account}}))

    answers, _ = genai_host_usage
    answers += [
        httpx.Response(200, json=_payload(_provider("anthropic", {"window": "5h", "usedPercent": 40, "resetsAt": _iso(600)}))),
        httpx.Response(429, json={"error": {"message": "rate limited", "status": 429}}),
        httpx.Response(429, json={"error": {"message": "rate limited", "status": 429}}),
        httpx.Response(200, json=_payload({"provider": "anthropic", "error": {"message": "HTTP 429", "status": 429}})),
    ]
    sign_in("old")
    usage.provider_usage()
    assert usage.provider_usage()["reports"][0]["windows"][0]["percent"] == 40.0

    sign_in("new")

    with pytest.raises(UsageUnavailable):
        usage.provider_usage()
    [report] = usage.provider_usage()["reports"]
    assert (report["unavailable"], report["windows"]) == (True, [])


class CachingGenaiHost:
    """genai-host's `/usage`: keeps its last answer until asked to refresh, whoever is signed in then."""

    def __init__(self, folder: Path) -> None:
        self.auth_file = folder / "auth.json"
        self.used_percent = {"old": 100, "new": 10}
        self.unreadable: set[str] = set()
        self.switch_during_read: str | None = None
        self.cached: httpx.Response | None = None

    def sign_in(self, account: str) -> None:
        self.auth_file.write_text(json.dumps({"anthropic": {"type": "oauth", "access": account}}))

    def get(self, _url: str, params: dict | None = None, **_: object) -> httpx.Response:
        if self.cached is None or params:
            account = json.loads(self.auth_file.read_text())["anthropic"]["access"]
            limit = {"window": "5h", "usedPercent": self.used_percent[account], "resetsAt": None}
            report = _provider("anthropic", limit)
            if account in self.unreadable:
                report = {"provider": "anthropic", "error": {"message": "HTTP 429", "status": 429}}
            self.cached = httpx.Response(200, json=_payload(report))
            if self.switch_during_read:
                self.sign_in(self.switch_during_read)
                self.switch_during_read = None
        return self.cached


@pytest.fixture
def caching_genai_host(genai_host_usage, monkeypatch, tmp_path) -> CachingGenaiHost:
    host = CachingGenaiHost(tmp_path)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    monkeypatch.setattr(usage.httpx, "get", host.get)
    return host


def test_a_report_fetched_before_the_login_changed_is_not_answered_for_the_new_one(caching_genai_host):
    caching_genai_host.sign_in("old")
    usage.provider_usage()
    caching_genai_host.unreadable = {"new"}
    caching_genai_host.sign_in("new")

    for _ in range(2):
        [report] = usage.provider_usage()["reports"]
        assert (report.get("unavailable"), report["windows"]) == (True, [])


def test_a_used_up_account_does_not_make_the_next_one_look_used_up(caching_genai_host):
    caching_genai_host.sign_in("old")
    assert usage.used_up_until("anthropic") is not None
    caching_genai_host.sign_in("new")
    assert usage.used_up_until("anthropic") is None


def test_a_switch_during_the_read_answers_and_keeps_only_the_new_accounts_quota(caching_genai_host):
    caching_genai_host.sign_in("old")
    caching_genai_host.switch_during_read = "new"
    assert usage.provider_usage()["reports"][0]["windows"][0]["percent"] == 10.0

    caching_genai_host.unreadable = {"old"}
    caching_genai_host.sign_in("old")
    assert usage.provider_usage()["reports"][0]["unavailable"] is True


def test_the_route_answers_a_refused_quota_as_unavailable_beside_the_readable_ones(genai_host_usage):
    answers, _ = genai_host_usage
    answers.append(
        httpx.Response(
            200,
            json=_payload(
                {"provider": "mistral", "error": {"message": "quota endpoint 429", "status": 429}},
                _provider("anthropic", {"window": "5h", "usedPercent": 20, "resetsAt": _iso(600)}),
            ),
        )
    )

    client = route_client(models.router, overrides={get_request_identity: request_identity()})
    response = client.get("/api/provider-usage")

    assert response.status_code == 200
    [mistral, anthropic] = response.json()["reports"]
    assert (mistral["provider"], mistral["unavailable"], mistral["no_limits"]) == ("mistral", True, False)
    assert anthropic["windows"] == [{"id": "5h", "percent": 20.0, "resets_in_minutes": 10}]


def test_a_provider_genai_host_no_longer_reports_loses_its_cached_report(genai_host_usage, monkeypatch):
    answers, _ = genai_host_usage
    answers += [
        httpx.Response(200, json=_payload(_provider("mistral", {"window": "month", "usedPercent": 10, "resetsAt": _iso(60)}))),
        httpx.Response(200, json=_payload(_provider("anthropic", {"window": "5h", "usedPercent": 20, "resetsAt": _iso(60)}))),
    ]
    clock = iter([0.0, 60.0])
    monkeypatch.setattr(usage.time, "monotonic", lambda: next(clock))

    usage.provider_usage()
    assert usage._last_good.keys() == {"mistral"}
    usage.provider_usage()
    assert usage._last_good.keys() == {"anthropic"}


def test_genai_host_down_serves_the_last_reports_aged_then_fails(genai_host_usage, monkeypatch):
    answers, _ = genai_host_usage
    answers += [
        httpx.Response(200, json=_payload(_provider("anthropic", {"window": "5h", "usedPercent": 40, "resetsAt": _iso(120 * 60)}))),
        httpx.Response(429, json={"error": {"message": "rate limited", "status": 429}}),
        httpx.Response(429, json={"error": {"message": "rate limited", "status": 429}}),
    ]
    clock = iter([0.0, 30 * 60.0, 2 * 3600.0])
    monkeypatch.setattr(usage.time, "monotonic", lambda: next(clock))

    usage.provider_usage()
    [report] = usage.provider_usage()["reports"]

    assert report["windows"] == [{"id": "5h", "percent": 40.0, "resets_in_minutes": 90}]
    with pytest.raises(UsageUnavailable, match="rate limited"):
        usage.provider_usage()


def test_genai_host_down_without_a_last_report_is_unavailable(genai_host_usage, monkeypatch):
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", "/nonexistent/genai-host.token")
    with pytest.raises(UsageUnavailable, match="genai-host"):
        usage.provider_usage()


def test_banked_resets_are_passed_on():
    reset = {"id": "launch-1", "kind": "full", "count": 2, "endsAt": None}
    [report] = _parsed({"provider": "anthropic", "limits": [], "resets": [reset]})
    assert report["resets"] == [{"id": "launch-1", "kind": "full", "count": 2, "ends_at": None}]
