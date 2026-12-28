"""`/api/pi/findings/*`: the Findings panel's host-only relay to genai-host's exploration routes (genai-host stubbed)."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes.pi import router
from lib.model_access import genai_host
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

REF = {"exploration": "shop/explorations/reported", "id": "finding-3"}
HEAD = {
    **REF,
    "number": "3",
    "category": "bug",
    "impact": "high",
    "title": "The cart loses items",
    "place": "cart.py:4",
    "gain": "high",
    "complexity": None,
    "sightings": 2,
    "isOutdated": False,
    "explanationState": "explained",
    "explanation": {
        "problem": "Items vanish",
        "impact": "Every buyer, daily",
        "solutions": [{"title": "Lock", "description": "Lock the cart", "effort": "an hour"}],
        "recommended": 0,
        "recommendation": "Cheapest",
    },
    "closedReason": "",
}
SECTION = {"refs": [REF], "findings": [HEAD]}
COLLAPSED = {"refs": [REF], "findings": None}
PANEL = {
    "scope": "own",
    "important": SECTION,
    "medium": COLLAPSED,
    "closedByExplainer": COLLAPSED,
    "explorations": ["shop/explorations/locking"],
    "exploration": "shop/explorations/locking",
    "explored": {"refs": [], "findings": []},
    "categories": [{"category": "bug", "reported": 2, "fixed": 0, "dismissed": 1, "notReal": 0, "open": 1}],
    "isCleanUpRunning": False,
}
DETAILS = {
    "findings": [
        {
            **REF,
            "number": "3",
            "category": "bug",
            "impact": "high",
            "title": "The cart loses items",
            "problem": "Two requests overwrite each other",
            "evidence": [{"file": "cart.py", "line": 4}, {"command": "pytest", "input": None, "output": "1 failed"}],
            "gain": None,
            "complexity": None,
            "statusReason": "",
            "explanationState": "none",
            "explanation": None,
            "proposedChange": "",
            "expectedGain": "",
            "addedComplexity": "",
            "session": "thread-1",
            "chat": "",
            "task": "",
            "wave": "",
            "plan": "",
            "sightings": [{"session": "thread-1", "chat": "", "task": "", "date": "2026-01-01T00:00:00.000Z"}],
            "isOutdated": True,
        }
    ]
}
WRITE_ROUTES = [
    ("details", {"findings": [REF]}),
    ("dismiss", {"findings": [REF], "reason": "not worth it"}),
    ("reopen", {"findings": [REF]}),
]


@pytest.fixture(autouse=True)
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "genai-host.token"
    path.write_text("secret-token\n")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(path))


@pytest.fixture(autouse=True)
def primary_checkout(tmp_path, monkeypatch) -> Path:
    """Every folder is a worktree of the repository `shop`."""
    checkout = tmp_path / "shop"
    monkeypatch.setattr("backend.routes.pi.git.main_checkout", lambda _folder: checkout)
    return checkout


class FakeHost:
    """Answers every request with `status` and `body` and keeps the requests."""

    def __init__(self, status: int, body: object) -> None:
        self.status = status
        self.body = body
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, json=self.body)


def _serve(monkeypatch, body: object, status: int = 200) -> FakeHost:
    host = FakeHost(status, body)
    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(host.handle))
    return host


def _client(has_host_access: bool = True) -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity(has_host_access)})


def _post(route: str, body: dict[str, object]) -> httpx.Response:
    return _client().post(f"/api/pi/findings/{route}", json={"repo": "/worktrees/shop/slot-1", **body})


def test_the_panel_of_a_worktree_is_that_of_its_primary_checkout(monkeypatch, primary_checkout):
    host = _serve(monkeypatch, PANEL)

    response = _client().get(
        "/api/pi/findings/panel",
        params={"repo": "/worktrees/shop/slot-1", "session": ["thread-1", "harness-1"], "open": ["medium"]},
    )

    assert response.json() == PANEL
    assert host.requests[0].url.path == "/explorations/panel"
    assert host.requests[0].url.params.multi_items() == [
        ("repository", "shop"),
        ("directory", str(primary_checkout)),
        ("session", "thread-1"),
        ("session", "harness-1"),
        ("open", "medium"),
    ]


def test_details_pass_through_with_the_primary_checkout_as_directory(monkeypatch, primary_checkout):
    host = _serve(monkeypatch, DETAILS)

    response = _post("details", {"findings": [REF]})

    assert response.json() == DETAILS
    assert json.loads(host.requests[0].content) == {"directory": str(primary_checkout), "findings": [REF]}


@pytest.mark.parametrize(
    ("route", "body", "relayed"),
    [
        ("dismiss", {"findings": [REF], "reason": "not worth it"}, {"findings": [REF], "reason": "not worth it"}),
        ("reopen", {"findings": [REF]}, {"findings": [REF]}),
        ("clean-up", {}, {"repository": "shop", "directory": "CHECKOUT"}),
    ],
)
def test_writes_reach_genai_host(monkeypatch, primary_checkout, route, body, relayed):
    host = _serve(monkeypatch, {})
    if "directory" in relayed:
        relayed = {**relayed, "directory": str(primary_checkout)}

    response = _post(route, body)

    assert (response.status_code, response.json()) == (200, {})
    assert host.requests[0].url.path == f"/explorations/{route}"
    assert json.loads(host.requests[0].content) == relayed


@pytest.mark.parametrize(("route", "body"), WRITE_ROUTES)
@pytest.mark.parametrize(
    "exploration",
    [
        "other/explorations/reported",
        "shop/notes/reported",
        "shop/explorations/",
        "shop/explorations/..",
        "shop/explorations/../../other/explorations/reported",
    ],
)
def test_a_ref_outside_the_repositorys_explorations_is_refused(monkeypatch, route, body, exploration):
    host = _serve(monkeypatch, {})
    foreign = {"exploration": exploration, "id": "finding-1"}

    response = _post(route, {**body, "findings": [REF, foreign]})

    assert response.status_code == 400
    assert host.requests == []


def test_a_refusal_of_genai_host_passes_through(monkeypatch):
    refusal = {"code": "refused", "message": "a clean-up runs already"}
    _serve(monkeypatch, refusal, status=409)

    response = _post("clean-up", {})

    assert (response.status_code, response.json()) == (409, refusal)


@pytest.mark.parametrize(
    ("method", "route"),
    [("GET", "panel"), ("POST", "details"), ("POST", "dismiss"), ("POST", "reopen"), ("POST", "clean-up")],
)
def test_a_login_without_host_access_is_refused(monkeypatch, method, route):
    host = _serve(monkeypatch, {})

    response = _client(has_host_access=False).request(
        method,
        f"/api/pi/findings/{route}",
        params={"repo": "/shop"},
        json={"repo": "/shop", "findings": [], "reason": ""} if method == "POST" else None,
    )

    assert response.status_code == 403
    assert host.requests == []
