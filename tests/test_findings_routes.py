import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes.pi import router
from tests.support.genai_host import genai_host_token_fixture, serve_genai_host  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("genai_host_token")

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
    "categories": [{"category": "bug", "reported": 2, "fixed": 0, "dismissed": 1, "notReal": 0}],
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
            "explanationState": "none",
            "explanation": None,
            "proposedChange": "",
            "expectedGain": "",
            "addedComplexity": "",
            "task": "",
            "plan": "",
            "sightings": 1,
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
def primary_checkout(tmp_path, monkeypatch) -> Path:
    """Every folder is a worktree of the repository `shop`."""
    checkout = tmp_path / "shop"
    monkeypatch.setattr("backend.routes.pi.git.main_checkout", lambda _folder: checkout)
    return checkout


def _client() -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity()})


def _post(route: str, body: dict[str, object]) -> httpx.Response:
    return _client().post(f"/api/pi/findings/{route}", json={"repo": "/worktrees/shop/slot-1", **body})


def test_the_panel_of_a_worktree_is_that_of_its_primary_checkout(monkeypatch, primary_checkout):
    host = serve_genai_host(monkeypatch, (200, PANEL))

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
    host = serve_genai_host(monkeypatch, (200, DETAILS))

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
    host = serve_genai_host(monkeypatch, (200, {}))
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
    host = serve_genai_host(monkeypatch, (200, {}))
    foreign = {"exploration": exploration, "id": "finding-1"}

    response = _post(route, {**body, "findings": [REF, foreign]})

    assert response.status_code == 400
    assert host.requests == []


def test_a_refusal_of_genai_host_passes_through(monkeypatch):
    refusal = {"code": "refused", "message": "a clean-up runs already"}
    serve_genai_host(monkeypatch, (409, refusal))

    response = _post("clean-up", {})

    assert (response.status_code, response.json()) == (409, refusal)
