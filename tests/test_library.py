"""`/api/library` relays genai-host's store routes to hosts' owners (contract library-http)."""

from __future__ import annotations

import asyncio
import json

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes.library import router
from lib.model_access import genai_host
from tests.support.routes import request_identity, route_client

ITEM = {
    "kind": "agent",
    "catalogue": "anthropic-plugins",
    "entry": "reviewer",
    "name": "reviewer",
    "description": "Reviews code.",
    "source": "anthropics/skills",
    "group": None,
    "url": "https://example.test/reviewer",
    "state": "update_available",
    "installedId": "i1",
}
DETAIL = ITEM | {
    "contains": {"skills": ["review"], "connectors": ["notion"]},
    "unapplied": [{"field": "color", "text": "The colour has no effect here."}],
    "connection": None,
    "logins": ["connector:notion"],
}
PAGE = {"items": [ITEM], "nextCursor": "50", "notice": "One source could not be read."}
ENTRY = {"kind": "agent", "catalogue": "anthropic-plugins", "entry": "reviewer"}
ROUTES = [
    ("GET", "/api/library/items?kind=agent", None),
    ("GET", "/api/library/item?kind=agent&catalogue=own&entry=a", None),
    ("POST", "/api/library/install", ENTRY),
    ("POST", "/api/library/connectors", {"url": "https://example.test/mcp"}),
    ("DELETE", "/api/library/items/i1", None),
]


@pytest.fixture(autouse=True)
def token_file(tmp_path, monkeypatch) -> None:
    path = tmp_path / "genai-host.token"
    path.write_text("token")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(path))


def _serve(monkeypatch, status: int, body: object) -> list[httpx.Request]:
    """Let genai-host answer every request with *body*; answers the requests it got."""
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        content = b"" if body is None else json.dumps(body).encode()
        return httpx.Response(status, content=content)

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(answer))
    return requests


def _client(has_host_access: bool = True) -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity(has_host_access)})


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_a_login_without_host_access_is_refused(method: str, path: str, body: object) -> None:
    assert _client(has_host_access=False).request(method, path, json=body).status_code == 403


def test_an_item_page_passes_through(monkeypatch) -> None:
    requests = _serve(monkeypatch, 200, PAGE)

    response = _client().get("/api/library/items", params={"kind": "agent", "query": "review"})

    assert (response.status_code, response.json()) == (200, PAGE)
    assert dict(requests[0].url.params) == {"kind": "agent", "query": "review"}


def test_a_detail_passes_through_with_all_fields(monkeypatch) -> None:
    _serve(monkeypatch, 200, DETAIL)

    response = _client().get("/api/library/item", params=ENTRY)

    assert (response.status_code, response.json()) == (200, DETAIL)


@pytest.mark.parametrize(
    ("path", "body"),
    [("/api/library/install", ENTRY), ("/api/library/connectors", {"url": "https://example.test/mcp"})],
)
def test_an_install_passes_through(monkeypatch, path: str, body: dict[str, str]) -> None:
    requests = _serve(monkeypatch, 200, DETAIL)

    response = _client().post(path, json=body)

    assert (response.status_code, response.json()) == (200, DETAIL)
    assert json.loads(requests[0].content) == body


def test_a_removal_passes_through(monkeypatch) -> None:
    requests = _serve(monkeypatch, 204, None)

    response = _client().delete("/api/library/items/i1")

    assert response.status_code == 204
    assert (requests[0].method, requests[0].url.path) == ("DELETE", "/library/items/i1")


@pytest.mark.parametrize("status", [400, 404, 503])
def test_genai_hosts_refusal_keeps_its_status_and_sentence(monkeypatch, status: int) -> None:
    _serve(monkeypatch, status, {"detail": "The source cannot be read."})

    response = _client().post("/api/library/install", json=ENTRY)

    assert (response.status_code, response.json()) == (status, {"detail": "The source cannot be read."})


def test_a_client_that_goes_away_ends_the_read(monkeypatch) -> None:
    cancelled: list[bool] = []

    async def run() -> None:
        asked = asyncio.Event()
        messages = [{"type": "http.request", "body": b"", "more_body": False}]

        async def hang(_request: httpx.Request) -> httpx.Response:
            asked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            raise AssertionError("unreachable")

        async def receive() -> dict[str, object]:
            if messages:
                return messages.pop()
            await asked.wait()
            return {"type": "http.disconnect"}

        async def send(_message: object) -> None:
            pass

        monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(hang))
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/api/library/items",
            "query_string": b"kind=agent",
            "headers": [],
        }
        async with asyncio.timeout(5):
            await _client().app(scope, receive, send)

    asyncio.run(run())

    assert cancelled == [True]


def test_an_unreachable_genai_host_is_503(monkeypatch) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(refuse))

    assert _client().get("/api/library/items", params={"kind": "skill"}).status_code == 503
