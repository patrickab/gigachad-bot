from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from backend.identity import get_request_identity
from backend.routes.logins import router
from tests.support.genai_host import genai_host_token_fixture, serve_genai_host  # noqa: F401
from tests.support.routes import request_identity, route_client

pytestmark = pytest.mark.usefixtures("genai_host_token")

FLOW = {
    "id": "f1",
    "login": "provider:anthropic",
    "state": "running",
    "question": {"id": "q1", "type": "pasted_address", "message": "Paste the address"},
    "page": {"url": "https://example.test/authorize"},
    "deviceCode": {"code": "AB-CD", "url": "https://example.test/device"},
    "progress": None,
    "error": None,
}


def _client(has_host_access: bool = True) -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity(has_host_access)})


def test_a_login_without_host_access_is_refused() -> None:
    assert _client(has_host_access=False).get("/api/logins").status_code == 403


def test_a_flow_passes_through_unchanged(monkeypatch) -> None:
    serve_genai_host(monkeypatch, (200, FLOW))

    response = _client().get("/api/logins/sign-in/f1")

    assert (response.status_code, response.json()) == (200, FLOW)


@pytest.mark.parametrize("status", [404, 409])
def test_genai_hosts_refusal_keeps_its_status(monkeypatch, status: int) -> None:
    serve_genai_host(monkeypatch, (status, {"error": "no"}))

    response = _client().post("/api/logins/sign-in/f1/answer", json={"question": "q1", "value": "v"})

    assert response.status_code == status


def test_an_unreachable_genai_host_is_503(monkeypatch) -> None:
    serve_genai_host(monkeypatch, {})

    assert _client().get("/api/logins").status_code == 503


@pytest.mark.parametrize(
    "body",
    ['{"value": "sk-secret"}', '{"question": "q1", "value": ["sk-secret"]}', '{"value": "sk-secret"', '"sk-secret"'],
)
def test_a_malformed_answer_is_refused_without_quoting_it(body: str) -> None:
    response = _client().post(
        "/api/logins/sign-in/f1/answer", content=body, headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
    assert "sk-secret" not in response.text
