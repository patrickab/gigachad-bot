from uuid import uuid4

from fastapi import APIRouter, HTTPException
import pytest

from backend import identity
from tests.support.routes import request_identity, route_client


@pytest.fixture
def postgres_identity(monkeypatch, postgres_pool, clean_database):
    monkeypatch.setattr(identity, "get_postgres_pool", lambda: postgres_pool)


def test_host_access_needs_the_granted_capability_except_for_the_local_dev_login(monkeypatch):
    granted = f'{{"{identity.HOST_CAPABILITY}":[{{}}]}}'
    monkeypatch.setenv("GIGACHAD_ENV", "production")
    monkeypatch.setenv("GIGACHAD_DEV_USER", "me")

    assert identity.has_host_access("alice@example.test", granted)
    assert not identity.has_host_access("alice@example.test", '{"example.com/cap/other":[{}]}')
    assert not identity.has_host_access("me", None)

    monkeypatch.setenv("GIGACHAD_ENV", "development")
    assert identity.has_host_access("me", None)
    assert not identity.has_host_access("alice@example.test", None)


@pytest.mark.parametrize(
    ("method", "headers", "status"),
    [
        pytest.param("POST", {}, 200, id="script-or-service"),
        pytest.param("POST", {"Origin": "http://localhost:2999", "Sec-Fetch-Site": "cross-site"}, 200, id="localhost-page"),
        pytest.param("POST", {"Origin": "http://127.0.0.1:8100", "Sec-Fetch-Site": "same-origin"}, 200, id="preview-behind-its-gate"),
        pytest.param("GET", {"Origin": "tauri://localhost", "Sec-Fetch-Site": "cross-site"}, 200, id="desktop-app"),
        pytest.param("GET", {"Sec-Fetch-Site": "same-origin"}, 200, id="read-of-the-tailnet-page"),
        pytest.param("POST", {"Origin": "https://evil.example"}, 403, id="foreign-page"),
        pytest.param("GET", {"Origin": "https://evil.example"}, 403, id="foreign-read"),
        pytest.param("POST", {"Sec-Fetch-Site": "cross-site"}, 403, id="foreign-change-without-origin"),
        pytest.param("GET", {"Sec-Fetch-Site": "same-site"}, 403, id="page-of-a-sibling-origin"),
    ],
)
def test_a_host_route_answers_the_app_and_scripts_but_no_page_of_another_site(method, headers, status):
    router = APIRouter(dependencies=[identity.host_access_only("testing")])
    router.add_api_route("/host", lambda: "done", methods=["GET", "POST"])
    client = route_client(router, overrides={identity.get_request_identity: request_identity()})

    assert client.request(method, "/host", headers=headers).status_code == status


def test_postgres_identity_requires_tailscale_login(postgres_identity):
    with pytest.raises(HTTPException) as exc:
        identity.get_request_identity(tailscale_login=None, capabilities_header=None, device_id=str(uuid4()))

    assert exc.value.status_code == 401


def test_postgres_identity_requires_uuid_device_id(postgres_identity):
    with pytest.raises(HTTPException) as exc:
        identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id="not-a-uuid")

    assert exc.value.status_code == 400


def _device_row(pool, device_id: str) -> tuple:
    """The device's owner, last_seen_at and row version (xmin changes with every write)."""
    with pool.connection() as connection:
        return connection.execute("SELECT user_id, last_seen_at, xmin::text FROM devices WHERE id = %s", (device_id,)).fetchone()


def test_postgres_identity_registers_one_user_and_device_and_reads_them_again_without_writing(postgres_identity, postgres_pool):
    device_id = str(uuid4())
    first = identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id=device_id)
    registered = _device_row(postgres_pool, device_id)

    second = identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id=device_id)

    assert first is not None
    assert second == first
    assert _device_row(postgres_pool, device_id) == registered


def test_postgres_identity_refreshes_a_stale_device_and_moves_a_device_to_its_new_login(postgres_identity, postgres_pool):
    device_id = str(uuid4())
    alice = identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id=device_id)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE devices SET last_seen_at = now() - interval '1 hour' WHERE id = %s", (device_id,))
    stale = _device_row(postgres_pool, device_id)[1]

    identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id=device_id)
    assert _device_row(postgres_pool, device_id)[1] > stale

    bob = identity.get_request_identity(tailscale_login="bob@example.test", capabilities_header=None, device_id=device_id)
    assert bob.user_id != alice.user_id
    assert _device_row(postgres_pool, device_id)[0] == bob.user_id
