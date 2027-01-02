from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
import pytest

from backend import identity
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client


@pytest.fixture
def postgres_identity(monkeypatch, postgres_pool, clean_database):
    monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", "alice@example.test,bob@example.test")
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


LOCAL_HOSTS = ["localhost", "localhost:8001", "127.0.0.1:8100", "[::1]:8001"]
FOREIGN_HOSTS = ["evil.example:8001", "localhost.evil.example", "192.168.1.5:8001", "[", ""]


@pytest.fixture
def host_client(monkeypatch):
    """A client of a route that answers its login; the backend's development login is `me`."""
    monkeypatch.setenv("GIGACHAD_ENV", "development")
    monkeypatch.setenv("GIGACHAD_DEV_USER", "me")
    monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", "carol@example.test, Alice@Example.test")
    monkeypatch.setattr(identity, "get_postgres_pool", lambda: None)
    monkeypatch.setattr(identity, "resolve_user", lambda *_args: uuid4())
    router = APIRouter()

    @router.get("/login")
    def get_login(signed_in: Annotated[identity.RequestIdentity, Depends(identity.get_request_identity)]) -> str:
        return signed_in.login

    return route_client(router)


@pytest.mark.parametrize(("host", "status"), [*((host, 200) for host in LOCAL_HOSTS), *((host, 401) for host in FOREIGN_HOSTS)])
def test_the_development_login_is_given_to_localhost_hosts_only(host_client, host, status):
    assert host_client.get("/login", headers={"Host": host}).status_code == status


@pytest.mark.parametrize("host", ["localhost:8001", "gigachad.tail.ts.net:8447"])
def test_a_tailscale_login_works_on_any_host(host_client, host):
    answer = host_client.get("/login", headers={"Host": host, "Tailscale-User-Login": "alice@example.test"})

    assert answer.json() == "alice@example.test"


@pytest.mark.parametrize("approved", [None, "", "alice@example.test"])
def test_a_tailnet_login_that_is_not_approved_is_refused_and_gets_no_user(postgres_identity, postgres_pool, monkeypatch, approved):
    if approved is None:
        monkeypatch.delenv("GIGACHAD_ALLOWED_LOGINS")
    else:
        monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", approved)

    with pytest.raises(HTTPException) as exc:
        identity.get_request_identity(tailscale_login="mallory@example.test", capabilities_header=None, device_id=str(uuid4()))

    assert (exc.value.status_code, exc.value.detail) == (403, identity.LOGIN_NOT_APPROVED)
    with postgres_pool.connection() as connection:
        assert connection.execute("SELECT count(*) FROM users WHERE tailscale_login = 'mallory@example.test'").fetchone() == (0,)


def test_a_login_with_host_access_needs_no_approval(postgres_identity, monkeypatch):
    monkeypatch.delenv("GIGACHAD_ALLOWED_LOGINS")
    granted = f'{{"{identity.HOST_CAPABILITY}":[{{}}]}}'

    signed_in = identity.get_request_identity(tailscale_login="owner@example.test", capabilities_header=granted, device_id=None)

    assert signed_in.has_host_access


def test_postgres_identity_requires_uuid_device_id(postgres_identity):
    with pytest.raises(HTTPException) as exc:
        identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id="not-a-uuid")

    assert exc.value.status_code == 400


def _device_row(pool, device_id: str) -> tuple:
    """The device's owner, last_seen_at and row version (`xmin`, which changes with every write)."""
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


def test_a_new_device_removes_the_users_long_unseen_devices(postgres_identity, postgres_pool):
    unseen, recent, new = (str(uuid4()) for _ in range(3))
    for device_id in (unseen, recent):
        identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id=device_id)
    with postgres_pool.connection() as connection:
        for device_id, age in ((unseen, "8 days"), (recent, "6 days")):
            connection.execute("UPDATE devices SET last_seen_at = now() - %s::interval WHERE id = %s", (age, device_id))

    identity.get_request_identity(tailscale_login="alice@example.test", capabilities_header=None, device_id=new)

    assert _device_row(postgres_pool, unseen) is None
    assert _device_row(postgres_pool, recent) is not None
    assert _device_row(postgres_pool, new) is not None
