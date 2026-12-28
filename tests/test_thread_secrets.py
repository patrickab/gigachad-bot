import asyncio
from collections.abc import AsyncIterator
import os
from pathlib import Path
import sys
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from lib.threads import engine
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_secrets import MAX_REQUEST_TIMEOUT_SECONDS, SecretRequestNotFound, ThreadSecrets
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

ORIGIN = "http://localhost:2999"
SOCKET = "/api/threads/ws"
SECRET_VALUE = "s3cr3t-value-never-stored"

FAKE_BITWARDEN = f"""#!{sys.executable}
import json, sys
name = sys.argv[3]
if name == "github":
    print(json.dumps({{"login": {{"username": "me", "password": "{SECRET_VALUE}"}}, "notes": None,
                      "fields": [{{"name": "token", "value": "{SECRET_VALUE}"}}]}}))
elif name == "locked":
    sys.exit("Vault is locked.")
else:
    sys.exit("Not found.")
"""

FAKE_ONE_PASSWORD = f"""#!{sys.executable}
import sys
if sys.argv[-1] == "op://Private/aws/key":
    print("{SECRET_VALUE}", end="")
else:
    sys.exit("[ERROR] could not read secret")
"""


def _install(directory: Path, name: str, script: str) -> None:
    executable = directory / name
    executable.write_text(script)
    executable.chmod(0o755)


@pytest.fixture(autouse=True)
def stubbed_clis(tmp_path, monkeypatch) -> None:
    _install(tmp_path, "bw", FAKE_BITWARDEN)
    _install(tmp_path, "op", FAKE_ONE_PASSWORD)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


@pytest.fixture
def secrets(pool) -> ThreadSecrets:
    return ThreadSecrets(pool)


@pytest.fixture
def alice(pool) -> UUID:
    user_id = create_user(pool)
    ThreadOwners(pool, user_id).register("mine")
    ThreadOwners(pool, user_id).register("other")
    return user_id


@pytest.fixture
def bob(pool) -> UUID:
    user_id = create_user(pool)
    ThreadOwners(pool, user_id).register("theirs")
    return user_id


def _client(user_id: UUID):
    identity = RequestIdentity(user_id, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


def _open_request_ids(client, thread_id: str) -> list[str]:
    response = client.get(f"/api/threads/{thread_id}/secrets")
    assert response.status_code == 200
    return [request["requestId"] for request in response.json()["requests"]]


def test_an_opened_request_is_listed_open_for_its_thread_only(secrets, alice):
    first = secrets.open("mine", "GITHUB_TOKEN", "push the branch")
    second = secrets.open("mine", "NPM_TOKEN", "publish")
    secrets.open("other", "AWS_KEY", "deploy")
    client = _client(alice)

    requests = client.get("/api/threads/mine/secrets").json()["requests"]

    assert [request["requestId"] for request in requests] == [first, second]
    assert set(requests[0]) == {"requestId", "name", "purpose", "createdAt"}
    assert (requests[0]["name"], requests[0]["purpose"]) == ("GITHUB_TOKEN", "push the branch")


@pytest.mark.parametrize("reference", ["bw://github/password", "bw://github/token", "op://Private/aws/key"])
def test_answering_settles_and_resolve_fetches_the_value_which_is_never_stored(secrets, pool, alice, reference):
    request_id = secrets.open("mine", "TOKEN", "use it")

    response = _client(alice).post(f"/api/threads/mine/secrets/{request_id}", json={"reference": reference})

    assert response.status_code == 204
    assert _open_request_ids(_client(alice), "mine") == []
    assert secrets.resolve("mine", request_id) == SECRET_VALUE
    with pool.connection() as connection:
        stored_rows = connection.execute("SELECT row_to_json(r)::text FROM thread_secret_requests r").fetchall()
    assert stored_rows
    assert all(SECRET_VALUE not in row[0] for row in stored_rows)


@pytest.mark.parametrize(
    "reference",
    [
        "github/password",
        "bw://github",
        "op://Private/aws",
        "vault://github/password",
        "bw://locked/password",
        "bw://unknown/password",
        "bw://github/missing",
        "op://Private/aws/missing",
    ],
)
def test_a_malformed_foreign_or_unresolvable_reference_is_refused_and_the_request_stays_open(secrets, alice, reference):
    request_id = secrets.open("mine", "TOKEN", "use it")

    response = _client(alice).post(f"/api/threads/mine/secrets/{request_id}", json={"reference": reference})

    assert response.status_code == 422
    assert SECRET_VALUE not in response.text
    assert _open_request_ids(_client(alice), "mine") == [request_id]


def test_decline_settles_the_request_and_it_never_resolves(secrets, alice):
    request_id = secrets.open("mine", "TOKEN", "use it")

    response = _client(alice).post(f"/api/threads/mine/secrets/{request_id}", json={"decline": True})

    assert response.status_code == 204
    assert _open_request_ids(_client(alice), "mine") == []
    with pytest.raises(SecretRequestNotFound):
        secrets.resolve("mine", request_id)


def test_a_request_older_than_any_wait_is_declined_and_a_younger_one_can_be_answered(secrets, pool, alice):
    abandoned = secrets.open("mine", "TOKEN", "its waiter is long gone")
    waiting = secrets.open("mine", "TOKEN", "use it")
    with pool.connection() as connection:
        for request_id, age_seconds in ((abandoned, MAX_REQUEST_TIMEOUT_SECONDS * 2), (waiting, MAX_REQUEST_TIMEOUT_SECONDS - 60)):
            connection.execute(
                "UPDATE thread_secret_requests SET created_at = now() - make_interval(secs => %s) WHERE request_id = %s",
                (age_seconds, request_id),
            )
    client = _client(alice)

    assert _open_request_ids(client, "mine") == [waiting]
    with pool.connection() as connection:
        [state] = connection.execute("SELECT state FROM thread_secret_requests WHERE request_id = %s", (abandoned,)).fetchone()
    assert state == "declined"
    answer = {"reference": "bw://github/password"}
    assert client.post(f"/api/threads/mine/secrets/{waiting}", json=answer).status_code == 204
    assert secrets.resolve("mine", waiting) == SECRET_VALUE


def test_a_request_of_another_thread_or_a_settled_one_is_404(secrets, alice):
    other_threads_request = secrets.open("other", "TOKEN", "use it")
    settled_request = secrets.open("mine", "TOKEN", "use it")
    secrets.decline("mine", settled_request)
    client = _client(alice)

    for request_id in (other_threads_request, settled_request, "unknown"):
        for body in ({"decline": True}, {"reference": "bw://github/password"}):
            response = client.post(f"/api/threads/mine/secrets/{request_id}", json=body)
            assert response.status_code == 404
    with pytest.raises(SecretRequestNotFound):
        secrets.resolve("mine", other_threads_request)


@pytest.mark.parametrize("thread_id", ["theirs", "unknown"])
def test_a_foreign_or_unknown_threads_secrets_route_is_404(secrets, alice, bob, thread_id):
    request_id = secrets.open("theirs", "TOKEN", "use it")
    client = _client(alice)

    assert client.get(f"/api/threads/{thread_id}/secrets").status_code == 404
    response = client.post(f"/api/threads/{thread_id}/secrets/{request_id}", json={"decline": True})
    assert response.status_code == 404
    assert [request.request_id for request in secrets.open_requests("theirs")] == [request_id]


def test_wait_returns_the_outcome_and_times_out_while_open(secrets, alice):
    declined = secrets.open("mine", "TOKEN", "use it")
    still_open = secrets.open("mine", "OTHER", "use it")

    async def wait_while_declining() -> str:
        waiting = asyncio.create_task(secrets.wait(declined, timeout_seconds=10))
        await asyncio.to_thread(secrets.decline, "mine", declined)
        return await waiting

    assert asyncio.run(wait_while_declining()) == "declined"
    with pytest.raises(TimeoutError):
        asyncio.run(secrets.wait(still_open, timeout_seconds=0.2))


async def _endless_events(thread_id: str, cursor: str | None) -> AsyncIterator[engine.Event]:
    async def silent_stream() -> AsyncIterator[engine.Event]:
        await asyncio.Event().wait()
        yield {}

    return silent_stream()


def test_a_change_reaches_the_sockets_subscribed_to_the_thread_as_secrets_changed(secrets, alice, bob, monkeypatch):
    monkeypatch.setattr(engine, "events", _endless_events)

    with _client(alice).websocket_connect(SOCKET, headers={"origin": ORIGIN}) as socket:
        socket.send_json({"type": "subscribe", "threadId": "mine"})
        # Its answer proves "mine" is subscribed and the relay listens.
        assert socket.receive_json()["type"] == "subscribed"

        secrets.open("other", "TOKEN", "unsubscribed thread")
        secrets.open("mine", "TOKEN", "use it")

        # Both threads are alice's: their summaries changed, only the subscribed one's requests are announced.
        frames = [socket.receive_json() for _ in range(3)]
        assert {"type": "secrets_changed", "threadId": "mine"} in frames
        assert {"type": "secrets_changed", "threadId": "other"} not in frames
        announced = [set(frame["threadIds"]) for frame in frames if frame["type"] == "threads_changed"]
        assert set().union(*announced) == {"mine", "other"}


def test_a_running_thread_waits_while_its_secret_request_is_open(secrets, pool, alice):
    running_ids = ["mine", "other"]
    request_id = secrets.open("mine", "TOKEN", "use it")
    abandoned_id = secrets.open("other", "TOKEN", "its waiter is long gone")
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_secret_requests SET created_at = now() - interval '2 hours' WHERE request_id = %s", (abandoned_id,)
        )

    assert secrets.threads_with_open_requests(running_ids) == {"mine"}
    secrets.decline("mine", request_id)
    assert secrets.threads_with_open_requests(running_ids) == set()


def test_a_secret_shows_as_waiting_in_the_list_but_not_in_the_status_an_open_view_follows(secrets, alice, monkeypatch):
    running = engine.ThreadSummary(
        thread_id="mine",
        title=None,
        cwd="/w",
        harness="pi",
        model=engine.ModelRef(harness="pi", model="sonnet"),
        created_at="2026-11-19T10:00:00Z",
        updated_at="2026-11-19T10:00:00Z",
        status="running",
        archived=False,
        pinned=False,
    )

    async def list_threads(_thread_ids) -> list[engine.ThreadSummary]:
        return [running]

    async def get_thread(_thread_id) -> engine.ThreadSummary:
        return running

    monkeypatch.setattr(engine, "list_threads", list_threads)
    monkeypatch.setattr(engine, "get_thread", get_thread)
    secrets.open("mine", "TOKEN", "use it")
    client = _client(alice)

    [listed] = client.get("/api/threads").json()
    assert listed["status"] == "waiting"
    assert client.get("/api/threads/mine").json()["status"] == "running"


def test_stopping_the_turn_declines_what_it_asked_for(secrets, alice, monkeypatch):
    async def interrupt(_thread_id) -> None:
        return None

    monkeypatch.setattr(engine, "interrupt", interrupt)
    secrets.open("mine", "TOKEN", "use it")
    secrets.open("other", "TOKEN", "another thread")

    identity = RequestIdentity(alice, "alice@example.test", None, has_host_access=True)
    client = route_client(threads.router, overrides={get_request_identity: identity})
    assert client.post("/api/threads/mine/interrupt").status_code == 204

    assert secrets.threads_with_open_requests(["mine", "other"]) == {"other"}
