"""genai-host's internal secret routes (`/api/internal/tools`) and answering a thread's request by value, over a faked
genai-host and a stubbed `op` CLI."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from uuid import UUID

import httpx
import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads, tool_server
from lib.model_access import genai_host
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_secrets import ThreadSecrets
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

GENAI_HOST_TOKEN = "genai-host-full-token"
AUTHORIZED = {"Authorization": f"Bearer {GENAI_HOST_TOKEN}"}
SECRET_VALUE = "s3cr3t-value-never-stored"
REQUEST_OPENED_WITHIN_SECONDS = 10
POLL_SECONDS = 0.02

FAKE_ONE_PASSWORD = f"""#!{sys.executable}
import sys
if sys.argv[-1] == "op://Private/aws/key":
    print("{SECRET_VALUE}", end="")
else:
    sys.exit("[ERROR] could not read secret")
"""


@pytest.fixture
def fake_op(tmp_path, monkeypatch) -> Path:
    bin_directory = tmp_path / "bin"
    bin_directory.mkdir()
    executable = bin_directory / "op"
    executable.write_text(FAKE_ONE_PASSWORD)
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_directory}{os.pathsep}{os.environ.get('PATH', '')}")
    return executable


@pytest.fixture(autouse=True)
def genai_host_token(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "genai-host.token"
    path.write_text(GENAI_HOST_TOKEN)
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(path))
    return path


@pytest.fixture
def allow_list(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "secrets.env"
    path.write_text(f"LITERAL={SECRET_VALUE}\nREFERENCED=op://Private/aws/key\nBROKEN=op://Private/aws/missing\n")
    path.chmod(0o600)
    monkeypatch.setenv("GIGACHAD_SECRETS_FILE", str(path))
    return path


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


def _internal_client():
    return route_client(tool_server.router)


def _stored_rows(pool) -> list[str]:
    with pool.connection() as connection:
        return [row[0] for row in connection.execute("SELECT row_to_json(r)::text FROM thread_secret_requests r")]


# Far beyond the wait for an answer, so only the settlement can answer a request in time.
def _request_in_background(timeout_seconds: float = 60) -> Future[httpx.Response]:
    executor = ThreadPoolExecutor(max_workers=1)
    body = {"name": "TOKEN", "purpose": "deploy", "timeoutSeconds": timeout_seconds}
    response = executor.submit(
        _internal_client().post, "/api/internal/tools/threads/mine/secret-requests", json=body, headers=AUTHORIZED
    )
    executor.shutdown(wait=False)
    return response


def _wait_for_open_request(secrets: ThreadSecrets) -> str:
    deadline = time.monotonic() + REQUEST_OPENED_WITHIN_SECONDS
    while time.monotonic() < deadline:
        if open_requests := secrets.open_requests("mine"):
            return open_requests[0].request_id
        time.sleep(POLL_SECONDS)
    raise AssertionError("The secret request was never opened")


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": GENAI_HOST_TOKEN}, {"X-Tailscale-User": "me"}]
)
def test_every_internal_route_refuses_a_request_without_genai_hosts_token(secrets, alice, allow_list, headers):
    client = _internal_client()

    responses = [
        client.post("/api/internal/tools/threads/mine/secret-requests", json={"name": "X", "purpose": "y"}, headers=headers),
        client.get("/api/internal/tools/secrets/names", headers=headers),
        client.post("/api/internal/tools/secrets/resolve", json={"name": "LITERAL"}, headers=headers),
    ]

    assert [response.status_code for response in responses] == [401, 401, 401]
    assert secrets.open_requests("mine") == []


def test_without_a_token_file_nobody_is_let_in(allow_list, genai_host_token):
    genai_host_token.unlink()

    response = _internal_client().get("/api/internal/tools/secrets/names", headers=AUTHORIZED)

    assert response.status_code == 401


@pytest.mark.parametrize(
    ("settle", "expected_state"),
    [(ThreadSecrets.answer_by_value, "answered"), (ThreadSecrets.decline, "declined")],
)
def test_a_secret_request_answers_once_the_user_settles_it(
    secrets, alice, settle: Callable[[ThreadSecrets, str, str], None], expected_state
):
    pending = _request_in_background()
    request_id = _wait_for_open_request(secrets)

    settle(secrets, "mine", request_id)

    answer = pending.result(timeout=REQUEST_OPENED_WITHIN_SECONDS).json()
    assert answer == ({"state": "answered", "handle": request_id} if expected_state == "answered" else {"state": "declined"})


def test_a_secret_request_still_open_at_its_timeout_is_declined(secrets, alice):
    response = _request_in_background(timeout_seconds=0.2).result(timeout=REQUEST_OPENED_WITHIN_SECONDS)

    assert response.json() == {"state": "timedOut"}
    assert secrets.open_requests("mine") == []


def test_a_secret_request_for_an_unknown_thread_is_404(alice):
    body = {"name": "TOKEN", "purpose": "deploy"}

    response = _internal_client().post("/api/internal/tools/threads/unknown/secret-requests", json=body, headers=AUTHORIZED)

    assert response.status_code == 404


def test_names_lists_the_allow_list_sorted(allow_list):
    response = _internal_client().get("/api/internal/tools/secrets/names", headers=AUTHORIZED)

    assert response.json() == {"names": ["BROKEN", "LITERAL", "REFERENCED"]}


@pytest.mark.parametrize(
    ("name", "expected_status"), [("LITERAL", 200), ("REFERENCED", 200), ("UNKNOWN", 404), ("BROKEN", 422)]
)
def test_resolve_by_name(pool, fake_op, allow_list, name, expected_status):
    response = _internal_client().post("/api/internal/tools/secrets/resolve", json={"name": name}, headers=AUTHORIZED)

    assert response.status_code == expected_status
    if expected_status == 200:
        assert response.json() == {"value": SECRET_VALUE}


def test_resolve_by_handle_distinguishes_unknown_unusable_and_unresolvable(secrets, alice, fake_op):
    answered = secrets.open("mine", "TOKEN", "deploy")
    secrets.answer("mine", answered, "op://Private/aws/key")
    still_open = secrets.open("mine", "TOKEN", "deploy")
    declined = secrets.open("mine", "TOKEN", "deploy")
    secrets.decline("mine", declined)
    by_value = secrets.open("mine", "TOKEN", "deploy")
    secrets.answer_by_value("mine", by_value)
    of_other_thread = secrets.open("other", "TOKEN", "deploy")
    client = _internal_client()

    def resolve(handle: str) -> httpx.Response:
        body = {"threadId": "mine", "handle": handle}
        return client.post("/api/internal/tools/secrets/resolve", json=body, headers=AUTHORIZED)

    assert resolve(answered).json() == {"value": SECRET_VALUE}
    statuses = {handle: resolve(handle).status_code for handle in (of_other_thread, "unknown", still_open, declined, by_value)}
    assert statuses == {of_other_thread: 404, "unknown": 404, still_open: 409, declined: 409, by_value: 409}
    fake_op.unlink()
    assert resolve(answered).status_code == 422


def _user_client(user_id: UUID):
    identity = RequestIdentity(user_id, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


def test_a_value_answer_reaches_genai_host_and_is_stored_nowhere(secrets, pool, alice, monkeypatch):
    received: list[httpx.Request] = []

    def fake_genai_host(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(204)

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(fake_genai_host))
    request_id = secrets.open("mine", "TOKEN", "deploy")

    response = _user_client(alice).post(f"/api/threads/mine/secrets/{request_id}", json={"value": SECRET_VALUE})

    assert response.status_code == 204
    assert [(request.method, request.url.path) for request in received] == [("PUT", f"/tools/secret-values/{request_id}")]
    assert received[0].headers["authorization"] == f"Bearer {GENAI_HOST_TOKEN}"
    assert json.loads(received[0].content) == {"threadId": "mine", "value": SECRET_VALUE}
    assert secrets.open_requests("mine") == []
    assert all(SECRET_VALUE not in row for row in _stored_rows(pool))


def test_a_value_answer_while_genai_host_is_down_is_503_and_the_request_stays_open(secrets, pool, alice, monkeypatch):
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(unreachable))
    request_id = secrets.open("mine", "TOKEN", "deploy")

    response = _user_client(alice).post(f"/api/threads/mine/secrets/{request_id}", json={"value": SECRET_VALUE})

    assert response.status_code == 503
    assert SECRET_VALUE not in response.text
    assert [request.request_id for request in secrets.open_requests("mine")] == [request_id]
    assert all(SECRET_VALUE not in row for row in _stored_rows(pool))
