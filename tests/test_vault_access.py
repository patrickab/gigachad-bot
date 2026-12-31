"""Passkeys and secrets agents may use: the user's approval, the vaults they lie in and the exchange between hosts."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
import os
import sys

from pydantic import SecretStr
import pytest

from backend.identity import get_request_identity
from backend.routes import threads, tool_server
from lib.machine_sync import vault_access
from lib.machine_sync.vault_access import StoredEntry, VaultEntry
from lib.threads import passkeys
from lib.threads.thread_secrets import SecretUnresolvable, ThreadSecrets
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client, route_pool_fixture  # noqa: F401
from tests.support.threads import (
    idle_all_threads_events_fixture,  # noqa: F401
    repository_store_fixture,  # noqa: F401
    thread_owner,
)

pytestmark = pytest.mark.usefixtures("clean_database")

KEY = "cHJpdmF0ZS1rZXk="
PASSKEY = passkeys.Passkey(credential_id="Y3JlZA==", private_key=SecretStr(KEY), rp_id="tum.de", user_handle="dXNlcg==")

# Keeps items in a folder. An item stored by "another host" is found only after `bw sync`.
FAKE_VAULT = f"""#!{sys.executable}
import base64, json, os, pathlib, sys
folder = pathlib.Path(os.environ["FAKE_VAULT"])
program, args = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
(folder / "argv").open("a").write(" ".join(args) + "\\n")
if args[0] == "status":
    print(json.dumps({{"status": (folder / "status").read_text()}}))
elif args[0] == "encode":
    print(base64.b64encode(sys.stdin.buffer.read()).decode())
elif args[:2] == ["create", "item"]:
    (folder / "bw-1").write_bytes(base64.b64decode(sys.stdin.read()))
    print(json.dumps({{"id": "bw-1"}}))
elif args[0] == "sync":
    (folder / "unsynced").rename(folder / "bw-2")
elif args[:2] == ["get", "item"]:
    item = folder / args[2]
    print(item.read_text()) if item.exists() else sys.exit("Not found.")
elif args[:2] == ["item", "create"]:
    (folder / "op-1").write_text(sys.stdin.read())
    print(json.dumps({{"id": "op-1"}}))
elif args[0] == "read":
    print(json.loads((folder / args[-1].split("/")[3]).read_text())["fields"][0]["value"], end="")
"""


@pytest.fixture(autouse=True)
def vault(tmp_path, monkeypatch):
    for name in ("bw", "op"):
        (tmp_path / name).write_text(FAKE_VAULT)
        (tmp_path / name).chmod(0o755)
    (tmp_path / "status").write_text("unlocked")
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_VAULT", str(tmp_path))
    monkeypatch.setenv("GIGACHAD_SECRETS_FILE", str(tmp_path / "secrets.env"))
    return tmp_path


@pytest.fixture(autouse=True)
def no_entries(pool):
    with pool.connection() as connection:
        connection.execute("DELETE FROM vault_access")


@pytest.mark.parametrize("name", ["bitwarden", "onePassword"])
def test_a_stored_passkey_comes_back_and_no_process_argument_held_it(vault, name):
    reference = passkeys.store(name, PASSKEY)

    assert passkeys.fetch(reference) == PASSKEY
    assert KEY not in (vault / "argv").read_text()


def test_a_passkey_another_host_stored_is_found_after_a_sync(vault):
    passkeys.store("bitwarden", PASSKEY)
    (vault / "bw-1").rename(vault / "unsynced")

    assert passkeys.fetch("bw://bw-2/passkey") == PASSKEY


def test_a_locked_vault_takes_no_new_passkey(vault):
    (vault / "status").write_text("locked")
    with pytest.raises(SecretUnresolvable, match="locked"):
        passkeys.require_usable("bitwarden")


@pytest.mark.parametrize(
    ("host", "site"),
    [("tum.de", "tum.de"), ("login.tum.de", "login.tum.de"), ("www.tum.de", "tum.de"), ("eviltum.de", None), ("de", None)],
)
def test_a_page_gets_only_the_passkey_of_its_own_site(pool, host, site):
    for name in ("tum.de", "login.tum.de"):
        vault_access.save(pool, VaultEntry(kind="passkey", name=name, reference="bw://x/passkey", is_always_allowed=False))
    entry = vault_access.passkey_for_host(pool, host)
    assert (entry.name if entry else None) == site


def test_the_newer_change_wins_between_hosts_and_a_removal_counts(pool):
    now = datetime.now(UTC)

    def entry(reference, changed_at):
        return StoredEntry(kind="passkey", name="tum.de", reference=reference, is_always_allowed=True, changed_at=changed_at)

    vault_access.take_over(pool, [entry("bw://new/passkey", now)])
    vault_access.take_over(pool, [entry("bw://old/passkey", now - timedelta(minutes=1))])
    assert [each.reference for each in vault_access.entries(pool)] == ["bw://new/passkey"]

    vault_access.take_over(pool, [entry(None, now + timedelta(minutes=1))])
    assert vault_access.entries(pool) == []
    assert [each.reference for each in vault_access.newer_than(pool, [])] == [None]
    assert vault_access.newer_than(pool, vault_access.held(pool)) == []


async def _answered(pool, user_id, call, approval):
    """What *call* answers once the user sent *approval* for the request it opens."""
    client = route_client(threads.router, overrides={get_request_identity: request_identity(user_id=user_id)})
    waiting = asyncio.ensure_future(call)
    async with asyncio.timeout(10):
        while not (requests := await asyncio.to_thread(ThreadSecrets(pool).open_requests, "mine")):
            await asyncio.sleep(0.02)
        path = f"/api/threads/mine/secrets/{requests[0].request_id}"
        response = await asyncio.to_thread(client.post, path, json=approval)
        assert response.status_code == 204, response.text
        return await waiting


def _body(host="login.tum.de"):
    return tool_server.PasskeyRequestBody(thread_id="mine", host=host, purpose="sign in")


def test_a_passkey_is_created_used_after_approval_and_then_always_allowed(pool):
    user_id = thread_owner(pool, "mine")
    secrets = ThreadSecrets(pool)

    async def scenario():
        create = tool_server.post_request_passkey(_body(), secrets)
        created = await _answered(pool, user_id, create, {"approval": {"vault": "bitwarden", "isAlwaysAllowed": False}})
        new = tool_server.NewPasskeyBody(thread_id="mine", handle=created.handle, passkey=PASSKEY)
        await asyncio.to_thread(tool_server.post_new_passkey, new, secrets, pool)

        use = tool_server.post_use_passkey(_body(), secrets, pool)
        used = await _answered(pool, user_id, use, {"approval": {"isAlwaysAllowed": True}})
        assert used.passkey == PASSKEY
        # Nobody answers this one
        assert (await tool_server.post_use_passkey(_body(), secrets, pool)).passkey == PASSKEY

    asyncio.run(scenario())


def test_a_passkey_replaced_while_the_user_is_asked_is_the_one_used(pool):
    user_id = thread_owner(pool, "mine")
    entry = VaultEntry(kind="passkey", name="tum.de", reference="bw://gone/passkey", is_always_allowed=False)
    vault_access.save(pool, entry)

    async def scenario():
        waiting = asyncio.create_task(tool_server.post_use_passkey(_body(), ThreadSecrets(pool), pool))
        while not await asyncio.to_thread(ThreadSecrets(pool).open_requests, "mine"):
            await asyncio.sleep(0.01)
        replacement = entry.model_copy(update={"reference": passkeys.store("onePassword", PASSKEY)})
        vault_access.save(pool, replacement)
        return await _answered(pool, user_id, waiting, {"approval": {"isAlwaysAllowed": False}})

    assert asyncio.run(scenario()).passkey == PASSKEY


def test_a_declined_use_gives_no_passkey(pool):
    user_id = thread_owner(pool, "mine")
    reference = passkeys.store("bitwarden", PASSKEY)
    vault_access.save(pool, VaultEntry(kind="passkey", name="tum.de", reference=reference, is_always_allowed=False))
    use = tool_server.post_use_passkey(_body(), ThreadSecrets(pool), pool)
    answer = asyncio.run(_answered(pool, user_id, use, {"decline": True}))
    assert (answer.state, answer.passkey) == ("declined", None)


def test_a_passkey_of_a_site_the_user_did_not_approve_is_not_stored(pool, vault):
    thread_owner(pool, "mine")
    secrets = ThreadSecrets(pool)
    handle = secrets.open("mine", "example.org", "register", "create_passkey")
    secrets.approve("mine", handle, "bitwarden", is_always_allowed=True)
    client = route_client(tool_server.router, overrides={tool_server.require_genai_host_token: None})
    body = {"threadId": "mine", "handle": handle, "passkey": json.loads(PASSKEY.model_dump_json(by_alias=True))}
    assert client.post("/api/internal/tools/secrets/passkeys/store", json=body).status_code == 404
    assert vault_access.entries(pool) == []
