"""Pi's logins on several hosts: the newest wins, one host renews, a lost file is no logout, nothing secret is logged."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
import json
import logging
import os
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

from fastapi.testclient import TestClient
import httpx
import pytest

from lib.foundation import background
from lib.machine_sync import login_sync
from lib.machine_sync.login_sync import HeldLogin, LoginsUnreadable, NewerLogin, holdings, newer_than, signing_out, take_over
from tests.support.database import database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path

    from psycopg_pool import ConnectionPool


def _oauth(name: str, valid: timedelta = timedelta(hours=8)) -> dict:
    expires = int((datetime.now(UTC) + valid).timestamp() * 1000)
    return {"type": "oauth", "access": f"access-{name}", "refresh": f"refresh-{name}", "expires": expires}


def _key(name: str) -> dict:
    return {"type": "api_key", "key": f"key-{name}"}


class Host:
    """This database and one `auth.json`; its rows are swapped in and out, so several hosts share the database."""

    def __init__(self, pool: ConnectionPool, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.pool, self.folder, self.rows, self._patch = pool, folder, [], monkeypatch
        folder.mkdir()

    @property
    def file(self) -> Path:
        return self.folder / "auth.json"

    def write(self, **logins: dict) -> None:
        self.file.write_text(json.dumps(logins))

    def read(self) -> dict:
        return json.loads(self.file.read_text())

    def run(self, function, *arguments):
        self._patch.setattr(login_sync, "pi_agent_dir", lambda: self.folder)
        with self.pool.connection() as connection:
            connection.execute("DELETE FROM login_changes")
            for row in self.rows:
                connection.execute("INSERT INTO login_changes VALUES (%s, %s, %s, %s, %s)", row)
        try:
            return function(self.pool, *arguments)
        finally:
            with self.pool.connection() as connection:
                self.rows = connection.execute("SELECT * FROM login_changes").fetchall()

    def ask(self, other: Host) -> None:
        self.run(take_over, other.run(newer_than, self.run(holdings)))


@pytest.fixture
def hosts(postgres_pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Host, Host]:
    monkeypatch.setattr(login_sync, "account_name", lambda _login: "me")
    return Host(postgres_pool, tmp_path / "one", monkeypatch), Host(postgres_pool, tmp_path / "two", monkeypatch)


def _meet(one: Host, two: Host) -> None:
    one.ask(two)
    two.ask(one)


def test_the_first_meeting_keeps_the_longest_valid_login_and_fills_the_missing_ones(hosts) -> None:
    one, two = hosts
    fresh = _oauth("fresh")
    one.write(anthropic=fresh, mistral=_key("m"))
    two.write(anthropic=_oauth("old", timedelta(hours=-3)), other={"type": "api_key", "key": "stays"})

    two.ask(one)
    one.ask(two)

    assert two.read() == {"anthropic": fresh, "mistral": _key("m"), "other": {"type": "api_key", "key": "stays"}}
    assert one.read() == {"anthropic": fresh, "mistral": _key("m")}
    assert two.file.stat().st_mode & 0o777 == 0o600


def test_a_new_login_and_a_logout_reach_the_other_host(hosts) -> None:
    one, two = hosts
    one.write(anthropic=_oauth("a"), mistral=_key("m"))
    two.write()
    _meet(one, two)

    again = _oauth("again", timedelta(hours=9))
    two.write(anthropic=again, mistral=_key("m"))
    _meet(one, two)
    assert one.read()["anthropic"] == again

    one.write(anthropic=again)
    _meet(one, two)
    _meet(one, two)
    assert (one.read(), two.read()) == ({"anthropic": again}, {"anthropic": again})


def test_a_lost_or_half_written_file_is_no_logout(hosts) -> None:
    one, two = hosts
    logins = {"anthropic": _oauth("a"), "mistral": _key("m")}
    one.write(**logins)
    two.write()
    _meet(one, two)

    two.file.write_text('{"anthropic": {"ty')
    with pytest.raises(LoginsUnreadable):
        two.run(holdings)
    two.file.write_text("{}")
    _meet(two, one)

    assert one.read() == two.read() == logins


def _sign_out(host: Host, provider: str) -> None:
    def remove(pool: ConnectionPool) -> None:
        with signing_out(pool, provider):
            host.write(**{name: login for name, login in host.read().items() if name != provider})

    host.run(remove)


@pytest.mark.parametrize("provider", ["anthropic", "mistral"])
def test_a_sign_out_of_the_last_login_stays_on_both_hosts(hosts, provider: str) -> None:
    one, two = hosts
    login = _oauth("a") if provider == "anthropic" else _key("m")
    one.write(**{provider: login})
    two.write()
    _meet(one, two)

    _sign_out(one, provider)
    if provider == "anthropic":
        two.write(anthropic=_oauth("a-renewed", timedelta(hours=9)))  # before it heard of the sign-out
    _meet(one, two)
    _meet(two, one)

    assert (one.read(), two.read()) == ({}, {})


def test_a_sign_out_of_the_active_claude_login_keeps_the_parked_account(hosts, monkeypatch) -> None:
    monkeypatch.setattr(login_sync, "account_name", lambda login: login.access.removeprefix("access-"))
    one, two = hosts
    parked = {"anthropic@b": _oauth("b")}
    one.write(anthropic=_oauth("a"), **parked)
    two.write()
    _meet(one, two)

    _sign_out(one, "anthropic")
    _meet(one, two)
    _meet(two, one)

    assert one.read() == two.read() == parked


def test_keys_that_run_a_command_or_read_a_variable_neither_leave_nor_arrive(hosts) -> None:
    one, two = hosts
    own = {"mistral": {"type": "api_key", "key": "!secret-tool mistral"}, "openrouter": {"type": "api_key", "key": "$KEY"}}
    one.write(**own)
    two.write(mistral=_key("m"), openrouter=_key("o"))

    _meet(one, two)

    assert two.run(newer_than, one.run(holdings)) == {}
    assert one.read() == own
    assert two.read() == {"mistral": _key("m"), "openrouter": _key("o")}
    with pytest.raises(ValueError, match="login"):
        NewerLogin.model_validate({"login": own["mistral"], "changed_at": datetime.now(UTC)})


def test_only_shared_providers_are_taken_over_and_a_login_changed_meanwhile_stays(hosts) -> None:
    one, _ = hosts
    one.write(anthropic=_oauth("a"))
    one.run(holdings)
    changed = _oauth("changed")
    one.write(anthropic=changed)
    past = datetime.now(UTC) - timedelta(seconds=30)
    incoming = {name: NewerLogin.model_validate({"login": _key("x"), "changed_at": past}) for name in ("anthropic", "github")}

    one.run(take_over, incoming)

    assert one.read() == {"anthropic": changed}


def test_a_write_waits_for_pis_lock_and_takes_an_abandoned_one(hosts) -> None:
    one, _ = hosts
    one.write()
    lock = one.folder / "auth.json.lock"
    lock.mkdir()
    long_ago = time.time() - 60
    os.utime(lock, (long_ago, long_ago))

    one.run(take_over, {"mistral": NewerLogin.model_validate({"login": _key("m"), "changed_at": datetime.now(UTC)})})

    assert one.read() == {"mistral": _key("m")}
    assert not lock.exists()


class Loop:
    """Runs the sync for a number of looks on a wall clock the test moves, with one other host `b.net`."""

    def __init__(self, host: Host, monkeypatch: pytest.MonkeyPatch, own: str | None) -> None:
        self.host, self.looks, self.slept, self.renewed_at = host, 0, 0.0, []
        self.turn = login_sync.RenewalTurn()
        self.answers = lambda: True
        self.pauses = lambda: False
        self._patch = monkeypatch
        client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        clock = SimpleNamespace(time=lambda: time.time() + self.slept, monotonic=time.monotonic, sleep=time.sleep)
        monkeypatch.setattr(login_sync, "time", clock)
        monkeypatch.setattr(login_sync.httpx, "AsyncClient", lambda **_: client)
        monkeypatch.setattr(login_sync.genai_host, "renew_login", self._renew)

        async def addresses() -> tuple[str | None, list[str]]:
            return own, [] if own is None else ["b.net"]

        monkeypatch.setattr(login_sync.machines, "host_addresses", addresses)

    def _answer(self, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(200 if self.answers() else 502, json={})

    async def _renew(self, _provider: str, _min_validity: timedelta) -> None:
        self.renewed_at.append(self.looks + 1)
        self.host.write(anthropic=_oauth("renewed"))

    def run(self, looks: int) -> None:
        async def sync(pool: ConnectionPool) -> None:
            done = asyncio.Event()

            async def pause(_seconds: float) -> None:
                self.pauses()
                self.looks += 1
                if self.looks == looks:
                    done.set()
                    await asyncio.Event().wait()

            self._patch.setattr(background, "asyncio", SimpleNamespace(**vars(asyncio) | {"sleep": pause}))
            jobs = background.BackgroundJobs()
            jobs.start("login-sync", login_sync.sync_forever(pool, self.turn))
            await asyncio.wait_for(done.wait(), 30)
            await jobs.stop()

        self.host.run(lambda pool: asyncio.run(sync(pool)))


@pytest.mark.parametrize(
    ("own", "answers", "renewed_at"),
    [("a.net", True, [1]), ("c.net", True, []), ("a.net", False, [12]), ("c.net", False, [12])],
)
def test_the_first_answering_host_renews_and_a_silent_one_counts_as_off_after_a_minute(
    hosts, monkeypatch, own: str, answers: bool, renewed_at: list[int]
) -> None:
    one, _ = hosts
    one.write(anthropic=_oauth("a", timedelta(minutes=40)))
    loop = Loop(one, monkeypatch, own)
    loop.answers = lambda: answers

    loop.run(looks=20)

    assert loop.renewed_at == renewed_at


@pytest.mark.parametrize(
    ("own", "looks", "is_own"),
    [("a.net", 1, True), ("c.net", 20, False), (None, login_sync._SILENT_LOOKS - 1, False), (None, login_sync._SILENT_LOOKS, True)],
)
def test_the_renewal_turn_is_the_first_hosts_or_a_lone_ones_after_a_minute(
    hosts, monkeypatch, own: str | None, looks: int, is_own: bool
) -> None:
    one, _ = hosts
    one.write(anthropic=_oauth("a"))
    loop = Loop(one, monkeypatch, own)

    loop.run(looks)

    assert loop.turn.is_own() is is_own
    loop.slept = 8 * 3600
    assert not loop.turn.is_own()


@pytest.mark.parametrize("sleeps_while", ["asking", "pausing"])
def test_a_host_that_slept_waits_for_the_others_again_before_it_renews(hosts, monkeypatch, sleeps_while: str) -> None:
    one, _ = hosts
    one.write(anthropic=_oauth("a"))
    loop = Loop(one, monkeypatch, "a.net")

    def sleep_in_look_15(moment: str) -> bool:
        if moment == sleeps_while and loop.looks == 14:
            loop.slept = 8 * 3600
            one.write(anthropic=_oauth("a", timedelta(minutes=-10)))
        return False

    loop.answers = lambda: sleep_in_look_15("asking")
    loop.pauses = lambda: sleep_in_look_15("pausing")
    loop.run(looks=35)

    assert loop.renewed_at == [15 + login_sync._SILENT_LOOKS]


def test_a_change_is_dated_when_it_happens_also_without_a_tailnet(hosts, monkeypatch) -> None:
    one, two = hosts
    one.write(mistral=_key("m"))
    one.run(holdings)
    one.write(mistral=_key("offline"))
    Loop(one, monkeypatch, None).run(looks=1)

    two.write(mistral=_key("m"))
    two.run(holdings)
    two.write(mistral=_key("later"))
    _meet(two, one)

    assert one.read() == two.read() == {"mistral": _key("later")}


def test_a_login_made_after_all_were_gone_beats_the_one_of_a_host_that_was_off(hosts) -> None:
    one, two = hosts
    one.write(anthropic=_oauth("a"))
    two.write()
    _meet(one, two)
    one.write(anthropic=_oauth("dead", timedelta(hours=7)))
    _meet(one, two)

    # one is off from now on
    two.write()
    two.run(holdings)
    fresh = _oauth("fresh")
    two.write(anthropic=fresh)
    two.run(holdings)
    _meet(one, two)

    assert one.read() == two.read() == {"anthropic": fresh}


def test_a_login_that_never_ends_is_shared_and_yields_to_a_later_one(hosts) -> None:
    one, two = hosts
    never = {"type": "oauth", "access": "key", "refresh": "", "expires": 2**53 - 1}
    one.write(openrouter=never)
    two.write()
    _meet(one, two)
    assert two.read() == {"openrouter": never}

    two.write(openrouter=_key("later"))
    _meet(one, two)
    assert one.read() == {"openrouter": _key("later")}


def test_a_logout_of_the_only_login_writes_the_file_once(hosts) -> None:
    one, _ = hosts
    one.write(anthropic=_oauth("a"))
    logout = {"anthropic": NewerLogin(login=None, changed_at=datetime.now(UTC) + timedelta(seconds=1))}
    one.run(take_over, logout)
    written = one.file.stat().st_ino
    assert one.run(holdings)["anthropic"].digest is None

    one.run(take_over, logout)

    assert (one.read(), one.file.stat().st_ino) == ({}, written)


def test_genai_host_is_asked_to_renew_by_provider_and_validity(monkeypatch) -> None:
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(login_sync.genai_host, "token", lambda: "full")
    monkeypatch.setattr(login_sync.genai_host, "_transport", httpx.MockTransport(answer))

    asyncio.run(login_sync.genai_host.renew_login("anthropic", timedelta(hours=1)))

    [request] = requests
    assert (request.method, request.url.path) == ("POST", "/logins/renew")
    assert json.loads(request.content) == {"provider": "anthropic", "minValidityMs": 3_600_000}


def test_a_refused_answer_is_logged_without_its_logins(hosts, caplog) -> None:
    one, _ = hosts
    answer = {"mistral": {"login": {"type": "api_key", "key": "!top-secret"}, "changed_at": "2026-12-25T00:00:00Z"}}
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=answer)))

    with caplog.at_level(logging.WARNING):
        assert not asyncio.run(login_sync._ask(client, one.pool, "refused.net", {}))

    assert "ValidationError" in caplog.text
    assert "top-secret" not in caplog.text


def test_the_route_needs_host_access(hosts, monkeypatch) -> None:
    from backend.identity import HOST_CAPABILITY
    from backend.server import app

    one, _ = hosts
    one.write(mistral=_key("m"))
    monkeypatch.setattr("backend.identity.get_postgres_pool", lambda: one.pool)
    monkeypatch.setattr("backend.routes.machines.get_postgres_pool", lambda: one.pool)
    client = TestClient(app, base_url="http://localhost")
    login = {"Tailscale-User-Login": "owner@example.com"}
    held = {"mistral": HeldLogin(digest="else", changed_at=datetime(1999, 1, 1, tzinfo=UTC)).model_dump(mode="json")}

    def ask(_pool: ConnectionPool, headers: dict[str, str]):
        return client.post("/api/machines/logins", json=held, headers=headers)

    assert one.run(ask, login).status_code == 403
    granted = one.run(ask, login | {"Tailscale-App-Capabilities": json.dumps({HOST_CAPABILITY: [{}]})})
    assert (granted.status_code, granted.json()["mistral"]["login"]) == (200, _key("m"))
    assert granted.headers["cache-control"] == "no-store"
