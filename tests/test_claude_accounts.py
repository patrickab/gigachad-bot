"""The Claude accounts Pi uses: switching, renewing and removing logins, and leaving a used-up account."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import math
import random
import threading
from typing import TYPE_CHECKING

import anyio
from fastapi.testclient import TestClient
import httpx
import pytest

from backend.identity import HOST_CAPABILITY
from backend.server import app
from lib.machine_sync import claude_accounts, claude_api_keys, login_sync
from lib.machine_sync.claude_api_keys import credit_cycle, credits_of, held, key_to_spend, record_spend
from lib.machine_sync.claude_api_keys import newer_than as keys_newer_than
from lib.machine_sync.claude_api_keys import take_over as take_over_keys
from lib.machine_sync.login_sync import holdings, newer_than, take_over
from lib.model_access import genai_host, provider_usage
from tests.support.database import database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.genai_host import AUTHORIZED, TOKEN, genai_host_token_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from psycopg_pool import ConnectionPool

OWNER = {
    "Tailscale-User-Login": "owner@example.com",
    "Tailscale-App-Capabilities": json.dumps({HOST_CAPABILITY: [{}]}),
}


def _login(name: str, valid: timedelta = timedelta(hours=8)) -> dict:
    expires = int((datetime.now(UTC) + valid).timestamp() * 1000)
    return {"type": "oauth", "access": f"access-{name}", "refresh": f"refresh-{name}", "expires": expires}


class Setup:
    """`auth.json`, Anthropic's profile endpoint and genai-host, which renews a login about to end by adding `+` to it."""

    def __init__(self, folder: Path) -> None:
        self.file = folder / "auth.json"
        self.client = TestClient(app, base_url="http://localhost")
        self.ended: set[str] = set()
        self.is_online = True

    def write(self, **logins: dict) -> None:
        self.file.write_text(json.dumps(logins))

    def read(self) -> dict[str, str]:
        """The access token at each place."""
        return {place: login.get("access", login.get("key")) for place, login in json.loads(self.file.read_text()).items()}

    def profile(self, _url: str, headers: dict[str, str], **_: object) -> httpx.Response:
        request = httpx.Request("GET", _url)
        if not self.is_online:
            raise httpx.ConnectError("offline", request=request)
        name = headers["Authorization"].removeprefix("Bearer access-")
        if name in self.ended:
            return httpx.Response(401, request=request)
        email, _, team = name.split("+")[0].partition("/")
        profile = {"account": {"email": email}, "organization": {"name": team or f"{email}'s Organization"}}
        return httpx.Response(200, json=profile, request=request)

    async def renew(self, provider: str, min_validity: timedelta) -> None:
        logins = json.loads(self.file.read_text())
        login = logins[provider]
        if login["expires"] / 1000 > (datetime.now(UTC) + min_validity).timestamp():
            return
        if login["access"].removeprefix("access-") in self.ended:
            raise genai_host.GenaiHostRejected(502, "could not be renewed", None)
        logins[provider] = _login(login["access"].removeprefix("access-") + "+")
        self.file.write_text(json.dumps(logins))

    def get(self) -> dict:
        answer = self.client.get("/api/claude-accounts", headers=OWNER)
        assert answer.status_code == 200, answer.text
        return answer.json()

    def post(self, action: str, **body: str) -> int:
        return self.client.post(f"/api/claude-accounts/{action}", json=body, headers=OWNER).status_code


@pytest.fixture
def setup(postgres_pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Setup:
    made = Setup(tmp_path)
    monkeypatch.setattr(login_sync, "pi_agent_dir", lambda: tmp_path)
    monkeypatch.setattr(login_sync.httpx, "get", made.profile)
    monkeypatch.setattr(login_sync, "_account_names", {})
    monkeypatch.setattr(login_sync, "_claude_waits_until", -math.inf)
    monkeypatch.setattr(login_sync, "_naming_waits_until", -math.inf)
    monkeypatch.setattr(claude_accounts, "_naming_waits_until", {})
    monkeypatch.setattr(genai_host, "renew_login", made.renew)
    monkeypatch.setattr("backend.identity.get_postgres_pool", lambda: postgres_pool)
    monkeypatch.setattr("backend.routes.models.get_postgres_pool", lambda: postgres_pool)
    return made


def test_switching_swaps_the_two_logins_and_back(setup: Setup) -> None:
    mistral = {"type": "api_key", "key": "m"}
    setup.write(**{"anthropic": _login("me@x"), "anthropic@me@x (Team)": _login("me@x/Team"), "mistral": mistral})
    assert setup.get() == {"active": "me@x", "others": ["me@x (Team)"]}

    assert setup.post("switch", account="me@x (Team)") == 204

    assert setup.get() == {"active": "me@x (Team)", "others": ["me@x"]}
    assert setup.read() == {"anthropic": "access-me@x/Team", "anthropic@me@x": "access-me@x", "mistral": "m"}
    assert setup.file.stat().st_mode & 0o777 == 0o600

    assert setup.post("switch", account="me@x") == 204
    assert setup.get() == {"active": "me@x", "others": ["me@x (Team)"]}


def test_a_login_that_rested_is_renewed_when_chosen_and_an_ended_one_changes_nothing(setup: Setup) -> None:
    long_ago = timedelta(hours=-9)
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b", long_ago), "anthropic@c": _login("c", long_ago)})
    setup.ended = {"c"}
    before = setup.file.read_text()

    assert setup.post("switch", account="c") == 409
    assert json.loads(setup.file.read_text()) == json.loads(before)

    assert setup.post("switch", account="b") == 204
    assert setup.read() == {"anthropic": "access-b+", "anthropic@a": "access-a", "anthropic@c": "access-c"}


def test_an_ended_login_can_be_left_but_a_lost_connection_changes_nothing(setup: Setup, postgres_pool, monkeypatch) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    setup.is_online = False
    assert setup.post("switch", account="b") == 502
    assert setup.read() == {"anthropic": "access-a", "anthropic@b": "access-b"}

    setup.is_online = True
    setup.ended = {"a"}
    assert setup.post("switch", account="b") == 204
    setup.ended = {"a", "b"}
    monkeypatch.setattr(login_sync, "_account_names", {})
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE login_changes SET account = NULL")
    setup.write(**json.loads(setup.file.read_text()), **{"anthropic@c": _login("c")})
    assert setup.post("switch", account="c") == 204
    parked = setup.read()
    assert parked.pop("anthropic") == "access-c"
    assert sorted(parked.values()) == ["access-a", "access-b"]
    assert all(place.startswith(f"anthropic@{login_sync.UNNAMED} ") for place in parked)


def test_an_api_key_and_an_unknown_account_are_refused(setup: Setup) -> None:
    setup.write(**{"anthropic": {"type": "api_key", "key": "k"}, "anthropic@b": _login("b")})
    assert setup.get() == {"active": None, "others": ["b"]}
    assert setup.post("switch", account="b") == 409
    assert setup.post("switch", account="nobody") == 404
    assert setup.read() == {"anthropic": "k", "anthropic@b": "access-b"}


def test_the_routes_need_host_access(setup: Setup) -> None:
    setup.write()
    login = {"Tailscale-User-Login": "owner@example.com"}
    assert setup.client.get("/api/claude-accounts", headers=login).status_code == 403
    assert setup.client.post("/api/claude-accounts/switch", json={"account": "b"}, headers=login).status_code == 403


def test_a_reset_is_spent_only_for_the_account_pi_uses(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    spent: list[tuple[str, str]] = []
    monkeypatch.setattr("backend.routes.models.redeem_reset", lambda *ids: spent.append(ids) or "reset")
    body = {"grant_id": "launch-1", "request_id": "r1"}

    refused = setup.client.post("/api/provider-usage/reset", json={**body, "account": "b"}, headers=OWNER)
    assert (refused.status_code, spent) == (409, [])

    answer = setup.client.post("/api/provider-usage/reset", json={**body, "account": "a"}, headers=OWNER)
    assert (answer.json(), spent) == ({"result": "reset"}, [("launch-1", "r1")])


def _post_login(setup: Setup, body: object, token: str = TOKEN) -> httpx.Response:
    headers = {"Authorization": f"Bearer {token}"}
    return setup.client.post("/api/internal/tools/claude-accounts", json=body, headers=headers)


@pytest.fixture
def genai_host_setup(
    setup: Setup, postgres_pool: ConnectionPool, genai_host_token: Path, monkeypatch: pytest.MonkeyPatch
) -> Setup:
    monkeypatch.setattr("backend.routes.tool_server.get_postgres_pool", lambda: postgres_pool)
    return setup


def test_a_new_account_waits_until_chosen_unless_it_is_the_only_one(genai_host_setup: Setup) -> None:
    genai_host_setup.write()
    for name in ("a", "b", "a++"):  # the last is the active account once more
        assert _post_login(genai_host_setup, {"login": _login(name)}).status_code == 204
        assert genai_host_setup.get()["active"] == "a"
    assert genai_host_setup.read() == {"anthropic": "access-a++", "anthropic@b": "access-b"}

    assert genai_host_setup.post("remove", account="b") == 204
    assert genai_host_setup.get() == {"active": "a", "others": []}


def test_a_login_outlasts_a_failing_profile_and_parks_neither_over_a_switch_meanwhile(
    genai_host_setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    genai_host_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    failures = iter([True])

    def flaky(url: str, **options) -> httpx.Response:
        if next(failures, False):
            genai_host_setup.write(**{"anthropic": _login("b"), "anthropic@a": _login("a")})  # a switch meanwhile
            raise httpx.ConnectError("offline", request=httpx.Request("GET", url))
        return genai_host_setup.profile(url, **options)

    monkeypatch.setattr(login_sync.httpx, "get", flaky)
    assert _post_login(genai_host_setup, {"login": _login("a++", timedelta(hours=9))}).status_code == 204
    assert genai_host_setup.get() == {"active": "b", "others": ["a"]}
    assert genai_host_setup.read() == {"anthropic": "access-b", "anthropic@a": "access-a++"}


@pytest.mark.parametrize(
    ("held", "posted", "expected"),
    [
        pytest.param({"anthropic": "a"}, "b", {"anthropic": "access-a", "anthropic@b": "access-b"}, id="new account"),
        pytest.param({}, "b", {"anthropic": "access-b"}, id="only account"),
        pytest.param({"anthropic": "a"}, "a+", {"anthropic": "access-a+"}, id="account in use"),
        pytest.param(
            {"anthropic": "a", "anthropic@b": "b"}, "b+", {"anthropic": "access-a", "anthropic@b": "access-b+"}, id="parked account"
        ),
    ],
)
def test_a_login_that_cannot_be_named_now_is_kept_and_gets_its_name_later(
    genai_host_setup: Setup, held: dict, posted: str, expected: dict
) -> None:
    genai_host_setup.write(**{place: _login(name) for place, name in held.items()})
    genai_host_setup.is_online = False
    assert _post_login(genai_host_setup, {"login": _login(posted, timedelta(hours=9))}).status_code == 204
    kept = genai_host_setup.read()
    assert sorted(kept.values()) == sorted([*(f"access-{name}" for name in held.values()), f"access-{posted}"])

    genai_host_setup.is_online = True
    accounts = genai_host_setup.get()
    assert genai_host_setup.read() == expected
    active = expected["anthropic"].removeprefix("access-").removesuffix("+")
    parked = [place.removeprefix("anthropic@") for place in expected if place != "anthropic"]
    assert accounts == {"active": active, "others": parked}


def test_a_login_chosen_before_it_has_a_name_gets_one_later(
    genai_host_setup: Setup, postgres_pool: ConnectionPool
) -> None:
    genai_host_setup.write(anthropic=_login("a"))
    assert genai_host_setup.get()["active"] == "a"
    holdings(postgres_pool)
    genai_host_setup.is_online = False
    assert _post_login(genai_host_setup, {"login": _login("b")}).status_code == 204
    [unnamed] = genai_host_setup.get()["others"]
    assert genai_host_setup.post("switch", account=unnamed) == 204
    assert genai_host_setup.read() == {"anthropic": "access-b", "anthropic@a": "access-a"}

    genai_host_setup.is_online = True
    assert genai_host_setup.get() == {"active": "b", "others": ["a"]}


@pytest.mark.parametrize(
    ("valid", "is_online", "ended", "asked"),
    [
        pytest.param(timedelta(minutes=-1), True, set(), 0, id="expired"),
        pytest.param(timedelta(hours=8), False, set(), 1, id="no answer"),
        pytest.param(timedelta(hours=8), True, {"b"}, 1, id="refused"),
    ],
)
def test_a_parked_login_that_cannot_be_named_is_not_asked_about_at_every_read(
    setup: Setup, monkeypatch: pytest.MonkeyPatch, valid: timedelta, is_online: bool, ended: set[str], asked: int
) -> None:
    unnamed = f"{login_sync.UNNAMED} 123456"
    setup.write(anthropic=_login("a"))
    assert setup.get()["active"] == "a"
    setup.write(**{"anthropic": _login("a"), f"anthropic@{unnamed}": _login("b", valid)})
    setup.is_online, setup.ended = is_online, ended
    questions: list[str] = []

    def counted_profile(url: str, **options) -> httpx.Response:
        questions.append(url)
        return setup.profile(url, **options)

    monkeypatch.setattr(login_sync.httpx, "get", counted_profile)
    for _ in range(3):
        assert setup.get() == {"active": "a", "others": [unnamed]}
    assert len(questions) == asked


def test_a_parked_login_stays_while_the_active_one_cannot_be_named(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    unnamed = f"{login_sync.UNNAMED} 123456"
    parked = _login("b")
    setup.write(**{"anthropic": _login("a"), f"anthropic@{unnamed}": parked})

    def signed_in_anew_during_the_read(url: str, headers: dict[str, str], **options) -> httpx.Response:
        if headers["Authorization"] == "Bearer access-c":
            raise httpx.ConnectError("offline", request=httpx.Request("GET", url))
        if headers["Authorization"] == "Bearer access-b":
            setup.write(**{"anthropic": _login("c"), f"anthropic@{unnamed}": parked})
        return setup.profile(url, headers, **options)

    monkeypatch.setattr(login_sync.httpx, "get", signed_in_anew_during_the_read)
    assert setup.get() == {"active": "a", "others": [unnamed]}
    assert setup.read() == {"anthropic": "access-c", f"anthropic@{unnamed}": "access-b"}

    monkeypatch.setattr(login_sync.httpx, "get", setup.profile)
    assert setup.get() == {"active": "c", "others": ["b"]}


@pytest.mark.parametrize(
    "body",
    [{"login": {"type": "oauth", "refresh": "refresh-secret", "expires": 1}}, {"logon": _login("secret")}, ["refresh-secret"]],
)
def test_a_malformed_login_is_refused_without_quoting_it(genai_host_setup: Setup, body: object) -> None:
    genai_host_setup.write(anthropic=_login("a"))
    answer = _post_login(genai_host_setup, body)
    assert answer.status_code == 409
    assert "secret" not in answer.text
    assert genai_host_setup.read() == {"anthropic": "access-a"}


def test_only_genai_host_may_post_a_login(genai_host_setup: Setup) -> None:
    genai_host_setup.write()
    assert _post_login(genai_host_setup, {"login": _login("b")}, token="wrong").status_code == 401
    assert genai_host_setup.read() == {}


class Hosts:
    """Two hosts on one database: the rows of each are swapped in and out."""

    def __init__(self, setup: Setup, pool: ConnectionPool, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.setup, self.pool, self._patch = setup, pool, monkeypatch
        self.files = {"here": folder / "auth.json", "there": folder / "other" / "auth.json"}
        self.files["there"].parent.mkdir()
        self.rows: dict[str, list] = {"here": [], "there": []}

    def on(self, host: str, function, *arguments):
        self._patch.setattr(login_sync, "pi_agent_dir", lambda: self.files[host].parent)
        self._patch.setattr(self.setup, "file", self.files[host])
        with self.pool.connection() as connection:
            connection.execute("DELETE FROM login_changes")
            for row in self.rows[host]:
                connection.execute("INSERT INTO login_changes VALUES (%s, %s, %s, %s, %s)", row)
        answer = function(*arguments)
        with self.pool.connection() as connection:
            self.rows[host] = connection.execute("SELECT * FROM login_changes").fetchall()
        return answer

    def post(self, host: str, action: str, account: str) -> None:
        assert self.on(host, lambda: self.setup.post(action, account=account)) == 204

    def renew(self, host: str) -> None:
        """Pi on this host renews the account it uses."""
        logins = json.loads(self.files[host].read_text())
        logins["anthropic"] = _login(logins["anthropic"]["access"].removeprefix("access-") + "+")
        self.files[host].write_text(json.dumps(logins))
        self.on(host, holdings, self.pool)

    def ask(self, asking: str, asked: str) -> None:
        newer = self.on(asked, newer_than, self.pool, self.on(asking, holdings, self.pool))
        self.on(asking, take_over, self.pool, newer)

    def meet(self, first: str = "there") -> dict[str, str]:
        """Both ask each other until nothing is left to tell; what both hold then."""
        second = "here" if first == "there" else "there"
        for _ in range(2):
            self.ask(first, second)
            self.ask(second, first)
        held = [{place: login["access"] for place, login in json.loads(file.read_text()).items()} for file in self.files.values()]
        assert held[0] == held[1]
        return held[0]


@pytest.fixture
def hosts(setup: Setup, postgres_pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Hosts:
    made = Hosts(setup, postgres_pool, tmp_path, monkeypatch)
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b"), "anthropic@c": _login("c")})
    made.meet()
    return made


@pytest.mark.parametrize("first", ["here", "there"])
def test_a_login_named_on_both_hosts_is_kept_once(hosts: Hosts, first: str) -> None:
    hosts.setup.is_online = False
    hosts.on("here", anyio.run, anyio.to_thread.run_sync, claude_accounts.add_login, hosts.pool, _login("d"))
    assert "access-d" in hosts.meet().values()
    hosts.setup.is_online = True
    for host in ("here", "there"):
        assert hosts.on(host, hosts.setup.get)["others"] == ["b", "c", "d"]
    parked = {f"anthropic@{name}": f"access-{name}" for name in "bcd"}
    assert hosts.meet(first) == {"anthropic": "access-a", **parked}


def test_a_switch_and_a_removal_reach_another_host(hosts: Hosts) -> None:
    hosts.post("here", "switch", "b")
    assert hosts.meet() == {"anthropic": "access-b", "anthropic@a": "access-a", "anthropic@c": "access-c"}
    hosts.post("here", "remove", "a")
    assert hosts.meet() == {"anthropic": "access-b", "anthropic@c": "access-c"}


@pytest.mark.parametrize("first", ["here", "there"])
def test_a_switch_outranks_a_renewal_on_a_host_that_missed_it(hosts: Hosts, first: str) -> None:
    hosts.post("here", "switch", "b")
    hosts.renew("there")
    assert hosts.meet(first) == {"anthropic": "access-b", "anthropic@a": "access-a+", "anthropic@c": "access-c"}
    # Within one choice the newest login still wins
    hosts.renew("there")
    assert hosts.meet(first)["anthropic"] == "access-b+"


@pytest.mark.parametrize("first", ["here", "there"])
def test_two_switches_apart_keep_every_account(hosts: Hosts, first: str) -> None:
    hosts.post("here", "switch", "b")
    hosts.renew("here")
    hosts.post("there", "switch", "c")
    assert hosts.meet(first) == {"anthropic": "access-c", "anthropic@a": "access-a", "anthropic@b": "access-b+"}


@pytest.mark.parametrize("first", ["here", "there"])
def test_an_account_removed_after_the_switch_stays_removed(hosts: Hosts, first: str) -> None:
    hosts.post("here", "switch", "b")
    hosts.post("here", "remove", "a")
    hosts.renew("there")
    assert hosts.meet(first) == {"anthropic": "access-b", "anthropic@c": "access-c"}


@pytest.mark.parametrize("first", ["here", "there"])
@pytest.mark.parametrize("ended", [set(), {"a"}])
def test_an_outdated_copy_never_replaces_the_login_renewed_before_the_switch(hosts: Hosts, first: str, ended: set[str]) -> None:
    hosts.renew("here")
    hosts.post("here", "switch", "b")
    hosts.setup.ended = ended
    assert hosts.meet(first) == {"anthropic": "access-b", "anthropic@a": "access-a+", "anthropic@c": "access-c"}


@pytest.mark.parametrize("first", ["here", "there"])
def test_a_login_only_this_host_renewed_is_kept_without_a_name(hosts: Hosts, first: str) -> None:
    hosts.post("here", "switch", "b")
    hosts.renew("there")
    hosts.setup.ended = {"a+"}
    assert "access-a+" in hosts.meet(first).values()


def test_a_displaced_login_waits_for_its_name_and_holds_up_no_other(hosts: Hosts, monkeypatch) -> None:
    hosts.post("here", "switch", "b")
    hosts.setup.is_online = False
    hosts.renew("there")
    here = json.loads(hosts.files["here"].read_text())
    hosts.files["here"].write_text(json.dumps(here | {"mistral": {"type": "api_key", "key": "m"}}))
    before = json.loads(hosts.files["there"].read_text())
    hosts.ask("there", "here")
    assert json.loads(hosts.files["there"].read_text()) == before | {"mistral": {"type": "api_key", "key": "m"}}

    hosts.setup.is_online = True
    hosts.ask("there", "here")  # still pausing
    assert json.loads(hosts.files["there"].read_text())["anthropic"]["access"] == "access-a+"
    monkeypatch.setattr(login_sync, "_claude_waits_until", -math.inf)
    hosts.ask("there", "here")
    after = json.loads(hosts.files["there"].read_text())
    assert (after["anthropic"]["access"], after["anthropic@a"]["access"]) == ("access-b", "access-a+")


def _take_over_a_switch(hosts: Hosts) -> None:
    hosts.post("there", "switch", "b")
    hosts.ask("here", "there")


@pytest.mark.parametrize(
    "act",
    [
        pytest.param(lambda hosts: hosts.post("here", "switch", "b"), id="switch"),
        pytest.param(
            lambda hosts: hosts.on(
                "here", anyio.run, anyio.to_thread.run_sync, claude_accounts.add_login, hosts.pool, _login("d")
            ),
            id="add",
        ),
        pytest.param(lambda hosts: hosts.on("here", hosts.setup.get), id="name a parked login"),
        pytest.param(_take_over_a_switch, id="take over a switch"),
    ],
)
def test_anthropic_is_never_asked_while_pis_file_is_locked(hosts: Hosts, monkeypatch: pytest.MonkeyPatch, act) -> None:
    # The name of a refused login is not remembered, so each need of it asks again
    hosts.setup.ended = {"refused"}
    unnamed = f"anthropic@{login_sync.UNNAMED} 123456"
    logins = {"anthropic": _login("refused"), "anthropic@b": _login("b"), unnamed: _login("c")}
    hosts.files["here"].write_text(json.dumps(logins))
    was_locked: list[bool] = []

    def profile(url: str, **options) -> httpx.Response:
        was_locked.append(hosts.setup.file.with_name("auth.json.lock").exists())
        return hosts.setup.profile(url, **options)

    monkeypatch.setattr(login_sync.httpx, "get", profile)
    act(hosts)
    assert was_locked
    assert not any(was_locked)


@pytest.mark.parametrize("first", ["here", "there"])
def test_a_switch_by_another_instance_on_the_same_file_is_a_choice(hosts: Hosts, first: str) -> None:
    logins = json.loads(hosts.files["here"].read_text())
    logins["anthropic@a"], logins["anthropic"] = logins["anthropic"], logins.pop("anthropic@b")
    hosts.files["here"].write_text(json.dumps(logins))
    hosts.on("here", holdings, hosts.pool)
    hosts.renew("there")
    assert hosts.meet(first) == {"anthropic": "access-b", "anthropic@a": "access-a+", "anthropic@c": "access-c"}


@pytest.mark.parametrize("first", ["here", "there"])
@pytest.mark.parametrize("ended", [set(), {"a"}])
def test_a_switch_away_and_back_keeps_the_login_renewed_elsewhere(hosts: Hosts, first: str, ended: set[str]) -> None:
    hosts.post("here", "switch", "b")
    hosts.post("here", "switch", "a")
    hosts.renew("there")
    hosts.setup.ended = ended
    assert hosts.meet(first) == {"anthropic": "access-a+", "anthropic@b": "access-b", "anthropic@c": "access-c"}


@pytest.mark.parametrize("first", ["here", "there"])
@pytest.mark.parametrize("ended", [set(), {"a"}])
def test_the_same_switch_on_both_hosts_keeps_the_renewed_parked_login(hosts: Hosts, first: str, ended: set[str]) -> None:
    hosts.renew("there")
    hosts.post("there", "switch", "b")
    hosts.post("here", "switch", "b")
    hosts.setup.ended = ended
    assert hosts.meet(first) == {"anthropic": "access-b", "anthropic@a": "access-a+", "anthropic@c": "access-c"}


@pytest.mark.parametrize("first", ["here", "there"])
def test_a_sign_in_after_the_file_was_lost_beats_an_older_switch(hosts: Hosts, first: str) -> None:
    hosts.post("here", "switch", "b")
    hosts.meet()
    hosts.files["here"].unlink()
    hosts.on("here", holdings, hosts.pool)
    hosts.files["here"].write_text(json.dumps({"anthropic": _login("b++")}))
    assert hosts.meet(first) == {"anthropic": "access-b++", "anthropic@a": "access-a", "anthropic@c": "access-c"}


def test_a_logout_during_a_switch_is_refused(setup: Setup, monkeypatch) -> None:
    async def log_out(_provider: str, validity: timedelta) -> None:
        if validity == claude_accounts._RENEWED_FOR:
            setup.write(mistral={"type": "api_key", "key": "m"})

    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    monkeypatch.setattr(genai_host, "renew_login", log_out)
    assert setup.post("switch", account="b") == 409


@pytest.mark.parametrize("first", ["here", "there"])
def test_an_ended_login_noticed_late_does_not_replace_a_later_renewal(hosts: Hosts, first: str) -> None:
    hosts.renew("there")
    late = json.loads(hosts.files["here"].read_text())
    late["anthropic"] = _login("a+late", timedelta(hours=1))
    hosts.setup.ended = {"a+late"}
    hosts.files["here"].write_text(json.dumps(late))
    assert hosts.meet(first)["anthropic"] == "access-a+"


@pytest.mark.parametrize("seed", range(25))
def test_no_order_of_events_on_three_hosts_loses_a_login(hosts: Hosts, tmp_path: Path, seed: int) -> None:
    """The newest login of every account survives, the last switch counts, and all hosts agree."""
    chance = random.Random(seed)
    hosts.files["third"] = tmp_path / "third" / "auth.json"
    hosts.files["third"].parent.mkdir()
    hosts.files["third"].write_text("{}")
    hosts.rows["third"] = []
    names = list(hosts.files)
    pairs = [(asking, asked) for asking in names for asked in names if asking != asked]
    for pair in pairs:
        hosts.ask(*pair)
    active, newest, removed, events = "a", {name: f"access-{name}" for name in "abc"}, set(), []
    expires = int(datetime.now(UTC).timestamp() * 1000) + 10**8
    for step in range(25):
        host = chance.choice(names)
        logins = json.loads(hosts.files[host].read_text())
        parked = sorted(place.removeprefix("anthropic@") for place in logins if place.startswith("anthropic@"))
        event = chance.choice(["renew", "renew", "switch", "switch", "ask", "ask", "remove"])
        events.append((event, host))
        if event == "ask":
            events[-1] = pair = chance.choice(pairs)
            hosts.ask(*pair)
        elif event == "renew":
            before = logins["anthropic"]["access"].removeprefix("access-")
            account = before.split("+")[0]
            if chance.random() < 0.5:
                hosts.setup.ended.add(before)
            events[-1] += (account, step)
            newest[account] = f"access-{account}+{step}"
            logins["anthropic"] = _login(f"{account}+{step}") | {"expires": expires + step}
            hosts.files[host].write_text(json.dumps(logins))
            hosts.on(host, holdings, hosts.pool)
        elif parked:
            account = chance.choice(parked)
            if event == "switch":
                events[-1] += (account,)
                hosts.post(host, "switch", account)
                active = account
            elif chance.random() < 0.3:
                events[-1] += (account,)
                hosts.post(host, "remove", account)
                removed.add(account)
    for _ in range(3):
        chance.shuffle(pairs)
        for pair in pairs:
            hosts.ask(*pair)
    held = [{place: login["access"] for place, login in json.loads(file.read_text()).items()} for file in hosts.files.values()]
    assert held[0] == held[1] == held[2], "\n".join(map(str, events))
    assert held[0]["anthropic"].removeprefix("access-").split("+")[0] == active, "\n".join(map(str, events))
    found = {token.removeprefix("access-").split("+")[0]: token for token in held[0].values()}
    assert len(found) == len(held[0]), "\n".join(map(str, events))
    assert {name: found.get(name) for name in newest if name not in removed} == {
        name: token for name, token in newest.items() if name not in removed
    }, "\n".join(map(str, events))


class Quota:
    """genai-host's usage of the login in use: used up until the time `ends` names for it. Its cache keeps the last answer."""

    def __init__(self, setup: Setup) -> None:
        self.setup = setup
        self.ends: dict[str, datetime] = {}
        self.label: str | None = None
        self.with_session_window: set[str] = set()
        self.cached: provider_usage.UsageBody | None = None
        self.is_refused = False

    def fetch(self, refresh: bool) -> provider_usage.UsageBody:
        if self.is_refused:
            return provider_usage.UsageBody.model_validate({"reports": [{"provider": "anthropic"}]})
        if refresh or self.cached is None:
            name = self.setup.read()["anthropic"].removeprefix("access-")
            end = self.ends.get(name)
            limit = {"window": "7d", "usedPercent": 100 if end else 40, "resetsAt": end.isoformat() if end else None}
            session = [{"window": "5h", "usedPercent": 10, "resetsAt": None}] if name in self.with_session_window else []
            report = {"provider": "anthropic", "limits": [limit | {"label": self.label}, *session]}
            self.cached = provider_usage.UsageBody.model_validate({"reports": [report]})
        return self.cached


@pytest.fixture
def quota(setup: Setup, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch) -> Quota:
    made = Quota(setup)
    with postgres_pool.connection() as connection:
        connection.execute("DELETE FROM claude_account_limits")
    monkeypatch.setattr(provider_usage, "_fetch", made.fetch)
    return made


def _own_turn() -> login_sync.RenewalTurn:
    turn = login_sync.RenewalTurn()
    turn.note(is_own=True)
    return turn


def _look(watch: claude_accounts.LimitWatch, quota: Quota) -> str:
    """The login Pi uses after a look, whose first read is up to date."""
    quota.cached = None
    anyio.run(anyio.to_thread.run_sync, watch.look)
    return quota.setup.read()["anthropic"]


def test_a_used_up_account_is_left_for_one_with_room(setup: Setup, quota: Quota, postgres_pool: ConnectionPool) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b"), "anthropic@c": _login("c", timedelta(hours=-9))})
    setup.ended = {"c"}
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    now = datetime.now(UTC)
    assert _look(watch, quota) == "access-a"

    quota.ends = {"a": now + timedelta(days=3)}
    assert _look(watch, quota) == "access-b"

    # Every other account is used up or refused
    quota.ends["b"] = now + timedelta(days=5)
    assert _look(watch, quota) == "access-b"

    watch._rests_until["a"] = now  # its reset has come
    del quota.ends["a"]
    assert _look(watch, quota) == "access-a"


def test_accounts_with_a_5h_window_are_used_before_weekly_ones_and_again_after_their_reset(
    setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b"), "anthropic@c": _login("c")})
    quota.with_session_window = {"a", "c"}
    with postgres_pool.connection() as connection:
        connection.execute("INSERT INTO claude_account_limits VALUES ('b', false, NULL), ('c', true, NULL)")
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    now = datetime.now(UTC)

    quota.ends = {"a": now + timedelta(hours=2)}
    assert _look(watch, quota) == "access-c"
    quota.ends["c"] = now + timedelta(hours=4)
    assert _look(watch, quota) == "access-b"
    assert _look(watch, quota) == "access-b"

    # A restarted backend knows the resets still ahead
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    assert _look(watch, quota) == "access-b"
    assert watch._rests_until.keys() == {"a", "c"}

    watch._rests_until["a"] = now
    del quota.ends["a"]
    assert _look(watch, quota) == "access-a"


def test_a_used_up_account_the_owner_chose_is_kept_for_a_while(setup: Setup, quota: Quota, postgres_pool: ConnectionPool) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    quota.ends = {"a": datetime.now(UTC) + timedelta(days=3)}
    assert _look(watch, quota) == "access-b"

    assert setup.post("switch", account="a") == 204
    assert _look(watch, quota) == "access-a"
    assert _look(watch, quota) == "access-a"

    watch._owners_choice_until = datetime.now(UTC)
    assert _look(watch, quota) == "access-b"


@pytest.mark.parametrize("is_chosen_by_owner", [False, True])
def test_an_account_the_watch_chose_is_left_again_once_it_has_a_name_unless_the_owner_chose(
    setup: Setup, quota: Quota, postgres_pool: ConnectionPool, is_chosen_by_owner: bool
) -> None:
    unnamed = f"{login_sync.UNNAMED} 123456"
    logins = {"anthropic": _login("a"), f"anthropic@{unnamed}": _login("b", timedelta(hours=-9)), "anthropic@c": _login("c")}
    setup.write(**logins)
    now = datetime.now(UTC)
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    watch._rests_until["c"] = now + timedelta(days=1)
    quota.ends = {"a": now + timedelta(days=3)}
    setup.ended = {"b+"}  # Anthropic does not say whose login it is yet
    assert _look(watch, quota) == "access-b+"
    assert _look(watch, quota) == "access-b+"

    setup.ended = set()
    if is_chosen_by_owner:
        assert setup.post("switch", account="a") == 204
    del watch._rests_until["c"]
    quota.ends["b+"] = now + timedelta(days=5)
    assert _look(watch, quota) == ("access-a" if is_chosen_by_owner else "access-c")


def test_an_account_whose_limit_was_reset_early_is_used_again(setup: Setup, quota: Quota, postgres_pool: ConnectionPool) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    now = datetime.now(UTC)
    quota.ends = {"a": now + timedelta(days=3)}
    assert _look(watch, quota) == "access-b"

    assert setup.post("switch", account="a") == 204
    quota.ends = {}
    assert _look(watch, quota) == "access-a"
    assert setup.post("switch", account="b") == 204
    assert _look(watch, quota) == "access-b"

    watch._owners_choice_until = None
    quota.ends = {"b": now + timedelta(days=5)}
    assert _look(watch, quota) == "access-a"


def test_a_stale_report_and_a_limit_of_one_model_switch_nothing(setup: Setup, quota: Quota, postgres_pool: ConnectionPool) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    quota.ends = {"a": datetime.now(UTC) + timedelta(days=3)}
    quota.fetch(refresh=True)
    quota.ends = {}
    anyio.run(anyio.to_thread.run_sync, watch.look)
    assert setup.read()["anthropic"] == "access-a"

    quota.ends = {"a": datetime.now(UTC) + timedelta(days=3)}
    quota.label = "Fable"
    assert _look(watch, quota) == "access-a"


def test_of_two_hosts_only_the_one_whose_turn_it_is_leaves_a_used_up_account(
    hosts: Hosts, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    quota.ends = {"a": datetime.now(UTC) + timedelta(days=3)}
    waiting = claude_accounts.LimitWatch(postgres_pool, login_sync.RenewalTurn())
    acting = claude_accounts.LimitWatch(postgres_pool, _own_turn())

    assert hosts.on("there", _look, waiting, quota) == "access-a"
    assert hosts.on("here", _look, acting, quota) == "access-b"
    assert hosts.meet()["anthropic"] == "access-b"


def test_a_switch_that_failed_is_tried_again_at_the_next_look_and_then_ever_later(
    setup: Setup, quota: Quota, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b", timedelta(hours=-9))})
    quota.ends = {"a": datetime.now(UTC) + timedelta(days=3)}
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    setup.ended = {"b"}
    pauses = []
    for _ in range(8):
        watch._rests_until.pop("b", None)
        assert _look(watch, quota) == "access-a"
        pauses.append(round((watch._rests_until["b"] - datetime.now(UTC)).total_seconds() / 60))
    assert pauses == [1, 2, 4, 8, 16, 32, 60, 60]

    watch._rests_until.pop("b")
    setup.ended = set()
    assert _look(watch, quota) == "access-b+"
    assert not watch._failed_switches


_RealAsyncClient = httpx.AsyncClient
KEY = "sk-ant-api03-" + "x" * 40 + "WXYZ"
OTHER_KEY = "sk-ant-api03-" + "y" * 40 + "1234"
FUTURE = timedelta(days=3)
NO_RELIEF = {"account": None, "key": None, "key_saved_at": None, "until": None}


@pytest.fixture
def key_setup(genai_host_setup: Setup, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch) -> Setup:
    """Without any key at first."""
    for module in ("models", "machines", "tool_server"):
        monkeypatch.setattr(f"backend.routes.{module}.get_postgres_pool", lambda: postgres_pool)
    with postgres_pool.connection() as connection:
        connection.execute("DELETE FROM claude_api_keys")
        connection.execute("DELETE FROM claude_api_spend")
        connection.execute("DELETE FROM claude_limit_look")
        connection.execute("INSERT INTO claude_limit_look DEFAULT VALUES")
    monkeypatch.setattr(claude_accounts, "_LOOKS_APART", timedelta(0))
    monkeypatch.setattr("backend.routes.tool_server.is_production", lambda: True)
    _set_other_host(monkeypatch, None)
    return genai_host_setup


def _set_other_host(monkeypatch: pytest.MonkeyPatch, answer: Callable[[httpx.Request], httpx.Response] | None) -> None:
    """The network's one other host answers so; None: there is none."""

    async def addresses() -> list[str]:
        return [] if answer is None else ["other.host"]

    monkeypatch.setattr(claude_api_keys.machines, "other_host_addresses", addresses)
    if answer is not None:
        monkeypatch.setattr(httpx, "AsyncClient", lambda **_: _RealAsyncClient(transport=httpx.MockTransport(answer)))


def _save(setup: Setup, account: str, key: object = KEY, **changes: object):
    body = {"account": account, "key": key, "monthly_usd": 200, "renewal_day": 27} | changes
    return setup.client.post("/api/claude-api-keys", json=body, headers=OWNER)


def _internal(setup: Setup, path: str, body: object = None):
    return setup.client.post(f"/api/internal/tools/{path}", json=body, headers=AUTHORIZED)


def _relief(setup: Setup, pool: ConnectionPool, watch: claude_accounts.LimitWatch, is_first: bool = True) -> dict:
    """What a refused call is told, while *watch* looks whenever a look is due. *is_first*: no look came before."""
    if is_first:
        with pool.connection() as connection:
            connection.execute(
                "UPDATE claude_limit_look SET looked_at = '-infinity', answered_at = '-infinity', used_up_until = NULL"
            )
    answer = _while_looking(pool, watch, lambda: _internal(setup, "claude-relief"))
    assert answer.status_code == 200, answer.text
    assert answer.headers["Cache-Control"] == "no-store"
    return answer.json()


def _while_looking(pool: ConnectionPool, watch: claude_accounts.LimitWatch, ask: Callable[[], httpx.Response]) -> httpx.Response:
    """The answer to *ask*, while *watch* looks whenever a look is due."""
    done = threading.Event()

    def look_once() -> None:
        while not done.is_set():
            if claude_accounts._is_look_due(pool):
                claude_accounts.look_and_answer(pool, watch)
            done.wait(0.02)

    async def look_in_a_worker() -> None:
        await anyio.to_thread.run_sync(look_once)

    job = threading.Thread(target=anyio.run, args=(look_in_a_worker,))
    job.start()
    try:
        return ask()
    finally:
        done.set()
        job.join()


def test_a_key_is_shown_by_its_ending_only_and_can_be_replaced_and_removed(key_setup: Setup) -> None:
    assert _save(key_setup, "a").status_code == 204
    assert _save(key_setup, "a", OTHER_KEY).status_code == 204
    answer = key_setup.client.get("/api/claude-api-keys", headers=OWNER)
    assert OTHER_KEY not in answer.text
    [credit] = answer.json()
    assert (credit["account"], credit["key_ending"], credit["is_exhausted"]) == ("a", "1234", False)

    def remove() -> int:
        return key_setup.client.post("/api/claude-api-keys/remove", json={"account": "a"}, headers=OWNER).status_code

    assert remove() == 204
    assert key_setup.client.get("/api/claude-api-keys", headers=OWNER).json() == []
    assert remove() == 404


@pytest.mark.parametrize("changes", [{"renewal_day": 32}, {"monthly_usd": "much"}, {"key": [KEY]}])
def test_a_refused_key_is_not_quoted(key_setup: Setup, changes: dict) -> None:
    answer = _save(key_setup, "a", **({"key": KEY} | changes))
    assert answer.status_code == 422
    assert "sk-ant-api03" not in answer.text


def test_only_host_access_reaches_the_keys(key_setup: Setup) -> None:
    stranger = {"Tailscale-User-Login": "guest@example.com"}
    assert key_setup.client.get("/api/claude-api-keys", headers=stranger).status_code == 403
    assert key_setup.client.post("/api/internal/tools/claude-relief", headers=OWNER).status_code == 401


def test_credits_pay_only_once_every_account_is_used_up(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    key_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    _save(key_setup, "a")
    _save(key_setup, "b", OTHER_KEY)
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    nothing = NO_RELIEF
    end = datetime.now(UTC) + FUTURE

    # A refusal of a login that has room, e.g. too many calls at once
    assert _relief(key_setup, postgres_pool, watch) == nothing

    quota.ends = {"a": end}
    assert _relief(key_setup, postgres_pool, watch) == nothing
    assert key_setup.read()["anthropic"] == "access-b"

    quota.ends["b"] = end
    lent = _relief(key_setup, postgres_pool, watch)
    assert (lent["account"], lent["key"]) == ("b", OTHER_KEY)
    assert datetime.fromisoformat(lent["until"]) <= datetime.now(UTC) + timedelta(minutes=2)

    # Refused for lack of credit, so the other account's key
    spent = {"key_saved_at": lent["key_saved_at"]}
    assert _internal(key_setup, "claude-spend", {"account": "b", "usd": 0, "is_refused": True} | spent).status_code == 204
    assert _relief(key_setup, postgres_pool, watch)["key"] == KEY
    assert _internal(key_setup, "claude-spend", {"account": "a", "usd": 200} | spent).status_code == 204
    assert _relief(key_setup, postgres_pool, watch) == nothing

    quota.ends = {}
    assert _relief(key_setup, postgres_pool, watch) == nothing


def test_a_host_that_may_not_switch_lends_no_key_while_a_parked_account_may_have_room(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    key_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    _save(key_setup, "a")
    waiting = claude_accounts.LimitWatch(postgres_pool, login_sync.RenewalTurn())
    now = datetime.now(UTC)
    quota.ends = {"a": now + FUTURE}
    assert _relief(key_setup, postgres_pool, waiting) == NO_RELIEF

    def hear(used_up_until: datetime | None, found_at: datetime) -> None:
        finding = claude_api_keys.Finding(found_at=found_at, used_up_until=used_up_until)
        take_over_keys(postgres_pool, claude_api_keys.Exchange(keys=[], spend=[], finding=finding))

    hear(now + FUTURE, now)
    assert _relief(key_setup, postgres_pool, waiting)["key"] == KEY
    hear(None, now + timedelta(seconds=1))
    hear(now + FUTURE, now)  # an older one changes nothing
    assert _relief(key_setup, postgres_pool, waiting) == NO_RELIEF

    # What the switching host finds is what the others hear
    acting = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    quota.ends["b"] = now + timedelta(days=1)
    assert _relief(key_setup, postgres_pool, acting)["key"] == KEY
    finding = keys_newer_than(postgres_pool, {}).finding
    assert finding is not None
    assert finding.used_up_until == now + timedelta(days=1)


def test_a_call_refused_on_a_host_that_may_not_switch_has_the_other_one_look_at_once(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    _save(key_setup, "a")
    waiting = claude_accounts.LimitWatch(postgres_pool, login_sync.RenewalTurn())
    assert _relief(key_setup, postgres_pool, waiting) == NO_RELIEF
    now = datetime.now(UTC)
    quota.ends = {"a": now + FUTURE}
    asked = []

    def switches(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)

        def deliver() -> None:
            key_setup.write(**{"anthropic": _login("b"), "anthropic@a": _login("a")})

        threading.Timer(0.6, deliver).start()
        return httpx.Response(200, json={"found_at": now.isoformat(), "used_up_until": None})

    _set_other_host(monkeypatch, switches)
    # The call is repeated once only: the other account's login has to be here by then
    assert _relief(key_setup, postgres_pool, waiting) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-b"
    assert asked == ["/api/machines/claude-limit"]

    def finds_all_used_up(_request: httpx.Request) -> httpx.Response:
        found_at = datetime.now(UTC).isoformat()
        return httpx.Response(200, json={"found_at": found_at, "used_up_until": (now + FUTURE).isoformat()})

    quota.ends["b"] = now + FUTURE
    _set_other_host(monkeypatch, finds_all_used_up)
    assert _relief(key_setup, postgres_pool, waiting)["key"] == KEY


def test_only_the_host_that_may_switch_looks_for_another_one(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    key_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    quota.ends = {"a": datetime.now(UTC) + FUTURE}

    def ask(watch: claude_accounts.LimitWatch) -> dict | None:
        return _while_looking(postgres_pool, watch, lambda: key_setup.client.post("/api/machines/claude-limit", headers=OWNER)).json()

    acting = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    found = ask(acting)
    assert found is not None
    assert found["used_up_until"] is None
    assert key_setup.read()["anthropic"] == "access-b"

    waiting = claude_accounts.LimitWatch(postgres_pool, login_sync.RenewalTurn())
    _relief(key_setup, postgres_pool, waiting)
    assert ask(waiting) is None


def test_more_refused_calls_than_threads_leave_room_for_the_look(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    key_setup.write(anthropic=_login("a"))
    _save(key_setup, "a")
    quota.ends = {"a": datetime.now(UTC) + FUTURE}
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    reliefs: list[claude_accounts.Relief] = []

    async def refused() -> None:
        reliefs.append(await claude_accounts.relieve(postgres_pool))

    async def one_worker() -> None:
        async with anyio.create_task_group() as tasks:
            for _ in range(60):
                tasks.start_soon(refused)
            await anyio.sleep(0.3)
            await anyio.to_thread.run_sync(claude_accounts.look_and_answer, postgres_pool, watch)

    anyio.run(one_worker)
    assert len(reliefs) == 60
    assert all(relief.key is not None for relief in reliefs)


def test_waiting_agents_hear_of_credit_only_while_all_is_used_up_and_a_key_has_some(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    def is_available() -> bool:
        return key_setup.client.get("/api/internal/tools/claude-relief", headers=AUTHORIZED).json()["is_available"]

    key_setup.write(anthropic=_login("a"))
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    quota.ends = {"a": datetime.now(UTC) + FUTURE}
    _relief(key_setup, postgres_pool, watch)
    assert not is_available()
    _save(key_setup, "a")
    assert is_available()
    record_spend(postgres_pool, "a", 200)
    assert not is_available()


def test_an_exchange_leaves_out_old_spending_and_writes_nothing_unchanged(key_setup: Setup, postgres_pool: ConnectionPool) -> None:
    _save(key_setup, "a")
    record_spend(postgres_pool, "a", 3)
    with postgres_pool.connection() as connection:
        connection.execute("INSERT INTO claude_api_spend SELECT account, host, day - 100, 5 FROM claude_api_spend")

    def versions() -> list[tuple]:
        with postgres_pool.connection() as connection:
            return connection.execute("SELECT day, xmin::text, usd FROM claude_api_spend ORDER BY day").fetchall()

    before = versions()
    exchanged = keys_newer_than(postgres_pool, {})
    assert [spent.usd for spent in exchanged.spend] == [3]
    take_over_keys(postgres_pool, exchanged)
    assert versions() == before


def test_a_look_from_before_the_limit_answers_no_refused_call(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    key_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})
    _save(key_setup, "b")
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    assert _relief(key_setup, postgres_pool, watch) == NO_RELIEF

    # Both used up: the call may be repeated once only, so the switch to b must not be the answer
    quota.ends = {name: datetime.now(UTC) + FUTURE for name in "ab"}
    assert _relief(key_setup, postgres_pool, watch, is_first=False)["key"] == KEY
    assert key_setup.read()["anthropic"] == "access-b"


def test_all_used_up_stays_known_while_anthropic_does_not_tell_the_quota(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool
) -> None:
    key_setup.write(anthropic=_login("a"))
    _save(key_setup, "a")
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    quota.is_refused = True
    assert _relief(key_setup, postgres_pool, watch) == NO_RELIEF

    quota.is_refused = False
    quota.ends = {"a": datetime.now(UTC) + FUTURE}
    assert _relief(key_setup, postgres_pool, watch)["key"] == KEY
    quota.is_refused = True
    assert _relief(key_setup, postgres_pool, watch)["key"] == KEY

    key_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b")})  # may have room
    assert _relief(key_setup, postgres_pool, watch) == NO_RELIEF


@pytest.fixture
def unreadable_quota(key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool) -> Quota:
    """Accounts a, b and c with a key, of which Pi has used a for long, while Anthropic does not tell the quota."""
    with postgres_pool.connection() as connection:
        connection.execute("DELETE FROM login_changes")
    key_setup.write(**{"anthropic": _login("a"), "anthropic@b": _login("b"), "anthropic@c": _login("c")})
    _save(key_setup, "a")
    quota.is_refused = True
    return quota


def _regular_look(pool: ConnectionPool, watch: claude_accounts.LimitWatch) -> None:
    anyio.run(anyio.to_thread.run_sync, claude_accounts.look_and_answer, pool, watch)


def _finding(pool: ConnectionPool) -> claude_api_keys.Finding | None:
    """What the other hosts are told of all accounts being used up."""
    return keys_newer_than(pool, {}).finding


def test_a_refused_call_moves_pi_on_while_the_quota_cannot_be_read(
    key_setup: Setup, unreadable_quota: Quota, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    finding = _finding(postgres_pool)
    _regular_look(postgres_pool, watch)
    assert key_setup.read()["anthropic"] == "access-a"

    assert _relief(key_setup, postgres_pool, watch) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-b"
    # Refused before the switch, or right after it
    assert _relief(key_setup, postgres_pool, watch, is_first=False) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-b"

    # The account left first still rests when the last one is refused
    monkeypatch.setattr(claude_accounts, "_SWITCH_SETTLES", timedelta(0))
    for _ in range(2):
        assert _relief(key_setup, postgres_pool, watch, is_first=False) == NO_RELIEF
        assert key_setup.read()["anthropic"] == "access-c"
    assert _finding(postgres_pool) == finding

    watch._guessed_rests_until["a"] = datetime.now(UTC)
    assert _relief(key_setup, postgres_pool, watch, is_first=False) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-a"


def test_an_account_left_by_guess_is_tried_before_all_count_as_used_up(
    key_setup: Setup, unreadable_quota: Quota, postgres_pool: ConnectionPool
) -> None:
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    _relief(key_setup, postgres_pool, watch)
    assert key_setup.read()["anthropic"] == "access-b"

    unreadable_quota.is_refused = False
    unreadable_quota.ends = {name: datetime.now(UTC) + FUTURE for name in "bc"}
    assert _relief(key_setup, postgres_pool, watch) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-a"


def test_the_owners_fresh_choice_is_kept_while_the_quota_cannot_be_read(
    key_setup: Setup, unreadable_quota: Quota, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(claude_accounts, "_SWITCH_SETTLES", timedelta(0))
    watch = claude_accounts.LimitWatch(postgres_pool, _own_turn())
    _regular_look(postgres_pool, watch)
    assert key_setup.post("switch", account="c") == 204

    assert _relief(key_setup, postgres_pool, watch, is_first=False) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-c"

    watch._owners_choice_until = datetime.now(UTC)
    assert _relief(key_setup, postgres_pool, watch, is_first=False) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-a"


def test_a_refused_call_moves_nothing_on_a_host_that_may_not_switch(
    key_setup: Setup, unreadable_quota: Quota, postgres_pool: ConnectionPool
) -> None:
    waiting = claude_accounts.LimitWatch(postgres_pool, login_sync.RenewalTurn())
    assert _relief(key_setup, postgres_pool, waiting) == NO_RELIEF
    assert key_setup.read()["anthropic"] == "access-a"


def test_a_key_is_lent_though_the_account_in_use_cannot_be_named(
    key_setup: Setup, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unnamed(*_: object) -> str:
        raise login_sync.ProfileUnavailable

    _save(key_setup, "a")
    monkeypatch.setattr(claude_accounts, "_name_in", unnamed)
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE claude_limit_look SET answered_at = now(), used_up_until = now() + interval '1 day'")
    assert _internal(key_setup, "claude-relief").json()["key"] == KEY


def test_a_refused_key_does_not_use_up_the_one_that_replaced_it(key_setup: Setup, postgres_pool: ConnectionPool) -> None:
    _save(key_setup, "a")
    old = key_to_spend(postgres_pool)
    assert old is not None
    _save(key_setup, "a", OTHER_KEY)
    refused = {"account": "a", "key_saved_at": old.saved_at.isoformat(), "usd": 0, "is_refused": True}
    assert _internal(key_setup, "claude-spend", refused).status_code == 204
    new = key_to_spend(postgres_pool)
    assert new is not None
    assert new.key.get_secret_value() == OTHER_KEY


def test_without_a_watch_a_call_gets_no_key(
    key_setup: Setup, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_setup.write(anthropic=_login("a"))
    _save(key_setup, "a")
    monkeypatch.setattr(claude_accounts, "_RELIEF_WAIT_SECONDS", 0)
    assert _internal(key_setup, "claude-relief").json()["key"] is None


def test_spending_counts_until_the_credit_renews(key_setup: Setup, postgres_pool: ConnectionPool) -> None:
    _save(key_setup, "a", renewal_day=datetime.now(UTC).day)
    record_spend(postgres_pool, "a", 150)
    record_spend(postgres_pool, "a", 60)
    [credit] = credits_of(postgres_pool)
    assert (credit.spent_usd, credit.is_exhausted) == (210, True)
    assert key_to_spend(postgres_pool) is None

    [renewed] = credits_of(postgres_pool, credit.renews_at)
    assert (renewed.spent_usd, renewed.is_exhausted) == (0, False)


@pytest.mark.parametrize(
    ("day", "now", "start", "end"),
    [
        (27, "2026-12-27", "2026-12-27", "2027-01-27"),
        (27, "2027-01-26", "2026-12-27", "2027-01-27"),
        (31, "2027-02-10", "2027-01-31", "2027-02-28"),
        (31, "2027-02-28", "2027-02-28", "2027-03-31"),
    ],
)
def test_the_credit_month(day: int, now: str, start: str, end: str) -> None:
    dates = credit_cycle(day, datetime.fromisoformat(now).replace(tzinfo=UTC))
    assert [date.date().isoformat() for date in dates] == [start, end]


def _ask_for_keys(setup: Setup, held_there: dict) -> httpx.Response:
    return setup.client.post("/api/machines/claude-api-keys", json=held_there, headers=OWNER)


def test_hosts_agree_on_keys_removals_and_spending(key_setup: Setup, postgres_pool: ConnectionPool) -> None:
    _save(key_setup, "a")
    record_spend(postgres_pool, "a", 5)
    there = keys_newer_than(postgres_pool, {})
    there.spend[0] = there.spend[0].model_copy(update={"host": claude_api_keys.UUID(int=1), "usd": 7})
    for _ in range(2):  # taking the same over twice counts once
        take_over_keys(postgres_pool, there)
    assert credits_of(postgres_pool)[0].spent_usd == 12

    before = held(postgres_pool)
    claude_api_keys.remove_key(postgres_pool, "a")
    take_over_keys(postgres_pool, there)
    assert credits_of(postgres_pool) == []  # the older key does not come back
    [removal] = keys_newer_than(postgres_pool, before).keys
    assert removal.api_key is None


def test_a_key_travels_only_to_a_host_that_asks_and_lacks_it(
    key_setup: Setup, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save(key_setup, "a")
    assert _ask_for_keys(key_setup, {}).json()["keys"][0]["api_key"] == KEY
    sent: list[bytes] = []

    def other_host(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json={"keys": [], "spend": []})

    async def once(look: Callable, *_: object, **__: object) -> None:
        await look()

    _set_other_host(monkeypatch, other_host)
    monkeypatch.setattr(claude_api_keys.background, "repeat", once)
    anyio.run(claude_api_keys.sync_forever, postgres_pool)
    [body] = sent
    assert b"sk-ant" not in body
    assert _ask_for_keys(key_setup, json.loads(body)).json()["keys"] == []

    # That it was refused is news about the same key
    claude_api_keys.mark_exhausted(postgres_pool, "a", held(postgres_pool)["a"].changed_at)
    [told] = _ask_for_keys(key_setup, json.loads(body)).json()["keys"]
    assert told["exhausted_at"] is not None


def test_a_malformed_question_is_not_quoted(key_setup: Setup) -> None:
    answer = _ask_for_keys(key_setup, {"a": {"api_key": KEY}})
    assert answer.status_code == 422
    assert KEY not in answer.text


def test_without_a_limit_watch_a_refused_call_waits_for_nothing(key_setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    async def wait_in_vain(_pool: ConnectionPool) -> None:
        raise AssertionError

    monkeypatch.setattr("backend.routes.tool_server.is_production", lambda: False)
    monkeypatch.setattr(claude_accounts, "relieve", wait_in_vain)
    assert _internal(key_setup, "claude-relief").json() == NO_RELIEF


def test_a_broken_machines_file_keeps_no_key_from_a_single_account(
    key_setup: Setup, quota: Quota, postgres_pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken() -> list[str]:
        raise claude_api_keys.machines.MachinesFileInvalid("line 1")

    key_setup.write(anthropic=_login("a"))
    _save(key_setup, "a")
    quota.ends = {"a": datetime.now(UTC) + FUTURE}
    waiting = claude_accounts.LimitWatch(postgres_pool, login_sync.RenewalTurn())
    _relief(key_setup, postgres_pool, waiting)  # notes that this host may not switch
    monkeypatch.setattr(claude_api_keys.machines, "other_host_addresses", broken)
    assert _relief(key_setup, postgres_pool, waiting)["key"] == KEY


def test_a_refused_key_is_tried_again_in_the_next_calendar_month(key_setup: Setup, postgres_pool: ConnectionPool) -> None:
    _save(key_setup, "a")
    with postgres_pool.connection() as connection:
        connection.execute("UPDATE claude_api_keys SET exhausted_at = '2027-01-28T00:00Z'")
    assert credits_of(postgres_pool, datetime(2027, 1, 31, tzinfo=UTC))[0].is_exhausted
    assert not credits_of(postgres_pool, datetime(2027, 2, 1, tzinfo=UTC))[0].is_exhausted
