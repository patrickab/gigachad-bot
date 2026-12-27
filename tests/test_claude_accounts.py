"""The Claude accounts over the real routes: switching swaps the logins, a failed switch changes nothing, the hosts agree."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import math
import random
from typing import TYPE_CHECKING

import anyio
from fastapi.testclient import TestClient
import httpx
import pytest

from backend.identity import HOST_CAPABILITY
from backend.server import app
from lib.machine_sync import claude_accounts, login_sync
from lib.machine_sync.login_sync import holdings, newer_than, take_over
from lib.model_access import genai_host, provider_usage
from tests.support.database import database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

if TYPE_CHECKING:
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
    monkeypatch.setattr(claude_accounts, "_NAME_PAUSE_SECONDS", 0)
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


GENAI_HOST_TOKEN = "genai-host-full-token"


def _post_login(setup: Setup, body: object, token: str = GENAI_HOST_TOKEN) -> httpx.Response:
    headers = {"Authorization": f"Bearer {token}"}
    return setup.client.post("/api/internal/tools/claude-accounts", json=body, headers=headers)


@pytest.fixture
def genai_host_setup(setup: Setup, postgres_pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Setup:
    token_file = tmp_path / "genai-host-token"
    token_file.write_text(GENAI_HOST_TOKEN)
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token_file))
    monkeypatch.setattr("backend.routes.tool_server.get_postgres_pool", lambda: postgres_pool)
    return setup


@pytest.mark.parametrize(
    ("held", "posted", "expected"),
    [
        pytest.param({"anthropic": "a"}, "b", {"anthropic": "access-a", "anthropic@b": "access-b"}, id="parked"),
        pytest.param({}, "b", {"anthropic": "access-b"}, id="used without one"),
        pytest.param({"anthropic": "a"}, "a+", {"anthropic": "access-a+"}, id="used over an older one"),
    ],
)
def test_a_posted_login_is_parked_or_used(genai_host_setup: Setup, held: dict, posted: str, expected: dict) -> None:
    genai_host_setup.write(**{place: _login(name) for place, name in held.items()})
    answer = _post_login(genai_host_setup, {"login": _login(posted)})
    assert answer.status_code == 204, answer.text
    assert genai_host_setup.read() == expected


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
    assert _post_login(genai_host_setup, {"login": _login("a++")}).status_code == 204
    assert genai_host_setup.read() == {"anthropic": "access-b", "anthropic@a": "access-a++"}


def test_a_login_that_cannot_be_named_is_refused(genai_host_setup: Setup) -> None:
    genai_host_setup.write(anthropic=_login("a"))
    genai_host_setup.is_online = False
    assert _post_login(genai_host_setup, {"login": _login("b")}).status_code == 502
    assert genai_host_setup.read() == {"anthropic": "access-a"}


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
        self.cached: dict | None = None

    def fetch(self, refresh: bool) -> dict:
        if refresh or self.cached is None:
            end = self.ends.get(self.setup.read()["anthropic"].removeprefix("access-"))
            limit = {"window": "7d", "usedPercent": 100 if end else 40, "resetsAt": end.isoformat() if end else None}
            self.cached = {"reports": [{"provider": "anthropic", "limits": [limit | ({"label": self.label} if self.label else {})]}]}
        return self.cached


@pytest.fixture
def quota(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> Quota:
    made = Quota(setup)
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
