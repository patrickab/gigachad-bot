from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb
import pytest
import yaml

from lib.machine_sync.settings_sync import SettingChange, _apply, receive, take_stock
from lib.model_access.model_provider_store import DEFAULT_MODEL_DEFAULTS, ModelProviderStore
from lib.model_access.prompt_store import PromptStore, seed_prompts
from lib.storage.changes import UserScope, head_cursor, latest_changes
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.user_settings import UserSettings, UserSettingsStore
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")


class Host:
    """A user of the one database stands for each host."""

    def __init__(self, pool, login: str) -> None:
        self.pool = pool
        self.user_id = create_user(pool, login)
        self.documents = PostgresDataStore(UserScope(pool, self.user_id))
        self.settings = UserSettingsStore(pool, self.user_id)
        self.models = ModelProviderStore(self.documents)

    @property
    def prompts(self) -> PromptStore:
        return PromptStore(self.documents)

    def sync_with(self, other: "Host") -> None:
        stock = take_stock(self.pool, self.user_id)
        _apply(self.pool, self.user_id, stock, receive(self.pool, other.user_id, {name: held.change for name, held in stock.items()}))

    def values(self) -> dict:
        return {name: held.change.value for name, held in take_stock(self.pool, self.user_id).items() if held.change.value is not None}


@pytest.fixture
def hosts(postgres_pool) -> tuple[Host, Host]:
    return Host(postgres_pool, "one@example.com"), Host(postgres_pool, "two@example.com")


def test_each_hosts_changes_reach_the_other_whoever_asks(hosts):
    one, two = hosts
    one.settings.update(UserSettings(theme="light", neovim=True))
    two.settings.update(UserSettings(glass=True))
    one.sync_with(two)
    assert one.settings.load().model_dump(exclude_none=True) == {"theme": "light", "neovim": True, "glass": True}
    assert one.values() == two.values()

    two.settings.update(UserSettings(theme="dark"))
    one.sync_with(two)

    assert one.settings.load().theme == "dark"
    assert one.values() == two.values()


def test_a_setting_taken_over_from_another_host_is_told_to_open_pages(hosts):
    one, two = hosts
    one.settings.update(UserSettings(theme="light"))
    two.settings.update(UserSettings(glass=True))
    before = head_cursor(one.pool, one.user_id)

    one.sync_with(two)

    changes = latest_changes(one.pool, one.user_id, before)
    assert [(change["resource_kind"], change["resource_key"]) for change in changes] == [("setting", "glass")]


def test_the_newer_of_two_changes_wins_and_a_reset_is_a_change(hosts):
    one, two = hosts
    one.settings.update(UserSettings(theme="light", glass=True))
    one.sync_with(two)

    one.settings.update(UserSettings(theme="dark"))
    take_stock(one.pool, one.user_id)
    two.settings.update(UserSettings.model_validate({"theme": None}))
    one.sync_with(two)

    assert one.settings.load().model_dump(exclude_none=True) == two.settings.load().model_dump(exclude_none=True) == {"glass": True}


def test_the_defaults_of_a_new_host_never_replace_a_choice(hosts):
    chosen, new = hosts
    seed_prompts(chosen.documents)
    chosen.models.load()
    chosen.models.load_defaults()
    chosen.models.save({"Mine": {"provider_id": "mine", "models": ["a"]}})
    chosen.models.save_defaults({"small_model": "mine/a", "vision_model": "mine/a"})
    chosen.prompts.save("tutor", "my tutor")
    chosen.prompts.delete("feynman")
    chosen.prompts.create("own", "my own")
    seed_prompts(new.documents)
    new.models.load()
    # Written a second time with the same values, which is no change
    new.models.save_defaults(new.models.load_defaults())

    new.sync_with(chosen)

    assert new.values() == chosen.values()
    assert new.models.load() == {"Mine": {"provider_id": "mine", "models": ["a"]}}
    assert new.models.load_defaults()["small_model"] == "mine/a"
    assert new.prompts.get_raw("tutor") == "my tutor"
    assert new.prompts.get_raw("own") == "my own"
    assert new.prompts.get_raw("feynman") is None


def test_a_choice_made_before_the_first_look_loses_to_a_dated_one(hosts):
    synced, upgraded = hosts
    take_stock(synced.pool, synced.user_id)
    synced.settings.update(UserSettings(theme="light"))
    take_stock(synced.pool, synced.user_id)
    upgraded.settings.update(UserSettings(theme="dark", glass=True))

    upgraded.sync_with(synced)

    assert upgraded.values() == synced.values() == {"settings/theme": "light", "settings/glass": True}


def test_a_setting_of_a_newer_version_is_not_removed(hosts):
    one, _ = hosts
    take_stock(one.pool, one.user_id)
    with one.pool.connection() as connection:
        connection.execute(
            "UPDATE users SET settings = %s WHERE id = %s", (Jsonb({"later_feature": 1, "theme": "sepia"}), one.user_id)
        )
        for name in ("settings/later_feature", "settings/theme"):
            connection.execute(
                "INSERT INTO setting_changes (user_id, name, digest, changed_at) VALUES (%s, %s, 'x', now())", (one.user_id, name)
            )

    one.settings.update(UserSettings(glass=True))

    assert take_stock(one.pool, one.user_id).keys() == {"settings/glass"}
    with one.pool.connection() as connection:
        [(stored,)] = connection.execute("SELECT settings FROM users WHERE id = %s", (one.user_id,)).fetchall()
    assert stored == {"later_feature": 1, "theme": "sepia", "glass": True}


def test_a_newer_choice_replaces_a_value_this_version_cannot_read(hosts):
    one, _ = hosts
    now = datetime.now(UTC)
    with one.pool.connection() as connection:
        connection.execute("UPDATE users SET settings = %s WHERE id = %s", (Jsonb({"theme": "sepia"}), one.user_id))
        connection.execute(
            "INSERT INTO setting_changes (user_id, name, digest, changed_at) VALUES (%s, 'settings/theme', 'x', %s)",
            (one.user_id, now),
        )

    receive(one.pool, one.user_id, {"settings/theme": SettingChange(value="dark", changed_at=now - timedelta(minutes=1))})
    assert one.values() == {}
    receive(one.pool, one.user_id, {"settings/theme": SettingChange(value="light", changed_at=now + timedelta(minutes=1))})

    assert one.values() == {"settings/theme": "light"}


def test_a_catalog_that_arrives_while_the_defaults_are_seeded_stays(hosts, monkeypatch):
    one, _ = hosts
    mine = {"Mine": {"provider_id": "mine", "models": ["a"]}}
    load_yaml = one.models._load_yaml

    def arrive_after_the_check(filename, empty):
        monkeypatch.setattr(one.models, "_load_yaml", load_yaml)
        try:
            return load_yaml(filename, empty)
        finally:
            one.models.save(mine)

    monkeypatch.setattr(one.models, "_load_yaml", arrive_after_the_check)

    assert one.models.load() == mine
    assert one.models.load() == mine


def test_model_defaults_of_another_version_are_left_alone_and_shipped_values_are_a_choice(hosts):
    one, two = hosts
    for host in hosts:
        host.models.save_defaults({"small_model": "mine/a", "vision_model": "mine/a"})
    one.sync_with(two)
    later = datetime.now(UTC) + timedelta(minutes=1)
    foreign = yaml.safe_dump({"small_model": "x/b", "vision_model": "x/b", "later_model": "x/b"})
    receive(one.pool, one.user_id, {"model/model-defaults.yaml": SettingChange(value=foreign, changed_at=later)})
    assert one.models.load_defaults()["small_model"] == "mine/a"

    one.models.save_defaults(DEFAULT_MODEL_DEFAULTS)
    one.sync_with(two)

    assert two.models.load_defaults() == DEFAULT_MODEL_DEFAULTS


def test_a_change_wins_over_a_value_dated_ahead_of_this_clock(hosts):
    one, _ = hosts
    ahead = datetime.now(UTC) + timedelta(hours=1)
    receive(one.pool, one.user_id, {"settings/theme": SettingChange(value="light", changed_at=ahead)})

    one.settings.update(UserSettings(theme="dark"))

    assert take_stock(one.pool, one.user_id)["settings/theme"].change.changed_at > ahead


def test_a_stock_taken_before_another_worker_stored_is_not_applied(hosts):
    one, _ = hosts
    one.settings.update(UserSettings(theme="light"))
    stock = take_stock(one.pool, one.user_id)
    now = datetime.now(UTC)
    newest = SettingChange(value="light", changed_at=now + timedelta(minutes=2))
    receive(one.pool, one.user_id, {"settings/theme": newest})

    _apply(one.pool, one.user_id, stock, {"settings/theme": SettingChange(value="dark", changed_at=now + timedelta(minutes=1))})

    assert take_stock(one.pool, one.user_id)["settings/theme"].change == newest


def test_a_look_at_a_half_applied_answer_removes_no_prompt(hosts):
    old, new = hosts
    seed_prompts(old.documents)
    old.prompts.save("tutor", "my tutor")
    first_worker = take_stock(new.pool, new.user_id)
    answer = receive(old.pool, old.user_id, {name: held.change for name, held in first_worker.items()})
    prompts = old.values()
    half = dict(list(answer.items())[: len(answer) // 2])

    _apply(new.pool, new.user_id, first_worker, half)
    second_worker = take_stock(new.pool, new.user_id)
    _apply(new.pool, new.user_id, first_worker, answer)
    receive(old.pool, old.user_id, {name: held.change for name, held in second_worker.items()})
    new.sync_with(old)

    assert len(half) > 1
    assert old.values() == new.values() == prompts


def test_a_removed_prompt_stays_removed(hosts):
    one, two = hosts
    one.prompts.create("own", "text")
    one.sync_with(two)

    two.prompts.delete("own")
    one.sync_with(two)
    one.sync_with(two)

    assert one.prompts.get_raw("own") is two.prompts.get_raw("own") is None


def test_synced_hosts_have_nothing_left_to_tell(hosts):
    one, two = hosts
    seed_prompts(one.documents)
    one.settings.update(UserSettings(theme="light"))
    one.sync_with(two)

    stock = take_stock(one.pool, one.user_id)

    assert receive(two.pool, two.user_id, {name: held.change for name, held in stock.items()}) == {}
    assert {name: held.change for name, held in take_stock(two.pool, two.user_id).items()} == {
        name: held.change for name, held in stock.items()
    }


def test_names_and_values_this_version_does_not_know_are_left_alone(hosts):
    one, _ = hosts
    later = datetime.now(UTC) + timedelta(minutes=1)
    foreign = {"settings/later_feature": 1, "settings/theme": "sepia", "chat/a.json": "x", "prompt/../chat/a.json": "x"}

    receive(one.pool, one.user_id, {name: SettingChange(value=value, changed_at=later) for name, value in foreign.items()})

    assert one.values() == {}


def test_a_change_made_during_an_exchange_is_kept(hosts):
    one, _ = hosts
    one.settings.update(UserSettings(theme="light"))
    one.prompts.create("own", "first")
    stock = take_stock(one.pool, one.user_id)
    one.settings.update(UserSettings(theme="dark"))
    one.prompts.save("own", "second")
    later = datetime.now(UTC) + timedelta(minutes=1)
    incoming = {"settings/theme": None, "prompt/own.md": "theirs"}

    _apply(one.pool, one.user_id, stock, {name: SettingChange(value=value, changed_at=later) for name, value in incoming.items()})

    assert (one.settings.load().theme, one.prompts.get_raw("own")) == ("dark", "second")


def test_the_route_answers_for_the_login_serve_names(postgres_pool, monkeypatch):
    from backend.server import app

    monkeypatch.setattr("backend.identity.get_postgres_pool", lambda: postgres_pool)
    monkeypatch.setattr("backend.routes.config.get_postgres_pool", lambda: postgres_pool)
    monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", "owner@example.com")
    owner = Host(postgres_pool, "owner@example.com")
    client = TestClient(app, base_url="http://localhost")
    change = {"settings/theme": {"value": "light", "changed_at": datetime.now(UTC).isoformat()}}

    answer = client.post("/api/settings/sync", json=change, headers={"Tailscale-User-Login": "owner@example.com"})

    assert (answer.status_code, answer.json()) == (200, {})
    assert owner.settings.load().theme == "light"
