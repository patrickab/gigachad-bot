"""`UserSettingsStore` keeps only the settings a user changed and drops stored values the schema no longer accepts."""

from concurrent.futures import ThreadPoolExecutor
import time

from psycopg.types.json import Jsonb
from pydantic import ValidationError
import pytest

from lib.storage.changes import latest_changes
from lib.storage.user_settings import LaunchModel, UserSettings, UserSettingsStore
from tests.support.database import (  # noqa: F401
    clean_database_fixture,
    create_user,
    create_user_and_device,
    database_url_fixture,
    postgres_pool_fixture,
)

pytestmark = pytest.mark.usefixtures("clean_database")


def test_an_update_sets_the_named_fields_and_null_resets_one(postgres_pool):
    store = UserSettingsStore(postgres_pool, create_user(postgres_pool))
    store.update(UserSettings(theme="light", launch_model=LaunchModel(harness="claude", model="opus")))

    store.update(UserSettings.model_validate({"theme": None, "neovim": True}))

    assert store.load().model_dump(exclude_none=True) == {"neovim": True, "launch_model": {"harness": "claude", "model": "opus"}}


def test_an_update_tells_the_users_devices_which_settings_changed_and_who_changed_them(postgres_pool):
    user_id, device_id = create_user_and_device(postgres_pool)
    store = UserSettingsStore(postgres_pool, user_id, device_id)

    store.update(UserSettings(theme="light", glass=True))
    store.update(UserSettings.model_validate({"theme": None}))

    changes = latest_changes(postgres_pool, user_id, since=0)
    assert [(change["resource_kind"], change["resource_key"], change["operation"], change["device_id"]) for change in changes] == [
        ("setting", "glass", "write", device_id),
        ("setting", "theme", "delete", device_id),
    ]


def wait_until_blocked(pool, connection_count: int) -> None:
    """Return once *connection_count* connections of this database wait for a lock."""
    deadline = time.monotonic() + 10
    blocked = -1
    while blocked != connection_count:
        assert time.monotonic() < deadline, f"{blocked} connections wait for a lock, expected {connection_count}"
        with pool.connection() as connection:
            blocked = connection.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0"
            ).fetchone()[0]


def test_two_devices_changing_different_settings_at_once_keep_both(postgres_pool):
    user_id = create_user(postgres_pool)
    store = UserSettingsStore(postgres_pool, user_id)

    with ThreadPoolExecutor(max_workers=2) as devices:
        # Holding the row brings both updates to the point where each waits for the other's turn.
        with postgres_pool.connection() as connection, connection.transaction():
            connection.execute("SELECT 1 FROM users WHERE id = %s FOR UPDATE", (user_id,))
            updates = [devices.submit(store.update, changes) for changes in (UserSettings(theme="light"), UserSettings(neovim=True))]
            wait_until_blocked(postgres_pool, len(updates))
        for update in updates:
            update.result()

    assert store.load().model_dump(exclude_none=True) == {"theme": "light", "neovim": True}


def test_a_stored_value_the_schema_rejects_is_dropped_on_read(postgres_pool):
    user_id = create_user(postgres_pool)
    with postgres_pool.connection() as connection:
        stored = Jsonb({"theme": "sepia", "glass": True, "gone": 1})
        connection.execute("UPDATE users SET settings = %s WHERE id = %s", (stored, user_id))

    assert UserSettingsStore(postgres_pool, user_id).load().model_dump(exclude_none=True) == {"glass": True}


CUSTOM_THEME = {"hue": 45, "chroma": 55, "tint": 35, "dark": {"low": 0, "high": 45}, "light": {"low": 65, "high": 100}}


def test_a_custom_theme_round_trips_and_null_restores_the_default(postgres_pool):
    store = UserSettingsStore(postgres_pool, create_user(postgres_pool))

    stored = store.update(UserSettings.model_validate({"custom_theme": CUSTOM_THEME}))
    assert stored.model_dump(exclude_none=True) == {"custom_theme": CUSTOM_THEME}
    assert store.update(UserSettings.model_validate({"custom_theme": None})).custom_theme is None


@pytest.mark.parametrize(
    "change",
    [
        {"dark": {"low": 20, "high": 10}},
        {"dark": {"low": 0, "high": 46}},
        {"light": {"low": 64, "high": 100}},
        {"hue": 361},
        {"chroma": -1},
        {"tint": 101},
    ],
)
def test_a_custom_theme_outside_its_ranges_is_rejected(change):
    with pytest.raises(ValidationError):
        UserSettings.model_validate({"custom_theme": {**CUSTOM_THEME, **change}})
