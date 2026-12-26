"""`UserSettingsStore` keeps only the settings a user changed and drops stored values the schema no longer accepts."""

from concurrent.futures import ThreadPoolExecutor
import time

from psycopg.types.json import Jsonb
import pytest

from lib.storage.user_settings import LaunchModel, UserSettings, UserSettingsStore
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")


def test_an_update_sets_the_named_fields_and_null_resets_one(postgres_pool):
    store = UserSettingsStore(postgres_pool, create_user(postgres_pool))
    store.update(UserSettings(theme="light", launch_model=LaunchModel(harness="claude", model="opus")))

    store.update(UserSettings.model_validate({"theme": None, "neovim": True}))

    assert store.load().model_dump(exclude_none=True) == {"neovim": True, "launch_model": {"harness": "claude", "model": "opus"}}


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
