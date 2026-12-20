"""`UserSettingsStore` keeps only the settings a user changed and drops stored values the schema no longer accepts."""

from psycopg.types.json import Jsonb
import pytest

from lib.user_settings import LaunchModel, UserSettings, UserSettingsStore
from tests.conftest import create_user

pytestmark = pytest.mark.usefixtures("clean_database")


def test_a_new_user_has_no_settings_set(postgres_pool):
    store = UserSettingsStore(postgres_pool, create_user(postgres_pool))

    assert store.load().model_dump(exclude_none=True) == {}


def test_an_update_sets_the_named_fields_and_null_resets_one(postgres_pool):
    store = UserSettingsStore(postgres_pool, create_user(postgres_pool))
    store.update(UserSettings(theme="light", launch_model=LaunchModel(harness="claude", model="opus")))

    store.update(UserSettings.model_validate({"theme": None, "neovim": True}))

    assert store.load().model_dump(exclude_none=True) == {"neovim": True, "launch_model": {"harness": "claude", "model": "opus"}}


def test_a_stored_value_the_schema_rejects_is_dropped_on_read(postgres_pool):
    user_id = create_user(postgres_pool)
    with postgres_pool.connection() as connection:
        stored = Jsonb({"theme": "sepia", "glass": True, "gone": 1})
        connection.execute("UPDATE users SET settings = %s WHERE id = %s", (stored, user_id))

    assert UserSettingsStore(postgres_pool, user_id).load().model_dump(exclude_none=True) == {"glass": True}
