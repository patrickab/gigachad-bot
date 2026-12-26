"""Per-user settings: what follows a user to every device, kept in the `users.settings` jsonb column.

- Consumes PostgreSQL (`db/schema/0027_user_settings.sql`); provides `UserSettings` (the schema) and `UserSettingsStore`
- Stores only what the user changed: an unset setting is absent and the frontend applies its default
  (`src/frontend/lib/settings/userSettings.ts`), so defaults live in one place
- A stored value that does not fit the schema (a renamed choice, a setting of another version) is left out on read instead of
  failing the whole read. It stays stored: after a rollback the newer version finds it again
- Per-device settings (widths, open folders, zoom) never reach the server: `src/frontend/lib/settings/deviceSettings.ts`
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, ValidationError

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg_pool import ConnectionPool


class LaunchModel(BaseModel):
    """The harness and model a new thread starts on, when it is not Pi."""

    harness: str
    model: str
    thinking: str | None = None


class EnabledTools(BaseModel):
    """The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts on."""

    enabled: list[str]
    known: list[str]


class UserSettings(BaseModel):
    """Every per-user setting; None means unset, the frontend's default applies."""

    model_config = ConfigDict(extra="ignore")

    theme: Literal["dark", "light"] | None = None
    glass: bool | None = None
    animated_background: bool | None = None
    neovim: bool | None = None
    launch_model: LaunchModel | None = None
    # The model selector `<provider>/<model>` the user most recently picked or chatted with: new chats, new Pi threads,
    # the sandbox starts on it
    last_model: str | None = None
    # Model ids kept per proprietary harness in the model picker
    harness_models: dict[str, list[str]] | None = None
    enabled_tools: EnabledTools | None = None
    diff_layout: Literal["unified", "split", "auto"] | None = None
    plan_tree_view: Literal["figures", "timeline"] | None = None
    factory_panel_tab: Literal["plans", "analytics", "docs"] | None = None


def _valid_settings(stored: dict[str, Any]) -> dict[str, Any]:
    """The stored settings that still fit the schema, as JSON."""
    kept: dict[str, Any] = {}
    for name, value in stored.items():
        if name not in UserSettings.model_fields:
            continue
        try:
            kept[name] = UserSettings.model_validate({name: value}).model_dump(mode="json")[name]
        except ValidationError:
            continue
    return kept


class UserSettingsStore:
    """One user's settings."""

    def __init__(self, pool: ConnectionPool, user_id: UUID) -> None:
        self._pool = pool
        self._user_id = user_id

    def load(self) -> UserSettings:
        with self._pool.connection() as connection:
            row = connection.execute("SELECT settings FROM users WHERE id = %s", (self._user_id,)).fetchone()
        return UserSettings.model_validate(_valid_settings(row[0] if row else {}))

    def update(self, changes: UserSettings) -> UserSettings:
        """Apply the fields set in `changes`: a value stores it, null resets it to the default. Returns the result."""
        patch = changes.model_dump(mode="json", exclude_unset=True)
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute("SELECT settings FROM users WHERE id = %s FOR UPDATE", (self._user_id,)).fetchone()
            merged = {**(row[0] if row else {}), **patch}
            stored = {name: value for name, value in merged.items() if value is not None}
            connection.execute("UPDATE users SET settings = %s WHERE id = %s", (Jsonb(stored), self._user_id))
        return UserSettings.model_validate(_valid_settings(stored))
