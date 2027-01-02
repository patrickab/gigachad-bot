"""The settings that follow a user to every device. Only what the user changed is stored, the frontend knows the defaults."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lib.storage.changes import UserScope

if TYPE_CHECKING:
    from collections.abc import Iterable
    from uuid import UUID

    from psycopg import Connection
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


class _SurfaceLevels(BaseModel):
    """OKLCH lightness in percent, `low` of the page background and `high` of the most raised surface."""

    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError("low must not exceed high")
        return self


# The ranges leave out the middle grays, on which no text color reads well.
class DarkLevels(_SurfaceLevels):
    low: Annotated[float, Field(ge=0, le=45)]
    high: Annotated[float, Field(ge=0, le=45)]


class LightLevels(_SurfaceLevels):
    low: Annotated[float, Field(ge=65, le=100)]
    high: Annotated[float, Field(ge=65, le=100)]


class CustomTheme(BaseModel):
    """The user's own colors, from which the frontend derives all others."""

    hue: Annotated[float, Field(ge=0, le=360)]
    # Percent from no accent to a vivid one.
    chroma: Annotated[float, Field(ge=0, le=100)]
    # Percent of the accent's hue in the surfaces.
    tint: Annotated[float, Field(ge=0, le=100)]
    dark: DarkLevels
    light: LightLevels


class UserSettings(BaseModel):
    """Every per-user setting; None means unset, the frontend's default applies."""

    model_config = ConfigDict(extra="ignore")

    theme: Literal["dark", "light"] | None = None
    custom_theme: CustomTheme | None = None
    glass: bool | None = None
    animated_background: bool | None = None
    neovim: bool | None = None
    launch_model: LaunchModel | None = None
    # `<provider>/<model>` the user last picked or chatted with: new chats and new Pi threads start on it.
    last_model: str | None = None
    # The model ids the model picker offers per proprietary harness.
    harness_models: dict[str, list[str]] | None = None
    enabled_tools: EnabledTools | None = None
    diff_layout: Literal["unified", "split", "auto"] | None = None
    # What every chat sends along with a question.
    downscale_images: bool | None = None
    search_domain: str | None = None
    search_system_instructions: str | None = None


def _valid_settings(stored: dict[str, Any]) -> dict[str, Any]:
    """The stored settings that fit the schema, as JSON."""
    # One that does not (a renamed choice, a setting of a newer version) must not fail the whole read. It stays stored.
    kept: dict[str, Any] = {}
    for name, value in stored.items():
        if name not in UserSettings.model_fields:
            continue
        try:
            kept[name] = UserSettings.model_validate({name: value}).model_dump(mode="json")[name]
        except ValidationError:
            continue
    return kept


def write_settings(connection: Connection, scope: UserScope, settings: dict[str, Any], changed_names: Iterable[str]) -> None:
    """Replace the user's stored settings in the caller's transaction, which locked them, and tell the user's devices what changed."""
    connection.execute("UPDATE users SET settings = %s WHERE id = %s", (Jsonb(settings), scope.user_id))
    for name in changed_names:
        scope.record(connection, kind="setting", key=name, operation="write" if name in settings else "delete")


class UserSettingsStore:
    def __init__(self, pool: ConnectionPool, user_id: UUID, device_id: UUID | None = None) -> None:
        self._scope = UserScope(pool, user_id, device_id)

    def load(self) -> UserSettings:
        with self._scope.connection() as connection:
            row = connection.execute("SELECT settings FROM users WHERE id = %s", (self._scope.user_id,)).fetchone()
        return UserSettings.model_validate(_valid_settings(row[0] if row else {}))

    def update(self, changes: UserSettings) -> UserSettings:
        """Store the fields set in *changes*, None resetting one to its default. Returns the result."""
        patch = changes.model_dump(mode="json", exclude_unset=True)
        with self._scope.connection() as connection, connection.transaction():
            row = connection.execute("SELECT settings FROM users WHERE id = %s FOR UPDATE", (self._scope.user_id,)).fetchone()
            merged = {**(row[0] if row else {}), **patch}
            stored = {name: value for name, value in merged.items() if value is not None}
            write_settings(connection, self._scope, stored, patch)
        return UserSettings.model_validate(_valid_settings(stored))
