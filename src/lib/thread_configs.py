"""Each agent thread's configuration record (contract thread-config): its role name and its deviations.

- The only writer of `thread_configs`; a record goes with its thread's ownership row (`lib.thread_owners`), so a
  thread is registered before its record is created
- genai-host resolves a thread from the record (places + role file + deviations) before every turn; the backend never
  resolves itself, it asks genai-host (`lib.engine.resolve`)
- Deviations hold only the keys a thread sets: `{}` follows the resolver's defaults; unknown keys are refused
- Deviations' JSON (stored, sent to genai-host, answered by the routes) is harness-bridge's camelCase: `context_files` is
  `contextFiles`; Python code builds them by field name
- Written at every thread creation (`backend.routes.threads`, `backend.routes.workbench`, `lib.thread_imports`),
  updated by the model route, copied to forks and side questions; read by genai-host through `backend.routes.tool_server`
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from psycopg import errors
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from lib.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.engine import ModelRef

ROLE_NAME_PATTERN = r"^[a-z][a-z0-9-]*$"
RoleName = Annotated[str, StringConstraints(pattern=ROLE_NAME_PATTERN)]


class HiddenItems(BaseModel):
    """What a thread hides of its resolved definition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tools: list[str] | None = None


class Deviations(BaseModel):
    """A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_by_name=True, validate_by_alias=True)

    harness: str | None = None
    model: str | None = None
    thinking: str | None = None
    hide: HiddenItems | None = None
    # Absolute paths of context files added to the places' ones.
    context_files: list[str] | None = Field(default=None, alias="contextFiles")

    @classmethod
    def of_model(cls, model: ModelRef | None) -> Deviations:
        """The deviations pinning an explicitly chosen *model*; None follows the defaults."""
        if model is None:
            return cls()
        if model.thinking is None:
            return cls(harness=model.harness, model=model.model)
        return cls(harness=model.harness, model=model.model, thinking=model.thinking)

    def as_json(self) -> dict[str, JsonValue]:
        """The keys the thread sets, as stored and sent to genai-host."""
        return self.model_dump(exclude_none=True, by_alias=True)


class ThreadConfig(BaseModel):
    """A thread's role (file `roles/<role>.role.md`) and its deviations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: RoleName
    deviations: Deviations


class ThreadConfigs:
    """The configuration record of every thread; callers check thread ownership themselves."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def get(self, thread_id: str) -> ThreadConfig | None:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT role, deviations FROM thread_configs WHERE thread_id = %s", (thread_id,)
            ).fetchone()
        if row is None:
            return None
        role, deviations = row
        return ThreadConfig(role=role, deviations=Deviations.model_validate(deviations))

    def create(self, thread_id: str, config: ThreadConfig) -> bool:
        """Store the thread's record unless it has one, never overwriting; whether it was stored.

        Raises `ThreadNotOwned` when the thread is no registered agent thread.
        """
        try:
            with self._pool.connection() as connection:
                cursor = connection.execute(
                    "INSERT INTO thread_configs (thread_id, role, deviations) VALUES (%s, %s, %s)"
                    " ON CONFLICT (thread_id) DO NOTHING",
                    (thread_id, config.role, Jsonb(config.deviations.as_json())),
                )
        except errors.ForeignKeyViolation as exc:
            raise ThreadNotOwned(thread_id) from exc
        return cursor.rowcount == 1

    def replace_context_file(self, thread_id: str, directory: str, context_file: str | None) -> None:
        """Put *context_file*, if any, in place of the record's context files under *directory*; without a record nothing happens."""
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                "SELECT deviations FROM thread_configs WHERE thread_id = %s FOR UPDATE", (thread_id,)
            ).fetchone()
            if row is None:
                return
            deviations = Deviations.model_validate(row[0])
            kept = [path for path in deviations.context_files or [] if not path.startswith(f"{directory}/")]
            changed = deviations.model_copy(update={"context_files": kept if context_file is None else [*kept, context_file]})
            connection.execute(
                "UPDATE thread_configs SET deviations = %s, updated_at = now() WHERE thread_id = %s",
                (Jsonb(changed.as_json()), thread_id),
            )

    def set_model(self, thread_id: str, model: ModelRef) -> None:
        """Pin the record's model and thinking to *model*, its harness unchanged; a thread without record keeps none."""
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                "SELECT deviations FROM thread_configs WHERE thread_id = %s FOR UPDATE", (thread_id,)
            ).fetchone()
            if row is None:
                return
            deviations = Deviations.model_validate(row[0])
            changed = deviations.model_copy(update={"model": model.model, "thinking": model.thinking})
            connection.execute(
                "UPDATE thread_configs SET deviations = %s, updated_at = now() WHERE thread_id = %s",
                (Jsonb(changed.as_json()), thread_id),
            )
