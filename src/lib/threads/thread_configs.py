"""Each agent thread's configuration record (contract thread-config): its role name, its deviations and its agent.

- The only writer of `thread_configs`; a record goes with its thread's ownership row (`lib.threads.thread_owners`), so a
  thread is registered before its record is created
- genai-host resolves a thread from the record (places + role file + deviations) before every turn; the backend never
  resolves itself, it asks genai-host (`lib.threads.engine.resolve`)
- Deviations hold only the keys a thread sets: `{}` follows the resolver's defaults; unknown keys are refused
- Deviations' JSON (stored, sent to genai-host, answered by the routes) is harness-bridge's camelCase: `context_files` is
  `contextFiles`; Python code builds them by field name
- The agent (contract thread-agents) is chosen on top of the role and fixed at the thread's start: no write changes it later
- Written at every thread creation and copied to forks and side questions (`lib.threads.user_threads`), updated by the model
  route; read by genai-host through `backend.routes.tool_server`
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from psycopg import errors
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from lib.threads.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

    from lib.threads.engine import ModelRef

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


class AgentRef(BaseModel):
    """harness-bridge's `AgentRef`; `version` None: read live, or, to start with, whatever is current."""

    model_config = ConfigDict(frozen=True)

    id: str
    version: str | None = None

    def ref_json(self) -> dict[str, JsonValue]:
        """The reference alone, as sent to genai-host."""
        return {"id": self.id, "version": self.version}


class ThreadAgent(AgentRef, json_schema_serialization_defaults_required=True):
    """The agent of a thread; `name` as it was at the thread's start."""

    name: str


class ThreadIdentity(BaseModel):
    """What a thread's summary shows of its record: its role and its agent, None for the role alone."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: RoleName
    agent: ThreadAgent | None = None


class ThreadConfig(ThreadIdentity):
    """A thread's role (file `roles/<role>.role.md`), its agent and its deviations."""

    deviations: Deviations


class ThreadConfigs:
    """The configuration record of every thread; callers check thread ownership themselves."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def get(self, thread_id: str) -> ThreadConfig | None:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT role, deviations, agent FROM thread_configs WHERE thread_id = %s", (thread_id,)
            ).fetchone()
        if row is None:
            return None
        role, deviations, agent = row
        return ThreadConfig(role=role, deviations=Deviations.model_validate(deviations), agent=agent)

    def identities_of(self, thread_ids: Iterable[str]) -> dict[str, ThreadIdentity]:
        """The role and agent of each of the threads that has a record."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT thread_id, role, agent FROM thread_configs WHERE thread_id = ANY(%s)", (list(thread_ids),)
            ).fetchall()
        return {thread_id: ThreadIdentity(role=role, agent=agent) for thread_id, role, agent in rows}

    def create(self, thread_id: str, config: ThreadConfig) -> bool:
        """Store the thread's record unless it has one, never overwriting; whether it was stored.

        Raises `ThreadNotOwned` when the thread is no registered agent thread.
        """
        agent = None if config.agent is None else Jsonb(config.agent.model_dump())
        try:
            with self._pool.connection() as connection:
                cursor = connection.execute(
                    "INSERT INTO thread_configs (thread_id, role, deviations, agent) VALUES (%s, %s, %s, %s)"
                    " ON CONFLICT (thread_id) DO NOTHING",
                    (thread_id, config.role, Jsonb(config.deviations.as_json()), agent),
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
