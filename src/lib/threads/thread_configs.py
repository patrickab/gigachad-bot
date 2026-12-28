"""Each agent thread's configuration record: its role, its agent and where it deviates from the defaults of its place.

What a record leaves out follows those defaults, which genai-host resolves anew before every turn. The role and the agent
stay as the thread was started with them.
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
    # Absolute paths, added to the context files of the places.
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
    """An agent in one version; None stands for whatever version is current."""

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
    """The configuration record of every thread; callers check ownership."""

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
        """The role and agent of each thread that has a record."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT thread_id, role, agent FROM thread_configs WHERE thread_id = ANY(%s)", (list(thread_ids),)
            ).fetchall()
        return {thread_id: ThreadIdentity(role=role, agent=agent) for thread_id, role, agent in rows}

    def create(self, thread_id: str, config: ThreadConfig) -> bool:
        """Store the thread's record unless it has one; whether it was stored. `ThreadNotOwned` for an unregistered thread."""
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
        """Put *context_file*, if any, in place of the record's context files under *directory*; without a record do nothing."""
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
        """Pin the record's model and thinking, not its harness; without a record do nothing."""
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
