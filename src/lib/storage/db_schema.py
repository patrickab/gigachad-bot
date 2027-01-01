"""Apply checksum-protected PostgreSQL schema steps.

The first file in ``db/schema``, the base, creates the whole schema of a new database.
A database from before the base goes on from it when it has every step the base replaced,
any other is refused unchanged.

Each file in ``db/schema`` is one forward step, applied once and then frozen: the
database records its checksum, so editing an applied file is refused instead of
silently diverging from the live schema. A schema change is therefore always a new
numbered file, never an edit to an old one.

A copy of the database can be brought to the steps of another checkout's folder, which
tells whether it fits them.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

import psycopg

SCHEMA_DIRECTORY = Path(__file__).resolve().parents[3] / "db" / "schema"
LOCK_KEY = "gigachad-schema-steps"
APPLIED_TABLE = "applied_schema_steps"
BASE_STEP = "0057_schema.sql"
# Proves all steps the base replaced: it was the last, and pending steps apply together or not at all.
LAST_REPLACED_STEP = "0057_workspace_review_rulings.sql"
# The last commit that ships the replaced steps.
REPLACED_STEPS_COMMIT = "85e6c5d183"


@dataclass(frozen=True)
class SchemaStep:
    name: str
    checksum: str
    sql: str


class SchemaMisfit(RuntimeError):
    """A database cannot go on with the schema steps of a folder. The message says why."""


def steps(directory: Path) -> list[SchemaStep]:
    """The schema steps in *directory*, in the order they apply."""
    result: list[SchemaStep] = []
    for path in sorted(directory.glob("[0-9][0-9][0-9][0-9]_*.sql")):
        sql = path.read_text()
        result.append(SchemaStep(path.name, hashlib.sha256(sql.encode()).hexdigest(), sql))
    return result


def database_url(explicit_url: str | None = None) -> str:
    """*explicit_url*, else that of the environment. RuntimeError without either."""
    if explicit_url:
        return explicit_url
    try:
        return os.environ["GIGACHAD_DATABASE_URL"]
    except KeyError as exc:
        raise RuntimeError("GIGACHAD_DATABASE_URL is required") from exc


def _table_names(connection: psycopg.Connection) -> set[str]:
    rows = connection.execute("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()").fetchall()
    return {name for (name,) in rows}


def _create_history(connection: psycopg.Connection) -> None:
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {APPLIED_TABLE} (
            name text PRIMARY KEY,
            checksum text NOT NULL,
            applied_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )


def _applied(connection: psycopg.Connection) -> dict[str, str]:
    return dict(connection.execute(f"SELECT name, checksum FROM {APPLIED_TABLE}").fetchall())


def _record(connection: psycopg.Connection, step: SchemaStep) -> None:
    connection.execute(f"INSERT INTO {APPLIED_TABLE} (name, checksum) VALUES (%s, %s)", (step.name, step.checksum))


def _start_from_base(connection: psycopg.Connection, shipped_steps: list[SchemaStep]) -> None:
    """Make the history one that goes on from the base. RuntimeError when the database misses steps the base replaced."""
    is_new = not _table_names(connection)
    _create_history(connection)
    applied = _applied(connection)
    if is_new or BASE_STEP in applied:
        return
    if LAST_REPLACED_STEP not in applied:
        raise RuntimeError(
            f"The database misses schema steps from before {BASE_STEP}, nothing was changed. Run the schema upgrade of"
            f" commit {REPLACED_STEPS_COMMIT} on it once, then start this version:"
            " python -m lib.storage.db_schema upgrade --database-url <url>"
        )
    for step in shipped_steps:
        if step.name == BASE_STEP:
            _record(connection, step)


def upgrade(url: str, directory: Path | None = None) -> list[str]:
    """Apply all pending steps of *directory*, by default the app's own, or none; return their names.

    RuntimeError when an applied one was edited, or the database misses steps the base replaced.
    """
    with psycopg.connect(url) as connection, connection.transaction():
        # Several workers upgrade at once when they start: the lock holds until the commit.
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (LOCK_KEY,))
        shipped_steps = steps(directory or SCHEMA_DIRECTORY)
        _start_from_base(connection, shipped_steps)
        applied = _applied(connection)
        applied_names: list[str] = []
        for step in shipped_steps:
            checksum = applied.get(step.name)
            if checksum is not None:
                if checksum != step.checksum:
                    raise RuntimeError(f"Applied schema step checksum differs: {step.name}")
                continue
            connection.execute(step.sql)
            _record(connection, step)
            applied_names.append(step.name)

        return applied_names


def bring_copy_to_steps(copy_url: str, source_url: str, directory: Path) -> None:
    """Apply the pending steps of *directory* to a copy made of the database *source_url*, which is only read.

    - `SchemaMisfit`, the copy unchanged, when it applied a step that neither *directory* nor the source has as it was
      then, or when a step does not apply
    - `psycopg.OperationalError` when the server fails, which says nothing about the copy
    - A folder without steps fits every copy
    """
    folder_steps = {(step.name, step.checksum) for step in steps(directory)}
    if not folder_steps:
        return
    stray_steps = _recorded_steps(copy_url) - folder_steps - _recorded_steps(source_url)
    if stray_steps:
        names = ", ".join(sorted(name for name, _ in stray_steps))
        raise SchemaMisfit(f"It has schema steps that were changed or taken back since: {names}")
    try:
        upgrade(copy_url, directory)
    except psycopg.OperationalError:
        raise
    except (RuntimeError, psycopg.Error) as exc:
        raise SchemaMisfit(f"A schema step does not apply to it: {exc}") from exc


def _recorded_steps(url: str) -> set[tuple[str, str]]:
    """Name and checksum of every step the database applied."""
    with psycopg.connect(url) as connection:
        has_history = APPLIED_TABLE in _table_names(connection)
        return set(_applied(connection).items()) if has_history else set()
