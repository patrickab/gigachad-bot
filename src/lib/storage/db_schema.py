"""Apply checksum-protected PostgreSQL schema steps.

Each file in ``db/schema`` is one forward step, applied once and then frozen: the
database records its checksum, so editing an applied file is refused instead of
silently diverging from the live schema. A schema change is therefore always a new
numbered file, never an edit to an old one.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

import psycopg

SCHEMA_DIRECTORY = Path(__file__).resolve().parents[3] / "db" / "schema"
LOCK_KEY = "gigachad-schema-steps"
APPLIED_TABLE = "applied_schema_steps"


@dataclass(frozen=True)
class SchemaStep:
    name: str
    checksum: str
    sql: str


def steps() -> list[SchemaStep]:
    """The schema steps shipped with the app, in the order they apply."""
    result: list[SchemaStep] = []
    for path in sorted(SCHEMA_DIRECTORY.glob("[0-9][0-9][0-9][0-9]_*.sql")):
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


def _prepare(connection: psycopg.Connection) -> None:
    # Several workers upgrade at once when they start: the lock holds until the commit.
    connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (LOCK_KEY,))
    # An older dump holds the history under this name: without it every step would run again on filled tables.
    connection.execute(f"ALTER TABLE IF EXISTS schema_migrations RENAME TO {APPLIED_TABLE}")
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


def status(url: str) -> list[tuple[SchemaStep, bool]]:
    """Every shipped step and whether the database has applied it. RuntimeError when an applied one was edited."""
    with psycopg.connect(url) as connection, connection.transaction():
        _prepare(connection)
        applied = _applied(connection)
        result: list[tuple[SchemaStep, bool]] = []
        for step in steps():
            checksum = applied.get(step.name)
            if checksum is not None and checksum != step.checksum:
                raise RuntimeError(f"Applied schema step checksum differs: {step.name}")
            result.append((step, checksum is not None))
        return result


def upgrade(url: str) -> list[str]:
    """Apply all pending steps or none, return their names. RuntimeError when an applied one was edited."""
    with psycopg.connect(url) as connection, connection.transaction():
        _prepare(connection)
        applied = _applied(connection)
        applied_names: list[str] = []
        for step in steps():
            checksum = applied.get(step.name)
            if checksum is not None:
                if checksum != step.checksum:
                    raise RuntimeError(f"Applied schema step checksum differs: {step.name}")
                continue
            connection.execute(step.sql)
            connection.execute(
                f"INSERT INTO {APPLIED_TABLE} (name, checksum) VALUES (%s, %s)",
                (step.name, step.checksum),
            )
            applied_names.append(step.name)

        return applied_names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "upgrade"))
    parser.add_argument("--database-url")
    args = parser.parse_args()
    url = database_url(args.database_url)

    if args.command == "status":
        for step, is_applied in status(url):
            print(f"{'applied' if is_applied else 'pending'} {step.name}")
        return

    for name in upgrade(url):
        print(f"applied {name}")


if __name__ == "__main__":
    main()
