"""One-time move of every old Pi and OMP session into a t3 engine thread, with the session's own timestamps.

    .venv/bin/python scripts/import_all_sessions.py --login <login> dedupe [--apply]
    .venv/bin/python scripts/import_all_sessions.py --login <login> import [--apply]
    .venv/bin/python scripts/import_all_sessions.py --login <login> factory [--limit N] [--apply]
    systemctl --user stop gigachad-bot-t3-engine.service
    .venv/bin/python scripts/import_all_sessions.py --login <login> set-times [--apply]
    systemctl --user start gigachad-bot-t3-engine.service

Run it with the backend's environment (`GIGACHAD_DATABASE_URL`, `PGPASSWORD`, `GIGACHAD_PI_HOST_URL`). Without `--apply`
every step only prints what it would do. Every step is safe to rerun. Delete this script once every machine ran it.

- `dedupe` (engine running): deletes the threads that are imports of an engine thread's own session file while that
  thread still lives and the import was never continued. The original thread holds the same history and more.
- `import` (engine running): imports every interactive session file (`lib.pi_session_files.INTERACTIVE_SESSION_ROOTS`)
  that has no import record and is no engine thread's own file, oldest first; one under `sessions-archive` is archived.
- `factory` (engine running): imports every factory agent session not imported yet, oldest first, and hides it from
  thread lists (`thread_factory_sessions`). Role and caller come from the factory's registry
  (`~/.pi/agent/factory/agents/*.jsonl`); session files under `~/.pi/agent/factory*` it does not name get a role from
  their path. `--limit N` imports only the oldest N.
- `set-times` (engine stopped): the engine stamps an import with the time of import. Sets each never-continued
  import's created and updated time to its original file's header time and modification time, in the engine's
  projection (`orchestration_v2_projection_threads`, the source of truth once the event log is compacted). Copies
  the database to `<db>.before-set-times` first.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import sys
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from psycopg_pool import ConnectionPool  # noqa: E402

from lib import engine, pi_session_files  # noqa: E402
from lib.db_schema import database_url  # noqa: E402
from lib.thread_imports import ThreadImports, import_session_file  # noqa: E402
from lib.thread_owners import ThreadOwners  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator
    from uuid import UUID

ENGINE_DB = Path.home() / ".local/state/gigachad-bot/t3/userdata/statev2.sqlite"
FACTORY_REGISTRY = Path.home() / ".pi/agent/factory/agents"
ENGINE_PORT = int(os.environ.get("GIGACHAD_T3_PORT", "8310"))


def _engine_db(path: Path, *, writable: bool = False) -> sqlite3.Connection:
    mode = "rw" if writable else "ro"
    return sqlite3.connect(f"file:{path}?mode={mode}", uri=True)


def engine_owned_files(db: Path) -> dict[Path, str]:
    """Each session file an engine thread runs on, resolved, with the thread's id."""
    with _engine_db(db) as connection:
        rows = connection.execute("SELECT thread_id, payload_json FROM orchestration_v2_projection_provider_threads").fetchall()
    owned = {}
    for thread_id, payload in rows:
        native_id = (json.loads(payload).get("nativeThreadRef") or {}).get("nativeId")
        if thread_id and native_id:
            owned[Path(native_id).resolve()] = thread_id
    return owned


def live_and_continued(db: Path) -> tuple[set[str], set[str]]:
    """The engine's undeleted threads, and the threads with at least one run (continued in the engine)."""
    with _engine_db(db) as connection:
        live_rows = connection.execute("SELECT thread_id FROM orchestration_v2_projection_threads WHERE deleted_at IS NULL")
        live = {row[0] for row in live_rows}
        continued = {row[0] for row in connection.execute("SELECT DISTINCT thread_id FROM orchestration_v2_projection_runs")}
    return live, continued


def recorded_imports(pool: ConnectionPool[Any], user_id: UUID) -> list[tuple[str, Path, bool]]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT i.thread_id, i.path, i.continuable FROM imported_threads i JOIN agent_threads a USING (thread_id)"
            " WHERE a.user_id = %s",
            (user_id,),
        ).fetchall()
    return [(thread_id, Path(path), continuable) for thread_id, path, continuable in rows]


async def dedupe(pool: ConnectionPool[Any], owners: ThreadOwners, user_id: UUID, db: Path, *, apply: bool) -> None:
    owned = engine_owned_files(db)
    live, continued = live_and_continued(db)
    duplicates = []
    for thread_id, path, continuable in recorded_imports(pool, user_id):
        source = owned.get(path.resolve())
        if continuable and source in live and thread_id != source and thread_id not in continued:
            duplicates.append((thread_id, source, path))
    for thread_id, source, path in duplicates:
        print(f"delete {thread_id} (copy of {source}: {path})")
        if apply:
            await engine.delete_thread(thread_id)
            owners.forget(thread_id)
    print(f"{len(duplicates)} duplicate imports{'' if apply else ' (dry run)'}")


async def import_all(pool: ConnectionPool[Any], owners: ThreadOwners, user_id: UUID, db: Path, *, apply: bool) -> None:
    imports = ThreadImports(pool)
    recorded = {path.resolve() for _, path, _ in recorded_imports(pool, user_id)} | {p.resolve() for p in imports.recorded_paths()}
    owned = engine_owned_files(db)
    listings = pi_session_files.list_sessions(pi_session_files.INTERACTIVE_SESSION_ROOTS)
    todo = sorted(
        (listing for listing in listings if listing.path.resolve() not in recorded and listing.path.resolve() not in owned),
        key=lambda listing: listing.updated_at,
    )
    failed = 0
    for listing in todo:
        print(f"import {listing.path}{' (archived)' if listing.is_archived else ''}")
        if not apply:
            continue
        try:
            imported = await import_session_file(listing.path, owners, imports, is_read_only_when_refused=True)
            if listing.is_archived and imported.continuable:
                await engine.set_archived(imported.thread_id, True)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the migration
            failed += 1
            print(f"  ! {type(exc).__name__}: {exc}")
    print(f"{len(todo)} files, {failed} failed{'' if apply else ' (dry run)'}")


def factory_sessions(registry: Path) -> dict[Path, dict[str, Any]]:
    """Each existing factory session file with its latest registry record (role, caller)."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for registry_file in sorted(registry.glob("*.jsonl")):
        for line in registry_file.read_text(errors="replace").splitlines():
            try:
                record = json.loads(line)
                key = (record["session"]["dir"], record["session"]["id"])
            except (ValueError, KeyError, TypeError):
                continue
            if key not in latest or record.get("at", "") >= latest[key].get("at", ""):
                latest[key] = record
    found = {}
    for (directory, session_id), record in latest.items():
        matches = sorted(Path(directory).glob(f"*_{session_id}.jsonl"))
        if matches:
            found[matches[-1]] = record
    for root in factory_roots():
        for path in sorted(root.rglob("*.jsonl")):
            if path not in found and registry not in path.parents and _is_session_file(path):
                found[path] = {"role": _role_from_path(path)}
    return found


def factory_roots() -> list[Path]:
    """The factory's state folders, with renamed old ones (`factory-old-*`), whose sessions may predate the registry."""
    agent_dir = Path.home() / ".pi/agent"
    return [path for path in [agent_dir / "factory", *sorted(agent_dir.glob("factory-old*"))] if path.is_dir()]


def _is_session_file(path: Path) -> bool:
    try:
        with path.open(errors="replace") as handle:
            return json.loads(handle.readline()).get("type") == "session"
    except (OSError, ValueError, AttributeError):
        return False


def _role_from_path(path: Path) -> str:
    parts = [part for part in path.parts if part]
    if any(part == "scouts" for part in parts):
        return "scout"
    if any(part.endswith("reviews") for part in parts):
        return "reviewer"
    if any(part == "orchestrator" for part in parts):
        return "orchestrator"
    return ""


async def import_factory(owners: ThreadOwners, imports: ThreadImports, *, limit: int | None, apply: bool) -> None:
    done = owners.factory_session_files()
    todo = sorted(
        ((path, record) for path, record in factory_sessions(FACTORY_REGISTRY).items() if str(path) not in done),
        key=lambda item: item[0].stat().st_mtime,
    )[:limit]
    failed = 0
    for path, record in todo:
        caller = record.get("caller") or {}
        print(f"import {record.get('role')} {path}")
        if not apply:
            continue
        try:
            with _existing_cwd(path):
                imported = await import_session_file(path, owners, imports, is_read_only_when_refused=True)
            owners.mark_factory_session(
                imported.thread_id, str(path), record.get("role") or "", caller.get("kind") or "", caller.get("id") or ""
            )
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the migration
            failed += 1
            print(f"  ! {type(exc).__name__}: {exc}")
    print(f"{len(todo)} files, {failed} failed{'' if apply else ' (dry run)'}")


@contextmanager
def _existing_cwd(session_file: Path) -> Iterator[None]:
    """The engine refuses a session whose working directory is gone, as with every deleted factory worktree."""
    header = pi_session_files.read_session_header(session_file)
    # Factory wave sessions run in a `<id>.cwd` symlink to their worktree, so a dead link means a missing target.
    cwd = Path(header.cwd).resolve() if header and header.cwd else None
    if cwd is None or cwd.exists():
        yield
        return
    first_created = next(p for p in [cwd, *cwd.parents] if p.parent.exists())
    cwd.mkdir(parents=True)
    try:
        yield
    finally:
        shutil.rmtree(first_created, ignore_errors=True)


def _engine_time(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _is_engine_running() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", ENGINE_PORT), timeout=1):
            return True
    except OSError:
        return False


def set_times(pool: ConnectionPool[Any], user_id: UUID, db: Path, *, apply: bool) -> None:
    if apply and _is_engine_running():
        raise SystemExit(f"the t3 engine still answers on port {ENGINE_PORT}: stop it first")
    _, continued = live_and_continued(db)
    changes = []
    for thread_id, path, continuable in recorded_imports(pool, user_id):
        if not continuable or thread_id in continued or not path.exists():
            continue
        header = pi_session_files.read_session_header(path)
        if header is None:
            continue
        created = _engine_time(datetime.fromisoformat(header.timestamp.replace("Z", "+00:00")))
        updated = _engine_time(datetime.fromtimestamp(path.stat().st_mtime, UTC))
        changes.append((thread_id, created, updated))
    for thread_id, created, updated in changes:
        print(f"{thread_id}: created {created}, updated {updated}")
    if apply and changes:
        shutil.copy2(db, db.with_name(db.name + ".before-set-times"))
        with _engine_db(db, writable=True) as connection:
            connection.executemany(
                "UPDATE orchestration_v2_projection_threads SET created_at = ?, updated_at = ?,"
                " payload_json = json_set(payload_json, '$.createdAt', ?, '$.updatedAt', ?) WHERE thread_id = ?",
                [(created, updated, created, updated, thread_id) for thread_id, created, updated in changes],
            )
    print(f"{len(changes)} threads{'' if apply else ' (dry run)'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["dedupe", "import", "factory", "set-times"])
    parser.add_argument("--limit", type=int, help="factory: import only the oldest N sessions")
    parser.add_argument("--login", required=True, help="the login (users.tailscale_login) that owns the threads")
    parser.add_argument("--apply", action="store_true", help="change things; without it only print the plan")
    parser.add_argument("--engine-db", type=Path, default=ENGINE_DB)
    parser.add_argument("--database-url")
    args = parser.parse_args()
    with ConnectionPool(database_url(args.database_url), min_size=1, max_size=2) as pool:
        with pool.connection() as connection:
            row = connection.execute("SELECT id FROM users WHERE tailscale_login = %s", (args.login,)).fetchone()
        if row is None:
            raise SystemExit(f"no login {args.login!r} in the database")
        user_id = row[0]
        owners = ThreadOwners(pool, user_id)
        if args.step == "dedupe":
            asyncio.run(dedupe(pool, owners, user_id, args.engine_db, apply=args.apply))
        elif args.step == "import":
            asyncio.run(import_all(pool, owners, user_id, args.engine_db, apply=args.apply))
        elif args.step == "factory":
            asyncio.run(import_factory(owners, ThreadImports(pool), limit=args.limit, apply=args.apply))
        else:
            set_times(pool, user_id, args.engine_db, apply=args.apply)


if __name__ == "__main__":
    main()
