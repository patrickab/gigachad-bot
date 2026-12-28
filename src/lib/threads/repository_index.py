"""The folders where agent sessions may start: those found under the home folder and those added by hand, stored by name."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

REPOSITORIES_ROOT = Path.home() / "git"
HOME = Path.home()
DEV_ROOT = HOME / "dev"
SCAN_DEPTH = 4
SCAN_SKIP = frozenset({"node_modules", ".cache", ".local", ".cargo", ".rustup", ".npm", ".venv", "venv", ".git", "__pycache__"})


@dataclass(frozen=True)
class Repository:
    name: str
    path: str


def _is_folder(directory: Path) -> bool:
    return directory.is_dir() and not directory.name.startswith(".") and not directory.is_symlink()


def _git_repositories(directory: Path, depth: int) -> list[Path]:
    """The Git checkouts up to *depth* levels below *directory*, without those inside another checkout."""
    try:
        children = sorted(directory.iterdir(), key=lambda child: child.name.lower())
    except OSError:
        return []
    found: list[Path] = []
    for child in children:
        if child.name in SCAN_SKIP or child.is_symlink() or not child.is_dir():
            continue
        if (child / ".git").exists():
            found.append(child)
        elif depth > 1:
            found.extend(_git_repositories(child, depth - 1))
    return found


def repository_name(folder: Path) -> str:
    """The folder's own name directly under `~/git` or `~/dev`, else its path from `~`, outside of it the absolute path."""
    if folder.parent in (REPOSITORIES_ROOT, REPOSITORIES_ROOT.resolve(), DEV_ROOT, DEV_ROOT.resolve()):
        return folder.name
    return str(folder.relative_to(HOME)) if folder.is_relative_to(HOME) else str(folder)


def scan_repositories() -> list[Repository]:
    """Every folder directly under `~/git` and `~/dev` and every Git checkout within `SCAN_DEPTH` levels of `~`.

    Takes seconds on a full home folder.
    """
    paths: dict[str, Path] = {}
    for parent in (REPOSITORIES_ROOT, DEV_ROOT):
        if parent.is_dir():
            for child in sorted(parent.iterdir(), key=lambda child: child.name.lower()):
                if _is_folder(child):
                    paths.setdefault(repository_name(child), child)
    for checkout in _git_repositories(HOME, SCAN_DEPTH):
        if checkout.parent not in (REPOSITORIES_ROOT, DEV_ROOT):
            paths.setdefault(repository_name(checkout), checkout)
    return [Repository(name=name, path=str(path)) for name, path in paths.items()]


class RepositoryStore(Protocol):
    def load(self) -> list[Repository]:
        """Stored repositories in scan order."""

    def replace(self, repositories: list[Repository]) -> tuple[int, int]:
        """Store exactly *repositories* and return how many were added and removed."""

    def add(self, repository: Repository) -> None:
        """Store *repository* after the others, replacing one of the same name."""


class PostgresRepositoryStore:
    """The stored repositories, the same for every user."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def load(self) -> list[Repository]:
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT name, path FROM repositories ORDER BY position").fetchall()
        return [Repository(name=name, path=path) for name, path in rows]

    def replace(self, repositories: list[Repository]) -> tuple[int, int]:
        names = [repository.name for repository in repositories]
        with self._pool.connection() as connection, connection.transaction():
            removed = connection.execute("DELETE FROM repositories WHERE NOT (name = ANY(%s::text[]))", (names,)).rowcount
            added = 0
            for position, repository in enumerate(repositories):
                (inserted,) = connection.execute(
                    """
                    INSERT INTO repositories (name, path, position) VALUES (%s, %s, %s)
                    ON CONFLICT (name) DO UPDATE SET path = excluded.path, position = excluded.position
                    RETURNING xmax = 0
                    """,
                    (repository.name, repository.path, position),
                ).fetchone()
                added += inserted
        return added, removed

    def add(self, repository: Repository) -> None:
        with self._pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO repositories (name, path, position)
                VALUES (%s, %s, (SELECT coalesce(max(position) + 1, 0) FROM repositories))
                ON CONFLICT (name) DO UPDATE SET path = excluded.path
                """,
                (repository.name, repository.path),
            )


_store: RepositoryStore | None = None
_sweeping = threading.Lock()


def use(store: RepositoryStore | None) -> None:
    """Read and write *store* from now on, None for the database."""
    global _store
    _store = store


def _current() -> RepositoryStore:
    if _store is None:
        from lib.storage.postgres_pool import get_postgres_pool

        use(PostgresRepositoryStore(get_postgres_pool()))
    assert _store is not None
    return _store


def sweep() -> list[Repository]:
    """Scan the disk, store what it holds now and return it. Folders added by hand stay while they exist."""
    with _sweeping:
        found = scan_repositories()
        names = {repository.name for repository in found}
        kept = [r for r in _current().load() if r.name not in names and Path(r.path).is_dir()]
        found += kept
        added, removed = _current().replace(found)
    if added or removed:
        log.info("Repositories: %d added, %d removed, %d stored", added, removed, len(found))
    return found


def sweep_quietly() -> None:
    """`sweep`, a failure only logged."""
    try:
        sweep()
    except Exception:
        log.exception("Repository sweep failed, keeping the stored list")


def list_repositories() -> list[Repository]:
    """The stored repositories, after a sweep when there are none."""
    return _current().load() or sweep()


def resolve(name: str) -> Path | None:
    """The folder of the repository *name*, None when there is none; an unknown name sweeps first.

    An absolute path of any existing folder is a name too and is stored on first use.
    """
    if Path(name).is_absolute():
        folder = Path(name)
        if not folder.is_dir():
            return None
        if not any(Path(repository.path) == folder for repository in _current().load()):
            add(folder)
        return folder
    for repositories in (_current().load, sweep):
        folder = next((Path(repository.path) for repository in repositories() if repository.name == name), None)
        if folder is not None and folder.is_dir():
            return folder
    return None


def add(folder: Path) -> None:
    _current().add(Repository(name=repository_name(folder), path=str(folder)))
