"""Changes to a project's architecture: validates them, saves the outcome and tries again when another edit came first."""

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any

from lib.content import c4_service
from lib.content.architecture_workspace import ArchitectureError, ArchitectureNotFound, ArchitectureStore, Snapshot
from lib.content.c4_service import ApplyResult, C4Error
from lib.content.project_store import ProjectStore
from lib.storage.data_store import StorageConflictError

_COMMIT_ATTEMPTS = 3


@dataclass(frozen=True)
class Change:
    """What to change in the sources: first *edit* rewrites their texts, then *ops* apply."""

    ops: list[dict[str, Any]]
    # The source that new top-level elements go into.
    file: str | None = None
    edit: Callable[[dict[str, str]], dict[str, str]] | None = None
    # Refuse the change on any parse error, not only on one that *ops* introduce.
    strict: bool = False
    # Remove what still names an element that *edit* removed: connections, view entries, views and `extend` blocks.
    prune: bool = False


def require_project(projects: ProjectStore, slug: str) -> None:
    try:
        projects.require(slug)
    except FileNotFoundError as exc:
        raise ArchitectureNotFound(str(exc)) from exc


def _refusal(error: C4Error, deleted: Iterable[str]) -> str:
    """The message for a change refused because of *error*; for a dangling reference it says which line uses what."""
    where = f"{error.file}:{error.line + 1}"
    # LikeC4 reports a dangling reference as "Could not resolve reference to ... named 'x'".
    named = re.search(r"Could not resolve reference to .* named '([^']+)'", error.message)
    if deleted := sorted(deleted):
        use = f"still refers to '{named[1]}'" if named else f"still needs it ({error.message})"
        return f"Cannot delete {', '.join(deleted)}: {where} {use}. Remove that reference first."
    if named:
        return f"Cannot save: {where} refers to '{named[1]}', which does not exist. Fix or remove that reference first."
    return f"{where}: {error.message}"


def _typed_line(typed: str, pruned: str, line: int) -> int:
    """The line of *typed* that is now *line* of *pruned* (both zero-based)."""
    lines = SequenceMatcher(None, typed.split("\n"), pruned.split("\n"), autojunk=False)
    for _, typed_start, typed_end, pruned_start, pruned_end in lines.get_opcodes():
        if pruned_start <= line < pruned_end:
            return min(typed_start + line - pruned_start, typed_end - 1)
    return line


async def apply(store: ArchitectureStore, change: Change, *, check_project: Callable[[], None] | None = None) -> ApplyResult:
    """Apply *change* and save the outcome.

    - An empty workspace is refused, unless *check_project* is given and passes
    - New layouts and deletions are saved unchecked, so two devices changing them at once overwrite each other
    """
    if change.file is not None:
        store.source_key(change.file)

    def read() -> Snapshot:
        snapshot = store.read(allow_empty=check_project is not None)
        if check_project is not None and not snapshot.sources:
            check_project()
        return snapshot

    for attempt in range(_COMMIT_ATTEMPTS):
        snapshot = await asyncio.to_thread(read)
        sources = await asyncio.to_thread(change.edit, snapshot.sources) if change.edit else snapshot.sources
        deleted = set(snapshot.sources) - set(sources)
        ops = [{"op": "pruneDangling", "before": snapshot.sources}, *change.ops] if change.prune else change.ops
        result = await c4_service.apply_operations(sources, snapshot.snapshots, ops, change.file)
        if change.strict and (errors := result.model.errors):
            error = errors[0]
            line = _typed_line(sources[error.file], result.sources[error.file], error.line)
            raise ArchitectureError(_refusal(error.model_copy(update={"line": line}), deleted))
        try:
            await asyncio.to_thread(store.commit, snapshot, result.sources, result.snapshots, deleted=deleted)
            return result
        except StorageConflictError:
            if attempt == _COMMIT_ATTEMPTS - 1:
                raise
