"""Fuzzy search over the names and paths of every file-root file, for clients too slow to load and rank the whole list.

Consumes `FileRoots.list_files`, provides `search_files` and `prepare_search`. The ranking is the one of the file pickers
(`src/frontend/lib/fuzzy.ts`): change both together.

Walking large mounts takes seconds, so a listing is kept per set of roots and renewed in the background while it is used.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import re
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lib.host_files.file_roots import FileRoots

# A listing older than this is renewed in the background, the search under way still reads it.
_RENEWED_AFTER_S = 30
# A search waits for a new listing rather than read one older than this, which would miss too many new files.
_USABLE_FOR_S = 300
_MAX_LISTINGS = 4

_HOME = re.compile(r"^/(?:home|Users)/[^/]+(?=/|$)")
_WORD_STARTS = frozenset("/ -_")


@dataclass(frozen=True, slots=True)
class _Listing:
    files: list[dict[str, str]]
    walked_at: float

    @property
    def age(self) -> float:
        return time.monotonic() - self.walked_at


_listings: dict[tuple[str, ...], _Listing] = {}
_walking = threading.Lock()


def _walk(roots: FileRoots) -> _Listing:
    """A listing of *roots* under `_RENEWED_AFTER_S` old. Callers that arrive during a walk share its result."""
    key = tuple(roots.roots())
    with _walking:
        known = _listings.get(key)
        if known is not None and known.age < _RENEWED_AFTER_S:
            return known
        started = time.monotonic()
        listing = _Listing(roots.list_files(), started)
        _listings.pop(key, None)
        _listings[key] = listing
        while len(_listings) > _MAX_LISTINGS:
            del _listings[next(iter(_listings))]
        return listing


def _listing_of(roots: FileRoots) -> _Listing:
    known = _listings.get(tuple(roots.roots()))
    if known is None or known.age >= _USABLE_FOR_S:
        return _walk(roots)
    if known.age >= _RENEWED_AFTER_S and not _walking.locked():
        threading.Thread(target=_walk, args=(roots,), name="file-search-listing", daemon=True).start()
    return known


def prepare_search(roots: FileRoots) -> None:
    """Have a listing ready for the searches about to come."""
    _listing_of(roots)


def _fuzzy_score(text: str, query: str) -> float | None:
    """Score of the lower-case *query* in the lower-case *text*, None when it is no subsequence of it."""
    score = 0
    start = 0
    previous = -2
    for character in query:
        found = text.find(character, start)
        if found < 0:
            return None
        score += 3 if found == previous + 1 else 1
        if found == 0 or text[found - 1] in _WORD_STARTS:
            score += 2
        previous = found
        start = found + 1
    return score - len(text) * 0.01


def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]:
    """The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it."""
    needle = query.lower()
    inside = f"{folder.rstrip('/')}/" if folder else ""
    ranked: list[tuple[float, int]] = []
    files = _listing_of(roots).files
    for index, file in enumerate(files):
        path = file["path"]
        if inside and not path.startswith(inside):
            continue
        shown = path[len(inside):] if inside else _HOME.sub("~", path)
        by_path = _fuzzy_score(shown.lower(), needle)
        if by_path is None:  # the name is the path's end, so it cannot match either
            continue
        by_name = _fuzzy_score(file["name"].lower(), needle)
        ranked.append((-(by_path if by_name is None else max(by_name + 1, by_path)), index))
    return [files[index] for _, index in heapq.nsmallest(limit, ranked)]
