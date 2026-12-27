"""Read-only transcripts of Pi and OMP session files that are not threads (contract legacy-session-transcript).

- Parses Pi JSONL (the `session` header first) and OMP JSONL (a `title` line, then the header) alike into thread-view
  `ThreadItem` JSON, along the active branch: from the last entry back by `parentId` to the root, then oldest first
- Unknown or state-only entry types and roles yield no item and never fail the read; an unparsable line (a file still
  being written ends in a partial one) is skipped and marks the transcript incomplete
- Item ids are entry ids, suffixed `:<partIndex>` (`:error` for an assistant's error notice) where one entry yields
  several items, so a file gives the same ids on every read
- Images are URLs under `/api/threads/legacy/...`; `read_image` answers their bytes
- `read_session_facts` gives a file's summary facts (name, model, thinking level, last entry time) for read-only
  imported threads; it scans every entry, any branch, last one wins
- `read_last_entry_time` gives the entry time alone, read from the end of the file; both must answer the same time
- `list_sessions` lists the session files cheaply for the terminal-session sweep: header lines and file mtime only.
  A header never changes, so it is remembered until its file is gone or replaced (another inode); a file without
  one is read again at the next call, as its session may still be being written
- Never writes, locks or moves a file: files are only opened for reading
- Views poll, so two bounded in-memory caches: `find_session_file` remembers where it found a session and walks again
  once that file is gone or another session's (a later copy in an earlier root goes unnoticed until then);
  `read_transcript` parses a file again only when its inode, size or mtime changed, and answers a copy each time
- `session_files` is the one walker over session roots; it leaves dependency folders out
- Used by `backend.routes.threads` (legacy routes), `backend.routes.workbench`, `lib.threads.thread_imports` and
  `lib.model_access.usage_report` (the walker only)
"""

import base64
import binascii
from collections import OrderedDict
from collections.abc import Collection, Hashable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import pickle
import threading
from typing import Literal
from urllib.parse import quote

from pydantic import JsonValue

from config import memory_store_root, pi_agent_dir

ARCHIVE_DIRECTORY_NAME = "sessions-archive"
# Directories that never hold session files but may be large (worktrees sit under the factory root).
_SKIPPED_DIRECTORIES = frozenset({".git", "node_modules", ".venv"})
SESSION_SUFFIX = ".jsonl"
# `<root>/<cwd-dir>/<file>`: where Pi and OMP keep a session; deeper files are its subagent runs.
TOP_LEVEL_SESSION_DEPTH = 2
# A longer first line is no session header: bounds the header read of a foreign JSONL file.
_MAX_HEADER_LINE_BYTES = 64 * 1024
# OMP puts its `title` line before the header.
_HEADER_LINE_COUNT = 2
# How much of a file's end is read first; each further step back doubles, so a very long line stays cheap to join.
FIRST_READ_STEP_BYTES = 64 * 1024
_MAX_REMEMBERED_SESSION_FILES = 1024
_MAX_CACHED_TRANSCRIPT_BYTES = 64 * 1024 * 1024

ThreadItem = dict[str, JsonValue]
SessionSource = Literal["pi", "omp"]


@dataclass(frozen=True)
class SessionHeader:
    """A session file's header line; `title` only where OMP stores one.

    `imported_from` is set on an engine's own copy of an imported session (it names the original there): that copy is
    a thread's file, never a session of the user's.
    """

    session_id: str
    cwd: str
    timestamp: str
    source: SessionSource
    title: str | None
    imported_from: str | None = None


@dataclass(frozen=True)
class SessionFacts:
    """What a session file's entries say about the session as a whole; None where no entry says it.

    `name` is Pi's last `session_info` name, `model` the last model change as `provider/id`, `thinking` the last
    thinking level and `updated_at` the last entry's timestamp.
    """

    name: str | None
    model: str | None
    thinking: str | None
    updated_at: str | None


@dataclass(frozen=True)
class SessionListing:
    """One top-level session file as `list_sessions` answers it."""

    path: Path
    header: SessionHeader
    updated_at: datetime

    @property
    def is_archived(self) -> bool:
        return is_archived_session_file(self.path)


@dataclass(frozen=True)
class SessionTranscript:
    items: list[ThreadItem]
    is_complete: bool


@dataclass(frozen=True)
class StoredImage:
    data: bytes
    mime_type: str


@dataclass(frozen=True)
class _FileVersion:
    """What changes when a file is appended to, rewritten or replaced."""

    inode: int
    size: int
    modified_ns: int


@dataclass(frozen=True)
class _ListedHeader:
    inode: int
    header: SessionHeader


@dataclass(frozen=True)
class _PickledTranscript:
    version: _FileVersion
    data: bytes


class _RecentCache[Value]:
    """Thread-safe cache that drops the least recently used values once their weights exceed `max_weight`."""

    def __init__(self, max_weight: int) -> None:
        self._max_weight = max_weight
        self._total_weight = 0
        self._weighted_values: OrderedDict[Hashable, tuple[Value, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> Value | None:
        with self._lock:
            if key not in self._weighted_values:
                return None
            self._weighted_values.move_to_end(key)
            return self._weighted_values[key][0]

    def put(self, key: Hashable, value: Value, weight: int = 1) -> None:
        with self._lock:
            _, replaced_weight = self._weighted_values.pop(key, (None, 0))
            self._weighted_values[key] = (value, weight)
            self._total_weight += weight - replaced_weight
            while self._total_weight > self._max_weight:
                _, (_, dropped_weight) = self._weighted_values.popitem(last=False)
                self._total_weight -= dropped_weight


_found_session_files = _RecentCache[Path](_MAX_REMEMBERED_SESSION_FILES)
_transcripts = _RecentCache[_PickledTranscript](_MAX_CACHED_TRANSCRIPT_BYTES)
# Per listed roots, the headers of the files the last listing found: unbounded, as every one is listed again.
_listed_headers: dict[tuple[Path, ...], dict[Path, _ListedHeader]] = {}


def interactive_session_roots() -> tuple[Path, ...]:
    """The live and the archived Pi sessions."""
    return (pi_agent_dir() / "sessions", pi_agent_dir() / ARCHIVE_DIRECTORY_NAME)


def session_roots() -> tuple[Path, ...]:
    """Every folder that holds Pi or OMP session files, in search order."""
    return (
        *interactive_session_roots(),
        Path.home() / ".omp" / "agent" / "sessions",
        pi_agent_dir() / "factory",
        memory_store_root(),
    )


def read_session_header(path: Path) -> SessionHeader | None:
    """The header of a Pi or OMP session file, None when the file is no session file."""
    title: str | None = None
    try:
        with path.open("rb") as file:
            for _ in range(_HEADER_LINE_COUNT):
                line = _parse_line(file.readline(_MAX_HEADER_LINE_BYTES))
                if line is None:
                    return None
                if line.get("type") == "title":
                    title = _string_or_none(line.get("title"))
                    continue
                return _header_from_line(line, title)
    except OSError:
        return None
    return None


def find_session_file(session_id: str, roots: Iterable[Path]) -> Path | None:
    """The session file whose header carries *session_id*, searched recursively under *roots* in order.

    The file name usually ends in the id, so those files are checked first; every other header is the fallback.
    """
    roots = tuple(roots)
    found_before = _found_session_files.get((session_id, roots))
    if found_before is not None and _has_session_id(found_before, session_id):
        return found_before
    path = _search_session_file(session_id, roots)
    if path is not None:
        _found_session_files.put((session_id, roots), path)
    return path


def _search_session_file(session_id: str, roots: Iterable[Path]) -> Path | None:
    unnamed_files: list[Path] = []
    for path in session_files(roots):
        if not _is_named_for(path, session_id):
            unnamed_files.append(path)
        elif _has_session_id(path, session_id):
            return path
    return next((path for path in unnamed_files if _has_session_id(path, session_id)), None)


def is_archived_session_file(path: Path) -> bool:
    return ARCHIVE_DIRECTORY_NAME in path.parts


def is_engine_file(listing: SessionListing, roots: Iterable[Path]) -> bool:
    """Whether the file is an engine thread's own, not a session the user ran in a terminal.

    Files lying flat in a root were written by an earlier engine (with `--session-dir`), while terminal Pi and OMP
    always nest a session under its cwd directory; an imported session's copy names its original in `importedFrom`.
    """
    return listing.header.imported_from is not None or listing.path.parent in set(roots)


def list_sessions(roots: Iterable[Path]) -> list[SessionListing]:
    """Every top-level session file under *roots*, newest change first; files with no session header are left out.

    Pi and OMP keep a session at `<root>/<cwd-dir>/<file>`; deeper files are subagent runs of a session
    (OMP `<session-dir>/<Agent>.jsonl`, pi-subagents `.../run-0/session.jsonl`), and several share one
    session id, so they are no sessions of their own.
    """
    roots = tuple(roots)
    remembered = _listed_headers.get(roots, {})
    found: dict[Path, _ListedHeader] = {}
    listings: list[SessionListing] = []
    for path in session_files(roots, max_depth=TOP_LEVEL_SESSION_DEPTH):
        try:
            stat = path.stat()
        except OSError:
            continue
        listed = remembered.get(path)
        if listed is None or listed.inode != stat.st_ino:
            header = read_session_header(path)
            if header is None:
                continue
            listed = _ListedHeader(stat.st_ino, header)
        found[path] = listed
        updated_at = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
        listings.append(SessionListing(path=path, header=listed.header, updated_at=updated_at))
    # Replaced as a whole: deleted files drop out, and a concurrent listing never sees it half built.
    _listed_headers[roots] = found
    return sorted(listings, key=lambda listing: listing.updated_at, reverse=True)


def read_transcript(path: Path, session_id: str) -> SessionTranscript:
    """The items of the file's active branch, oldest first; *session_id* builds the image URLs."""
    # Taken before the read: what is appended meanwhile makes the next call parse again.
    stat = path.stat()
    version = _FileVersion(inode=stat.st_ino, size=stat.st_size, modified_ns=stat.st_mtime_ns)
    cached = _transcripts.get((path, session_id))
    if cached is not None and cached.version == version:
        return pickle.loads(cached.data)
    transcript = _parse_transcript(path, session_id)
    data = pickle.dumps(transcript)
    _transcripts.put((path, session_id), _PickledTranscript(version, data), weight=len(data))
    return transcript


def _parse_transcript(path: Path, session_id: str) -> SessionTranscript:
    entries, is_complete = _read_entries(path)
    items = _BranchMapper(session_id).map(_active_branch(entries))
    return SessionTranscript(items=items, is_complete=is_complete)


def read_session_facts(path: Path) -> SessionFacts:
    """The file's last name, model, thinking level and entry time, over every entry in file order."""
    name = model = thinking = updated_at = None
    entries, _ = _read_entries(path)
    for entry in entries:
        entry_type = entry.get("type")
        updated_at = _entry_time(entry) or updated_at
        if entry_type == "session_info":
            name = _string_or_none(entry.get("name")) or name
        elif entry_type == "model_change":
            model = _model_of_change(entry) or model
        elif entry_type == "thinking_level_change":
            thinking = _string_or_none(entry.get("thinkingLevel")) or thinking
    return SessionFacts(name=name, model=model, thinking=thinking, updated_at=updated_at)


def read_last_entry_time(path: Path) -> str | None:
    """`read_session_facts(path).updated_at`, without reading more of the file's end than it takes."""
    entries = (_parse_line(line) for line in _lines_from_end(path))
    return next((time for entry in entries if entry is not None and (time := _entry_time(entry))), None)


def _entry_time(entry: dict[str, JsonValue]) -> str | None:
    """The entry's timestamp; None for the session header, which is no entry."""
    return None if entry.get("type") == "session" else _string_or_none(entry.get("timestamp"))


def _lines_from_end(path: Path) -> Iterator[bytes]:
    """The file's lines without their newline, last line first."""
    with path.open("rb") as file:
        position = file.seek(0, os.SEEK_END)
        step_bytes = FIRST_READ_STEP_BYTES
        # The end of a line whose start lies before `position`
        unfinished_line = b""
        while position > 0:
            read_bytes = min(step_bytes, position)
            position -= read_bytes
            file.seek(position)
            unfinished_line, *lines = (file.read(read_bytes) + unfinished_line).split(b"\n")
            yield from reversed(lines)
            step_bytes *= 2
        yield unfinished_line


def _model_of_change(entry: dict[str, JsonValue]) -> str | None:
    """`provider/id` from Pi's `{provider, modelId}` or OMP's `{model: "provider/id"}`."""
    provider = _string_or_none(entry.get("provider"))
    model_id = _string_or_none(entry.get("modelId"))
    if provider and model_id:
        return f"{provider}/{model_id}"
    return _string_or_none(entry.get("model"))


def read_image(path: Path, entry_id: str, image_index: int) -> StoredImage | None:
    """The *image_index*-th image part of the entry *entry_id* (any branch), None when absent."""
    entries, _ = _read_entries(path)
    entry = next((entry for entry in entries if entry.get("id") == entry_id), None)
    if entry is None:
        return None
    images = _image_parts(_message_content(entry))
    if not 0 <= image_index < len(images):
        return None
    image = images[image_index]
    try:
        data = base64.b64decode(str(image.get("data", "")), validate=True)
    except binascii.Error:
        return None
    return StoredImage(data=data, mime_type=str(image.get("mimeType", "")))


def session_files(
    roots: Iterable[Path], max_depth: int | None = None, skipped_folders: Collection[Path] = ()
) -> Iterator[Path]:
    """Session files under *roots*, those in dependency folders and *skipped_folders* left out.

    With *max_depth*, only files at most that many path parts below a root.
    """
    for root in roots:
        for directory, subdirectories, file_names in os.walk(root):
            folder = Path(directory)
            if folder in skipped_folders:
                subdirectories.clear()
                continue
            depth = len(folder.relative_to(root).parts) + 1
            is_last_level = max_depth is not None and depth >= max_depth
            subdirectories[:] = [] if is_last_level else [
                name for name in subdirectories if name not in _SKIPPED_DIRECTORIES
            ]
            for file_name in file_names:
                if file_name.endswith(SESSION_SUFFIX):
                    yield folder / file_name


def _has_session_id(path: Path, session_id: str) -> bool:
    header = read_session_header(path)
    return header is not None and header.session_id == session_id


def _is_named_for(path: Path, session_id: str) -> bool:
    stem = path.name.removesuffix(SESSION_SUFFIX)
    return stem == session_id or stem.endswith(f"_{session_id}")


def _parse_line(raw_line: bytes) -> dict[str, JsonValue] | None:
    try:
        line = json.loads(raw_line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return line if isinstance(line, dict) else None


def _header_from_line(line: dict[str, JsonValue], title_line_title: str | None) -> SessionHeader | None:
    session_id = line.get("id")
    if line.get("type") != "session" or not isinstance(session_id, str):
        return None
    is_omp = title_line_title is not None or "title" in line
    return SessionHeader(
        session_id=session_id,
        cwd=str(line.get("cwd", "")),
        timestamp=str(line.get("timestamp", "")),
        source="omp" if is_omp else "pi",
        title=_string_or_none(line.get("title")) or title_line_title,
        imported_from=_string_or_none(line.get("importedFrom")),
    )


def _string_or_none(value: JsonValue) -> str | None:
    return value if isinstance(value, str) else None


def _read_entries(path: Path) -> tuple[list[dict[str, JsonValue]], bool]:
    """Every parsed line of the file and whether all lines parsed."""
    entries: list[dict[str, JsonValue]] = []
    is_complete = True
    with path.open("rb") as file:
        for raw_line in file:
            if not raw_line.strip():
                continue
            line = _parse_line(raw_line)
            if line is None:
                is_complete = False
                continue
            entries.append(line)
    return entries, is_complete


def _active_branch(entries: list[dict[str, JsonValue]]) -> list[dict[str, JsonValue]]:
    """From the last entry back by `parentId` to the root, returned oldest first."""
    tree_entries = [entry for entry in entries if entry.get("type") != "session" and isinstance(entry.get("id"), str)]
    if not tree_entries:
        return []
    entries_by_id = {entry["id"]: entry for entry in tree_entries}
    branch: list[dict[str, JsonValue]] = []
    visited: set[JsonValue] = set()
    entry: dict[str, JsonValue] | None = tree_entries[-1]
    while entry is not None and entry["id"] not in visited:
        visited.add(entry["id"])
        branch.append(entry)
        entry = entries_by_id.get(entry.get("parentId"))
    branch.reverse()
    return branch


def _message_content(entry: dict[str, JsonValue]) -> list[JsonValue]:
    message = entry.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content if isinstance(content, list) else []


def _parts_of_type(content: list[JsonValue], part_type: str) -> list[dict[str, JsonValue]]:
    return [part for part in content if isinstance(part, dict) and part.get("type") == part_type]


def _image_parts(content: list[JsonValue]) -> list[dict[str, JsonValue]]:
    return _parts_of_type(content, "image")


def _joined_text(content: list[JsonValue]) -> str:
    return "\n".join(str(part.get("text", "")) for part in _parts_of_type(content, "text"))


def _with_item_ids(entry_id: str, suffixed_items: list[tuple[str, ThreadItem]]) -> list[ThreadItem]:
    """Plain entry id for a lone item, `<entryId>:<suffix>` where the entry yields several."""
    if len(suffixed_items) == 1:
        return [{"itemId": entry_id, **suffixed_items[0][1]}]
    return [{"itemId": f"{entry_id}:{suffix}", **item} for suffix, item in suffixed_items]


class _BranchMapper:
    """Maps one branch's entries to items; a tool result fills the `toolCall` item of its call."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.tool_calls_by_id: dict[str, ThreadItem] = {}

    def map(self, branch: list[dict[str, JsonValue]]) -> list[ThreadItem]:
        items: list[ThreadItem] = []
        for entry in branch:
            items.extend(self._entry_items(entry))
        return items

    def _entry_items(self, entry: dict[str, JsonValue]) -> list[ThreadItem]:
        entry_id = str(entry["id"])
        entry_type = entry.get("type")
        if entry_type == "message":
            return self._message_items(entry, entry_id)
        if entry_type == "custom_message":
            payload = {key: entry.get(key) for key in ("content", "details", "display")}
            return [_harness_item(entry_id, f"custom/{entry.get('customType')}", payload)]
        if entry_type == "custom":
            return [_harness_item(entry_id, f"entry/{entry.get('customType')}", {"data": entry.get("data")})]
        if entry_type in ("compaction", "branch_summary"):
            return [{"itemId": entry_id, "kind": "notice", "level": "info", "text": str(entry.get("summary", ""))}]
        return []

    def _message_items(self, entry: dict[str, JsonValue], entry_id: str) -> list[ThreadItem]:
        message = entry.get("message")
        role = message.get("role") if isinstance(message, dict) else None
        content = _message_content(entry)
        if role == "user":
            user_item: ThreadItem = {
                "kind": "user",
                "text": _joined_text(content),
                "images": self._image_urls(entry_id, content),
                "contextLabels": [],
            }
            return [{"itemId": entry_id, **user_item}]
        if role == "assistant":
            return self._assistant_items(message, entry_id, content)
        if role == "toolResult":
            self._fill_tool_result(message, entry_id, content)
        return []

    def _assistant_items(self, message: dict[str, JsonValue], entry_id: str, content: list[JsonValue]) -> list[ThreadItem]:
        suffixed_items: list[tuple[str, ThreadItem]] = []
        for part_index, part in enumerate(content):
            item = self._assistant_part_item(part)
            if item is not None:
                suffixed_items.append((str(part_index), item))
        error_message = message.get("errorMessage")
        if error_message:
            suffixed_items.append(("error", {"kind": "notice", "level": "error", "text": str(error_message)}))
        items = _with_item_ids(entry_id, suffixed_items) if suffixed_items else []
        for item in items:
            if item["kind"] == "toolCall":
                self.tool_calls_by_id[str(item["callId"])] = item
        return items

    @staticmethod
    def _assistant_part_item(part: JsonValue) -> ThreadItem | None:
        if not isinstance(part, dict):
            return None
        part_type = part.get("type")
        if part_type == "text":
            return {"kind": "assistant", "text": str(part.get("text", ""))}
        if part_type == "thinking":
            return {"kind": "reasoning", "text": str(part.get("thinking", ""))}
        if part_type == "toolCall":
            return {
                "kind": "toolCall",
                "callId": str(part.get("id", "")),
                "toolName": str(part.get("name", "")),
                "args": part.get("arguments"),
            }
        return None

    def _fill_tool_result(self, message: dict[str, JsonValue], entry_id: str, content: list[JsonValue]) -> None:
        """A result whose call is not on the branch yields no item."""
        tool_call = self.tool_calls_by_id.get(str(message.get("toolCallId")))
        if tool_call is None:
            return
        tool_call["result"] = {
            "content": _joined_text(content),
            "isError": bool(message.get("isError", False)),
            "images": self._image_urls(entry_id, content),
        }
        details = message.get("details")
        if isinstance(details, dict):
            if isinstance(details.get("patch"), str):
                tool_call["result"]["diff"] = details["patch"]
            if isinstance(details.get("card"), dict):
                tool_call["result"]["card"] = details["card"]
        if isinstance(message.get("durationMs"), int | float):
            tool_call["result"]["durationMs"] = message["durationMs"]

    def _image_urls(self, entry_id: str, content: list[JsonValue]) -> list[JsonValue]:
        return [
            {"url": legacy_image_url(self.session_id, entry_id, image_index), "mimeType": str(image.get("mimeType", ""))}
            for image_index, image in enumerate(_image_parts(content))
        ]


def _harness_item(entry_id: str, harness_type: str, payload: dict[str, JsonValue]) -> ThreadItem:
    return {"itemId": entry_id, "kind": "harness", "harness": "pi", "type": harness_type, "payload": payload}


def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str:
    return f"/api/threads/legacy/{quote(session_id, safe='')}/images/{quote(entry_id, safe='')}/{image_index}"
