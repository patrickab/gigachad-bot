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
- `list_sessions` lists the interactive files cheaply for the import picker: header lines, file mtime and a byte search
  for Pi's `session_info` name, cached per path while size and mtime stay (no full parse per list)
- `to_pi_format` translates an OMP file to Pi JSONL for the engine's Pi import: Pi's entry types and message roles
  only, a dropped entry's children re-parented to its nearest kept ancestor so the branch tree stays whole
- Never writes, locks or moves a file: files are only opened for reading
- Used by `backend.routes.threads` (legacy routes), `lib.thread_imports` and the session import of the engine switch
"""

import base64
import binascii
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import os
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import JsonValue

_HOME = Path.home()
SESSION_ROOTS: tuple[Path, ...] = (
    _HOME / ".pi" / "agent" / "sessions",
    _HOME / ".pi" / "agent" / "sessions-archive",
    _HOME / ".omp" / "agent" / "sessions",
    _HOME / ".pi" / "agent" / "factory",
    _HOME / ".pi" / "memory_store",
)
# Live and archived Pi sessions and OMP sessions: the user's own, importable as threads. Factory roots stay out.
INTERACTIVE_SESSION_ROOTS = SESSION_ROOTS[:3]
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

ThreadItem = dict[str, JsonValue]
SessionSource = Literal["pi", "omp"]


@dataclass(frozen=True)
class SessionHeader:
    """A session file's header line; `title` only where OMP stores one.

    `imported_from` is set on the engine's own copy of an imported session (harness-bridge `importNative` names the
    original there): that copy is a thread's file, never a session of the user's.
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
    """One session file as the import picker shows it.

    `name` is Pi's last `session_info` name, `first_prompt` the start of its first user message.
    """

    path: Path
    header: SessionHeader
    name: str | None
    updated_at: datetime
    first_prompt: str | None = None

    @property
    def title(self) -> str:
        """The title a read-only import's summary shows: the file's name, else its first prompt (as Pi's resume list), else empty."""
        return self.name or self.header.title or self.first_prompt or ""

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


def find_session_file(session_id: str, roots: Iterable[Path] = SESSION_ROOTS) -> Path | None:
    """The session file whose header carries *session_id*, searched recursively under *roots* in order.

    The file name usually ends in the id, so those files are checked first; every other header is the fallback.
    """
    unnamed_files: list[Path] = []
    for path in _session_files(roots):
        if not _is_named_for(path, session_id):
            unnamed_files.append(path)
        elif _has_session_id(path, session_id):
            return path
    return next((path for path in unnamed_files if _has_session_id(path, session_id)), None)


def is_archived_session_file(path: Path) -> bool:
    return ARCHIVE_DIRECTORY_NAME in path.parts


def is_engine_file(listing: SessionListing, roots: Iterable[Path]) -> bool:
    """Whether the file is a t3 engine thread's own, not a session the user ran in a terminal.

    The engine's Pi instance writes its threads flat into a root (its `--session-dir`), while terminal Pi and OMP
    always nest a session under its cwd directory; an imported session's copy names its original in `importedFrom`.
    """
    return listing.header.imported_from is not None or listing.path.parent in set(roots)


def list_sessions(roots: Iterable[Path]) -> list[SessionListing]:
    """Every top-level session file under *roots*, newest change first; files with no session header are left out.

    Pi and OMP keep a session at `<root>/<cwd-dir>/<file>`; deeper files are subagent runs of a session
    (OMP `<session-dir>/<Agent>.jsonl`, pi-subagents `.../run-0/session.jsonl`), and several share one
    session id, so they are no sessions of their own.
    """
    paths = _session_files(roots, max_depth=TOP_LEVEL_SESSION_DEPTH)
    listings = [listing for path in paths if (listing := _listing(path)) is not None]
    return sorted(listings, key=lambda listing: listing.updated_at, reverse=True)


_FileStamp = tuple[int, int]
# Path -> (size, mtime_ns), the file's name and first prompt: both are read again only from files that changed.
_names_by_path: dict[Path, tuple[_FileStamp, str | None, str | None]] = {}
_SESSION_INFO_MARK = b'"session_info"'
_USER_ROLE_MARK = b'"user"'
# A first prompt longer than this is cut: it only has to tell sessions apart in a list.
FIRST_PROMPT_CHARS = 120


def _listing(path: Path) -> SessionListing | None:
    header = read_session_header(path)
    if header is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    stamp = (stat.st_size, stat.st_mtime_ns)
    cached = _names_by_path.get(path)
    if cached is None or cached[0] != stamp:
        # OMP names its sessions in the title line, which the header read gives.
        name = None if header.source == "omp" else _read_session_name(path)
        cached = _names_by_path[path] = (stamp, name, _read_first_prompt(path))
    updated_at = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
    return SessionListing(path=path, header=header, name=cached[1], updated_at=updated_at, first_prompt=cached[2])


def _read_first_prompt(path: Path) -> str | None:
    """The first user message's text on one line, cut to `FIRST_PROMPT_CHARS`; only lines holding the role marker are parsed."""
    try:
        content = path.read_bytes()
    except OSError:
        return None
    position = content.find(_USER_ROLE_MARK)
    while position != -1:
        line_start = content.rfind(b"\n", 0, position) + 1
        line_end = content.find(b"\n", position)
        line_end = len(content) if line_end == -1 else line_end
        line = _parse_line(content[line_start:line_end])
        message = line.get("message") if line is not None else None
        if isinstance(message, dict) and message.get("role") == "user":
            text = " ".join(_message_text(message.get("content")).split())
            if text:
                return text[:FIRST_PROMPT_CHARS]
        position = content.find(_USER_ROLE_MARK, line_end)
    return None


def _message_text(content: JsonValue) -> str:
    """The text of a message's content: a string, or the text parts of a part list."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return " ".join(part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str))


def _read_session_name(path: Path) -> str | None:
    """Pi's last `session_info` name; only lines holding the marker are parsed."""
    try:
        content = path.read_bytes()
    except OSError:
        return None
    name = None
    position = content.find(_SESSION_INFO_MARK)
    while position != -1:
        line_start = content.rfind(b"\n", 0, position) + 1
        line_end = content.find(b"\n", position)
        line_end = len(content) if line_end == -1 else line_end
        line = _parse_line(content[line_start:line_end])
        if line is not None and line.get("type") == "session_info":
            name = _string_or_none(line.get("name")) or name
        position = content.find(_SESSION_INFO_MARK, line_end)
    return name


# What Pi's session format holds; OMP's other entry types and message roles are dropped by `to_pi_format`.
_PI_ENTRY_TYPES = frozenset(
    {
        "message",
        "model_change",
        "thinking_level_change",
        "compaction",
        "branch_summary",
        "custom",
        "custom_message",
        "label",
        "session_info",
    }
)
_PI_MESSAGE_ROLES = frozenset({"user", "assistant", "toolResult", "bashExecution", "custom"})
_PI_SESSION_VERSION = 3


def to_pi_format(path: Path) -> str:
    """The OMP session *path* as Pi JSONL; raises ValueError when it has no session header.

    - Header: Pi's `{type, version, id, timestamp, cwd}`; OMP's `title` line goes
    - `model_change` `{model: "provider/id"}` becomes `{provider, modelId}`, `title_change` a `session_info` name
    - Unparsable lines are skipped
    """
    header = read_session_header(path)
    if header is None:
        raise ValueError(f"{path} has no session header")
    pi_header = {
        "type": "session",
        "version": _PI_SESSION_VERSION,
        "id": header.session_id,
        "timestamp": header.timestamp,
        "cwd": header.cwd,
    }
    entries, _ = _read_entries(path)
    kept_ancestor_by_id: dict[JsonValue, JsonValue] = {}
    lines = [json.dumps(pi_header)]
    for entry in entries:
        entry_id = entry.get("id")
        if entry.get("type") in ("title", "session") or not isinstance(entry_id, str):
            continue
        parent_id = kept_ancestor_by_id.get(entry.get("parentId"))
        pi_entry = _pi_entry(entry)
        if pi_entry is None:
            kept_ancestor_by_id[entry_id] = parent_id
            continue
        kept_ancestor_by_id[entry_id] = entry_id
        lines.append(json.dumps({**pi_entry, "parentId": parent_id}))
    return "\n".join(lines) + "\n"


def _pi_entry(entry: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
    """*entry* in Pi's shape, None when Pi has no such entry."""
    entry_type = entry.get("type")
    if entry_type == "title_change":
        return {"type": "session_info", "id": entry["id"], "timestamp": entry.get("timestamp"), "name": entry.get("title")}
    if entry_type not in _PI_ENTRY_TYPES:
        return None
    if entry_type == "message":
        message = entry.get("message")
        is_pi_message = isinstance(message, dict) and message.get("role") in _PI_MESSAGE_ROLES
        return entry if is_pi_message else None
    if entry_type == "model_change" and isinstance(entry.get("model"), str):
        provider, _, model_id = str(entry["model"]).partition("/")
        pi_change = {key: value for key, value in entry.items() if key != "model"}
        return {**pi_change, "provider": provider, "modelId": model_id}
    return entry


def read_transcript(path: Path, session_id: str) -> SessionTranscript:
    """The items of the file's active branch, oldest first; *session_id* builds the image URLs."""
    entries, is_complete = _read_entries(path)
    items = _BranchMapper(session_id).map(_active_branch(entries))
    return SessionTranscript(items=items, is_complete=is_complete)


def read_session_facts(path: Path) -> SessionFacts:
    """The file's last name, model, thinking level and entry time, over every entry in file order."""
    name = model = thinking = updated_at = None
    entries, _ = _read_entries(path)
    for entry in entries:
        entry_type = entry.get("type")
        if entry_type == "session":
            continue
        updated_at = _string_or_none(entry.get("timestamp")) or updated_at
        if entry_type == "session_info":
            name = _string_or_none(entry.get("name")) or name
        elif entry_type == "model_change":
            model = _model_of_change(entry) or model
        elif entry_type == "thinking_level_change":
            thinking = _string_or_none(entry.get("thinkingLevel")) or thinking
    return SessionFacts(name=name, model=model, thinking=thinking, updated_at=updated_at)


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


def _session_files(roots: Iterable[Path], max_depth: int | None = None) -> Iterator[Path]:
    """Session files under *roots*; with *max_depth*, only files at most that many path parts below a root."""
    for root in roots:
        for directory, subdirectories, file_names in os.walk(root):
            depth = len(Path(directory).relative_to(root).parts) + 1
            is_last_level = max_depth is not None and depth >= max_depth
            subdirectories[:] = [] if is_last_level else [
                name for name in subdirectories if name not in _SKIPPED_DIRECTORIES
            ]
            for file_name in file_names:
                if file_name.endswith(SESSION_SUFFIX):
                    yield Path(directory, file_name)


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

    def _image_urls(self, entry_id: str, content: list[JsonValue]) -> list[JsonValue]:
        return [
            {"url": legacy_image_url(self.session_id, entry_id, image_index), "mimeType": str(image.get("mimeType", ""))}
            for image_index, image in enumerate(_image_parts(content))
        ]


def _harness_item(entry_id: str, harness_type: str, payload: dict[str, JsonValue]) -> ThreadItem:
    return {"itemId": entry_id, "kind": "harness", "harness": "pi", "type": harness_type, "payload": payload}


def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str:
    return f"/api/threads/legacy/{quote(session_id, safe='')}/images/{quote(entry_id, safe='')}/{image_index}"
