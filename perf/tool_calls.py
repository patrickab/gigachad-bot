"""Records every tool call of every Pi session for good, so the sessions may lose their tool output later.

- Consumes the session files below `user_pi_agent_dir()`: those of threads and terminals, and those of the factory's agents,
  and `perf.session_links` for what an agent's session belonged to
- Provides the tables `TOOL_CALLS` (figures) and `TOOL_CALL_TEXTS` (arguments and failure texts), `record_tool_calls`
  to store what changed since the last run, and what `perf.session_cleanup` shares: `session_files`, `read_entries`,
  `read_session`, `load_factory_links`, `store_calls`, `REMOVED_TEXT` and `CLEANED_AT`
- A call whose output was removed gives no row, and the calls made before a clean-up replace none: a cleaned session
  tells less of them than the stored rows do
- Estimates: tokens are characters / 4 as in the factory's figures, an image counts `IMAGE_TOKENS`. Costs come from the
  prices of the session's own model requests and take every later request for a cache hit
"""

from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import re
import sys
from typing import Any

import polars as pl

from perf.factory_records import Table, root_dir, scan, upsert
from perf.session_links import FactoryLinks, SessionLinks

# The app's packages lie in `src/`, which `python -m` from the root does not search.
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from config import user_pi_agent_dir  # noqa: E402
from lib.foundation.atomic_write import write_atomically  # noqa: E402

REMOVED_TEXT = "[tool output removed]"
CLEANED_AT = "toolOutputRemovedAt"  # field of a session's header; Pi keeps it
CHARACTERS_PER_TOKEN = 4
IMAGE_TOKENS = 1_500
MAX_TEXT_CHARACTERS = 2_000
ROWS_PER_WRITE = 50_000
LAST_RECORDING_FILE = "last-tool-calls.json"
USER_ROLE = "user"

Entry = dict[str, Any]  # a line of a session file, or a part of it, as Pi and its extensions wrote it
Row = dict[str, str | int | float | bool | datetime | None]

TOOL_CALLS = Table(
    name="tool_calls",
    schema=pl.Schema(
        {
            "session": pl.String,
            "call": pl.String,
            "parentCall": pl.String,  # of a call made by a script, the call that ran the script
            "role": pl.String,  # of the factory's agent, `USER_ROLE` for every other session
            "task": pl.String,  # what the factory's agent worked for, as its session is named
            "supervisorType": pl.String,  # who started the agent: `wave`, `plan`, `workspace`, `task` or `session`
            "supervisorId": pl.String,
            "originSession": pl.String,  # the user's session that started the work
            "wave": pl.String,
            "plan": pl.String,
            "workspace": pl.String,
            "launchRelease": pl.String,  # the factory's commit that ran the agent; `release` is always null here
            "isCopied": pl.Boolean,  # older than its session: a fork or import holds the original too
            "tool": pl.String,
            "commandKind": pl.String,  # bash only
            "model": pl.String,
            "outcome": pl.String,
            "durationMs": pl.Float64,
            "argumentTokens": pl.Int64,
            "resultTokens": pl.Int64,
            "images": pl.Int64,
            "requestsInContext": pl.Int64,  # model requests that read the result
            "isPruned": pl.Boolean,
            "lookups": pl.Int64,  # how often the pruned original was asked for again
            "isRepeat": pl.Boolean,  # same tool and arguments as an earlier call of the session
            "isUnchanged": pl.Boolean,  # a repeat that also got the same result
            "callsToRecovery": pl.Int64,  # after a failure, calls until the tool succeeded; null: never
            "outputCost": pl.Float64,  # of writing the arguments
            "contextCost": pl.Float64,  # of reading the result, in every request that held it
        }
    ),
    key=("session", "call"),
    holds_text=False,
    is_split_by_day=True,
)
TOOL_CALL_TEXTS = Table(
    name="tool_call_texts",
    schema=pl.Schema({"session": pl.String, "call": pl.String, "arguments": pl.String, "failure": pl.String}),
    key=("session", "call"),
    holds_text=True,
    is_split_by_day=True,
)

_FACTORY_SESSION_NAME = re.compile(r"(coder|reviewer|scout|architect|documenter|orchestrator)(?::(\S+))?")
_FACTORY_FOLDER_ROLES = {"scouts": "scout", "workspace-reviews": "reviewer", "architects": "architect"}
_PRUNE_REF = re.compile(r"t\d+")

# The rules of a probe and of a command's exit are those of packages/agent-factory/src/agents/session-figures.ts.
_COMMAND_EXIT = re.compile(r"^Command exited with code (\d+)$", re.MULTILINE)
_COULD_NOT_RUN_EXIT_CODES = {"126", "127"}
_MISSING_PATH = re.compile(r"^(?:ls|cat): .*No such file or directory$", re.MULTILINE)
_FAILURE_KINDS = (
    ("refused", re.compile(r"refused\b|not allowed|read-only guard|lies outside your worktree", re.IGNORECASE)),
    ("timeout", re.compile(r"timed out|timeout", re.IGNORECASE)),
    ("aborted", re.compile(r"\baborted\b|\bcancelled\b", re.IGNORECASE)),
    ("invalid_arguments", re.compile(r"^(?:Validation failed|Invalid arguments|invalid:)|\bmissing\b|\bneeds\b")),
    ("stale_edit", re.compile(r"Edit without read|Could not find edits|oldText|Edit rejected|changed since version")),
    ("not_found", re.compile(r"ENOENT|not found|not_found|does not exist|Unknown ref", re.IGNORECASE)),
)
_FAILURE_KIND_CHARACTERS = 400  # The cause leads; a long output below it may hold any word.

# The first kind that fits any part of a command names it: `cd x && uv run pytest | tail` is a test.
_COMMAND_KINDS = (
    ("test", re.compile(r"\b(?:pytest|vitest|gates\.sh|bun test|npm (?:run )?test|playwright)\b")),
    ("check", re.compile(r"\b(?:ruff|eslint|tsc|ty check|mypy|lint-imports)\b")),
    ("factory", re.compile(r"(?:^|[;&|\n]\s*)(?:factory|memory-store|repo-map)\s")),
    ("git", re.compile(r"(?:^|[;&|\n]\s*)git\s")),
    ("script", re.compile(r"\b(?:python3?|node|bun|npx|uv run)\b")),
    ("search", re.compile(r"(?:^|[;&|\n]\s*)(?:rg|grep|find|fd)\s")),
    ("read", re.compile(r"(?:^|[;&|\n]\s*)(?:cat|sed -n|head|tail|jq|ls|wc)\b")),
)


class NoSessionsFolder(Exception):
    """Pi keeps no sessions where they are expected."""


class UnreadableSession(Exception):
    """A session file holds a line that is no JSON, such as the last one while it is written."""


@dataclass(frozen=True)
class SessionCalls:
    """Rows ready for `store_calls`."""

    figures: list[Row] = field(default_factory=list)
    texts: list[Row] = field(default_factory=list)

    def add(self, other: "SessionCalls") -> None:
        self.figures.extend(other.figures)
        self.texts.extend(other.texts)


@dataclass(frozen=True)
class ReadSession:
    """The rows of one session."""

    before_cleanup: SessionCalls
    """Those the last clean-up found: a stored row knows more than these."""
    others: SessionCalls


@dataclass
class _Call:
    """A tool call while its session is read."""

    call_id: str
    tool: str
    arguments: str
    called_at: datetime
    model: str | None
    request: int  # index of the model request that wrote it
    parent_id: str | None = None
    result: str | None = None
    has_known_result: bool = True  # False for a call within a script: only its status and error are kept
    images: int = 0
    is_error: bool = False
    is_removed: bool = False
    duration_ms: float | None = None
    read_from: int | None = None  # index of the first model request that read the result
    read_until: int | None = None  # index of the first one that no longer did
    is_pruned: bool = False
    lookups: int = 0


@dataclass
class _Prices:
    """USD per token of one model request, None where it does not tell."""

    output: float | None
    cache_read: float | None
    first_read: float | None


@dataclass
class _Session:
    """What the entries of a session told so far."""

    session_id: str
    started_at: datetime
    role: str
    task: str | None = None
    links: SessionLinks = field(default_factory=SessionLinks)
    calls: dict[str, _Call] = field(default_factory=dict)
    prices: list[_Prices] = field(default_factory=list)
    call_of_ref: dict[str, str] = field(default_factory=dict)


def session_files() -> list[Path]:
    """Return the files that may be sessions of Pi, the one unchanged for longest first.

    Raises NoSessionsFolder rather than passing for a user without sessions.
    """
    agent_dir = user_pi_agent_dir()
    if not (agent_dir / "sessions").is_dir():
        raise NoSessionsFolder(f"Expected Pi's sessions in {agent_dir / 'sessions'}, found no such folder")
    folders = [agent_dir / name for name in ("sessions", "sessions-archive", "factory")]
    changed_at: dict[Path, float] = {}
    for path in (path for folder in folders for path in folder.rglob("*.jsonl")):
        with suppress(FileNotFoundError):  # Deleted since it was listed.
            changed_at[path] = path.stat().st_mtime
    return sorted(changed_at, key=changed_at.__getitem__)


def read_entries(path: Path) -> list[Entry] | None:
    """Return the entries of a session file, None for another file.

    Raises UnreadableSession for a session with a line that is no JSON.
    """
    with path.open("rb") as file:
        if not _is_session_header(file.readline()):
            return None
        file.seek(0)
        try:
            return [json.loads(line) for line in file]
        except ValueError as error:
            raise UnreadableSession(f"{path} has an unreadable line: {error}") from error


def _is_session_header(line: bytes) -> bool:
    try:
        header = json.loads(line)
    except ValueError:
        return False
    return isinstance(header, dict) and header.get("type") == "session"


def factory_role(path: Path, entries: Iterable[Entry]) -> tuple[str, str | None] | None:
    """Return the role of the factory's agent that ran the session and what it worked for; None for any other session."""
    is_factory_task = False
    named: re.Match[str] | None = None
    for entry in entries:
        if entry.get("type") == "session_info":
            named = _FACTORY_SESSION_NAME.fullmatch(str(entry.get("name")))
        elif entry.get("customType") == "factory-task":
            is_factory_task = True
    if named is not None:
        return named[1], named[2]
    factory_folder = user_pi_agent_dir() / "factory"
    if path.is_relative_to(factory_folder):
        folder = path.relative_to(factory_folder).parts[0]
        return _FACTORY_FOLDER_ROLES.get(folder, "coder" if is_factory_task else "other"), None
    return ("coder", None) if is_factory_task else None


def load_factory_links() -> FactoryLinks:
    return FactoryLinks.load(user_pi_agent_dir() / "factory")


def read_session(path: Path, entries: list[Entry], factory_links: FactoryLinks) -> ReadSession:
    """Return a row for every call whose output was not removed.

    A session with branches is read in the order of its file: a result then counts for requests of other branches too.
    """
    role, task = factory_role(path, entries) or (USER_ROLE, None)
    links = SessionLinks() if role == USER_ROLE else factory_links.of(path, entries[0], role, task)
    session = _Session(str(entries[0]["id"]), _time(entries[0]["timestamp"]), role, task, links)
    for entry in entries:
        _read_entry(session, entry)
    calls = list(session.calls.values())
    rows = _rows(session, calls)
    cleaned_at = _time(entries[0][CLEANED_AT]) if CLEANED_AT in entries[0] else None
    is_before_cleanup = [cleaned_at is not None and call.called_at < cleaned_at for call in calls]
    kept = [index for index, call in enumerate(calls) if not call.is_removed]
    return ReadSession(
        before_cleanup=_selected(rows, [index for index in kept if is_before_cleanup[index]]),
        others=_selected(rows, [index for index in kept if not is_before_cleanup[index]]),
    )


def _sessions_with_late_origin(factory_links: FactoryLinks) -> set[str]:
    """Return the recorded sessions whose workspace got its thread, known only from its landing on, after the recording."""
    workspaces = [workspace_id for workspace_id, workspace in factory_links.workspaces.items() if workspace.get("thread")]
    is_origin_late = pl.col("originSession").is_null() & pl.col("workspace").is_in(workspaces)
    return set(scan(TOOL_CALLS).filter(is_origin_late).select("session").unique().collect()["session"])


def record_tool_calls(is_full: bool) -> int:
    """Store the calls of the sessions that changed since the last recording, or of all; return the number of sessions.

    Raises an ExceptionGroup of the sessions that could not be read, once every other one is stored. Only a full
    recording or a change of the session reads such a one again.
    """
    started_at = datetime.now(UTC)
    recorded_until = None if is_full else _read_last_recording()
    factory_links = load_factory_links()
    late_origins = set() if recorded_until is None else _sessions_with_late_origin(factory_links)
    session_count = 0
    failures: list[Exception] = []
    before_cleanup, others = SessionCalls(), SessionCalls()
    for path in session_files():
        try:
            is_recorded = recorded_until is not None and datetime.fromtimestamp(path.stat().st_mtime, UTC) < recorded_until
            if is_recorded and path.stem.rsplit("_", 1)[-1] not in late_origins:
                continue
            entries = read_entries(path)
            if entries is None:
                continue
            session = read_session(path, entries, factory_links)
        except FileNotFoundError:
            continue  # Deleted since it was listed.
        except UnreadableSession as error:
            # Often a line being written: the file then changes again and so comes again.
            print(f"Skipped a session: {error}")
            continue
        except Exception as failure:
            failures.append(unprocessed(path, failure))
            continue
        before_cleanup.add(session.before_cleanup)
        others.add(session.others)
        session_count += 1
        if len(others.figures) >= ROWS_PER_WRITE:
            store_calls(others)
            others = SessionCalls()
    store_calls(others)
    store_calls(before_cleanup, is_only_missing=True)
    _write_last_recording(started_at)
    if failures:
        raise ExceptionGroup("Some sessions' tool calls were not recorded", failures)
    return session_count


def unprocessed(path: Path, cause: Exception) -> Exception:
    """Name the session a failure belongs to."""
    failure = RuntimeError(f"{path}: {type(cause).__name__}: {cause}")
    failure.__cause__ = cause
    return failure


def store_calls(calls: SessionCalls, is_only_missing: bool = False) -> None:
    """Store the rows, each replacing the stored one of its call; with `is_only_missing` stored ones stay."""
    for table, rows in ((TOOL_CALLS, calls.figures), (TOOL_CALL_TEXTS, calls.texts)):
        stored_at = {"release": None, "exportedAt": datetime.now(UTC)}
        frame = pl.DataFrame([_storable(row) | stored_at for row in rows], schema=table.stored_schema, orient="row")
        # A copied session file holds the same session and calls once more.
        frame = frame.unique(table.key, keep="last")
        if is_only_missing:
            frame = frame.join(scan(table).select(table.key).collect(), on=table.key, how="anti")
        upsert(table, frame)


def _storable(row: Row) -> Row:
    """Replace halves of a surrogate pair, which a script leaves when it cuts an emoji: they are no valid text."""
    return {name: value.encode(errors="replace").decode() if isinstance(value, str) else value for name, value in row.items()}


def _selected(rows: SessionCalls, indexes: list[int]) -> SessionCalls:
    return SessionCalls([rows.figures[index] for index in indexes], [rows.texts[index] for index in indexes])


def _read_entry(session: _Session, entry: Entry) -> None:
    if entry.get("customType") == "context-prune-summary":
        _read_prune(session, entry)
    elif entry["type"] == "compaction":
        _leave_context(session, session.calls.values())
    elif entry["type"] == "message":
        message = entry["message"]
        if message["role"] == "assistant":
            _read_request(session, entry, message)
        elif message["role"] == "toolResult":
            _read_result(session, message)


def _read_request(session: _Session, entry: Entry, message: Entry) -> None:
    session.prices.append(_prices(message.get("usage") or {}))
    model = f"{message.get('provider')}/{message.get('model')}"
    for part in _parts(message, "toolCall"):
        call = _Call(
            call_id=str(part["id"]),
            tool=str(part["name"]),
            arguments=_arguments_text(part.get("arguments")),
            called_at=_time(entry["timestamp"]),
            model=model,
            request=len(session.prices) - 1,
        )
        session.calls[call.call_id] = call
        if call.tool == "context_tree_query":
            _count_lookups(session, call.arguments)


def _read_result(session: _Session, message: Entry) -> None:
    call = session.calls.get(str(message["toolCallId"]))
    if call is None:
        return
    call.result = "\n".join(str(part.get("text", "")) for part in _parts(message, "text"))
    call.images = len(_parts(message, "image"))
    call.is_error = bool(message.get("isError"))
    call.is_removed = call.result == REMOVED_TEXT
    call.duration_ms = message.get("durationMs")
    call.read_from = len(session.prices)
    _read_nested_calls(session, call, message.get("nestedCalls"))


def _arguments_text(arguments: object) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False)


def _read_nested_calls(session: _Session, parent: _Call, nested: Entry | None) -> None:
    """Add the calls a script made: their arguments and results never reached the model."""
    for nested_call in (nested or {}).get("calls", []):
        call_id = str(nested_call["id"])
        session.calls[call_id] = _Call(
            call_id=call_id,
            tool=str(nested_call["name"]),
            arguments=_arguments_text(nested_call.get("arguments")),
            called_at=parent.called_at,
            model=parent.model,
            request=parent.request,
            parent_id=parent.call_id,
            result=str(nested_call.get("error") or ""),
            has_known_result=False,
            is_error=nested_call.get("status") != "ok",
            is_removed=parent.is_removed,
            duration_ms=nested_call.get("durationMs"),
        )


def _read_prune(session: _Session, entry: Entry) -> None:
    refs = (entry.get("details") or {}).get("toolCallRefs") or []
    pruned_calls = [session.calls[ref["toolCallId"]] for ref in refs if ref["toolCallId"] in session.calls]
    session.call_of_ref |= {ref["shortId"]: ref["toolCallId"] for ref in refs}
    _leave_context(session, pruned_calls)
    for call in pruned_calls:
        call.is_pruned = True


def _leave_context(session: _Session, calls: Iterable[_Call]) -> None:
    for call in calls:
        if call.read_until is None:
            call.read_until = len(session.prices)


def _count_lookups(session: _Session, arguments: str) -> None:
    for ref in set(_PRUNE_REF.findall(arguments)):
        looked_up = session.calls.get(session.call_of_ref.get(ref, ""))
        if looked_up is not None:
            looked_up.lookups += 1


def _rows(session: _Session, calls: list[_Call]) -> SessionCalls:
    outcomes = [_outcome(call) for call in calls]
    recoveries = _calls_to_recovery(calls, outcomes)
    # Entry i is the price per token of reading in every request before the i-th.
    read_prices = [0.0, *accumulate(prices.cache_read or 0.0 for prices in session.prices)]
    results_of_input: dict[str, str] = {}
    figures: list[Row] = []
    texts: list[Row] = []
    for call, outcome, recovery in zip(calls, outcomes, recoveries, strict=True):
        call_input = _digest(call.tool + call.arguments)
        result = _digest(call.result or "")
        is_repeat = call_input in results_of_input
        is_unchanged = is_repeat and call.has_known_result and results_of_input[call_input] == result
        results_of_input[call_input] = result
        is_failure = outcome not in ("ok", "no_result")
        argument_tokens = len(call.arguments) // CHARACTERS_PER_TOKEN
        result_tokens = len(call.result or "") // CHARACTERS_PER_TOKEN + call.images * IMAGE_TOKENS
        key: Row = {"session": session.session_id, "call": call.call_id, "at": call.called_at}
        figures.append(
            key
            | {
                "parentCall": call.parent_id,
                "role": session.role,
                "task": session.task,
                "supervisorType": session.links.supervisor_type,
                "supervisorId": session.links.supervisor_id,
                "originSession": session.links.origin_session,
                "wave": session.links.wave,
                "plan": session.links.plan,
                "workspace": session.links.workspace,
                "launchRelease": session.links.release_at(call.called_at),
                "isCopied": call.called_at < session.started_at,
                "tool": call.tool,
                "commandKind": _command_kind(call.arguments) if call.tool == "bash" else None,
                "model": call.model,
                "outcome": outcome,
                "durationMs": call.duration_ms,
                "argumentTokens": argument_tokens if call.parent_id is None else None,
                "resultTokens": result_tokens if call.has_known_result else None,
                "images": call.images,
                "requestsInContext": len(_reading_requests(session, call)),
                "isPruned": call.is_pruned,
                "lookups": call.lookups,
                "isRepeat": is_repeat,
                "isUnchanged": is_unchanged,
                "callsToRecovery": recovery,
                "outputCost": _output_cost(session, call, argument_tokens),
                "contextCost": _context_cost(session, call, result_tokens, read_prices),
            }
        )
        texts.append(
            key
            | {
                "arguments": call.arguments[:MAX_TEXT_CHARACTERS],
                "failure": _both_ends(call.result) if is_failure and call.result else None,
            }
        )
    return SessionCalls(figures, texts)


def _reading_requests(session: _Session, call: _Call) -> range:
    if call.read_from is None:
        return range(0)
    until = len(session.prices) if call.read_until is None else call.read_until
    return range(call.read_from, max(call.read_from, until))


def _output_cost(session: _Session, call: _Call, argument_tokens: int) -> float | None:
    price = session.prices[call.request].output
    return None if price is None or call.parent_id is not None else argument_tokens * price


def _context_cost(session: _Session, call: _Call, result_tokens: int, read_prices: list[float]) -> float | None:
    """The first request that holds a result writes it to the cache, every later one reads it from there."""
    if not call.has_known_result:
        return None
    requests = _reading_requests(session, call)
    if not requests:
        return 0.0
    first_price = session.prices[requests.start].first_read
    if first_price is None:
        return None
    later_price = read_prices[requests.stop] - read_prices[requests.start + 1]
    return result_tokens * (first_price + later_price)


def _prices(usage: Entry) -> _Prices:
    def price(kind: str) -> float | None:
        cost, tokens = (usage.get("cost") or {}).get(kind), usage.get(kind)
        return cost / tokens if cost and tokens else None

    return _Prices(price("output"), price("cacheRead"), price("cacheWrite") or price("input"))


def _calls_to_recovery(calls: list[_Call], outcomes: list[str]) -> list[int | None]:
    """For every failed call, how many calls later the same tool succeeded."""
    next_success: dict[str, int] = {}
    distances: list[int | None] = [None] * len(calls)
    for index in reversed(range(len(calls))):
        tool = calls[index].tool
        if outcomes[index] == "ok":
            next_success[tool] = index
        elif tool in next_success:
            distances[index] = next_success[tool] - index
    return distances


def _outcome(call: _Call) -> str:
    """`ok`, `no_result`, or why the call failed; `command_exit` and `probe` are answers rather than failures."""
    if call.result is None:
        return "no_result"
    if not call.is_error:
        return "ok"
    if call.tool == "read" and call.result.startswith("ENOENT: no such file or directory"):
        return "probe"
    command_exit = _COMMAND_EXIT.search(call.result) if call.tool == "bash" else None
    if command_exit is not None and command_exit[1] not in _COULD_NOT_RUN_EXIT_CODES:
        output = call.result[: command_exit.start()].strip()
        is_silent_no_match = command_exit[1] == "1" and output in ("", "(no output)")
        return "probe" if is_silent_no_match or _MISSING_PATH.search(output) else "command_exit"
    cause = call.result[:_FAILURE_KIND_CHARACTERS]
    return next((kind for kind, pattern in _FAILURE_KINDS if pattern.search(cause)), "error")


def _command_kind(arguments: str) -> str:
    try:
        command = str(json.loads(arguments).get("command", ""))
    except (ValueError, AttributeError):
        command = arguments
    return next((kind for kind, pattern in _COMMAND_KINDS if pattern.search(command)), "other")


def _both_ends(text: str) -> str:
    """Shorten a long failure in its middle: the cause leads some tools' texts and ends a command's."""
    if len(text) <= MAX_TEXT_CHARACTERS:
        return text
    half = MAX_TEXT_CHARACTERS // 2
    return f"{text[:half]}\n[...]\n{text[-half:]}"


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode(errors="surrogatepass"), digest_size=16).hexdigest()


def _parts(message: Entry, kind: str) -> list[Entry]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [part for part in content if isinstance(part, dict) and part.get("type") == kind]


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _read_last_recording() -> datetime | None:
    """Return when the last recording began; None also when the table gained columns since, which old sessions then fill."""
    try:
        recording = json.loads((root_dir() / LAST_RECORDING_FILE).read_text())
    except FileNotFoundError:
        return None
    has_all_columns = recording.get("columns") == TOOL_CALLS.schema.names()
    return datetime.fromisoformat(recording["startedAt"]) if has_all_columns else None


def _write_last_recording(started_at: datetime) -> None:
    recording = {"startedAt": started_at.isoformat(), "columns": TOOL_CALLS.schema.names()}
    root_dir().mkdir(parents=True, exist_ok=True)
    write_atomically(root_dir() / LAST_RECORDING_FILE, json.dumps(recording).encode())
