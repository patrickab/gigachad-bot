"""The backend's one client of the agent engine: threads over pi-host's engine bridge (contract engine-client).

- Speaks only pi-host's engine routes (contract engine-host-api): `POST /engine/call` runs one harness-bridge `Engine`
  method, `WS /engine/events` streams its `EngineEvent`s (one thread's, or every thread's through `?all=1`); never
  t3's API. A resume sends its cursor in a first `resume` frame (contract engine-events-resume), never in the URL
- Reuses `lib.pi_host` for pi-host's URL, bearer token and HTTP plumbing, so pi-host stays configured in one place
- Maps harness-bridge shapes to the client's: `SessionSummary` -> `ThreadSummary` (`waiting` while a dialog is pending),
  send modes prompt/steer/followUp -> deliveries send/steer/queue; transcript items and events pass through as JSON
- Errors map by the error body's `code`, never by status: `not_found` -> `ThreadNotFound`, `unsupported` ->
  `CapabilityUnsupported`, `unavailable` and connection failures -> `EngineUnavailable`, others -> `EngineRejected`
- Never checks thread ownership: callers do (contract thread-ownership)
- `resync_thread` (contract engine-resync) brings an imported thread's engine copy up to its original file; callers
  decide when and keep the import record
- `create_thread` sends the thread's role and deviations (contract thread-config), never a top-level harness, model or
  thinking: pi-host resolves them from the places, `{}` starting the thread on the defaults
- `resolve` asks pi-host's `POST /engine/resolve` what a role and deviations resolve to in a workspace, also whether its
  place wants a worktree of its own (`Resolution.worktree`); it writes nothing
- Context given by `inject_context` waits in this process until the thread's next `send`; a restart loses it. A harness
  without `contextInjection` (the Pi engine's) refuses it up front, so a send there never carries context it would refuse
- `list_sessions` pages through every session the engine lists, for adoption (`lib.factory_sessions`)
- Session handling (contract engine-choice): the backend never knows which engine runs, only what the harness catalog
  declares. `read_session_handling` reads it (`importSessions`, `resyncSessions`) and keeps the answer in this process,
  the last one read stays while a read fails; `lists_sessions_itself` answers from that, False until a first read, so
  paths act as before
- `image` reads pi-host's `GET /engine/images/{id}`, which serves any image id: callers check the thread is the user's
- `list_threads` answers from an in-memory directory once the backend started it (`start_directory`): each asked thread
  is fetched once and kept current by the all-threads event stream; without it (tests, scripts) it asks per thread
- `thread_usage` keeps each ended turn's usage in this process, so it asks the engine (`awaitTurn`) once per turn, a few at once; the
  last turn of a running thread is still open and is left out, since `awaitTurn` would wait for its end
"""

import asyncio
import base64
from collections.abc import AsyncIterator, Iterable
import contextlib
from dataclasses import dataclass
from functools import cache
import json
import logging
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlencode
import uuid

import httpx
from pydantic import Field, JsonValue, NonNegativeInt, TypeAdapter, ValidationError
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, InvalidStatus, WebSocketException

from lib import pi_host
from lib.pi_host import ContractModel
from lib.thread_configs import Deviations
from lib.upstream import TIMEOUT_SECONDS, UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable

log = logging.getLogger(__name__)

LABEL = "engine"
# Starting a session, a turn or a command waits on the harness, like a Pi child's RPC behind pi-host.
HARNESS_TIMEOUT_SECONDS = pi_host.CHILD_TIMEOUT_SECONDS
_REPLY_WIDGET = "pi.widget/subagent-inspect"
# Summaries one list asks for at once. Hundreds at once queue in the HTTP pool, whose waiters block the event loop for
# seconds (every other request stalls) and time out; a few lists at this bound stay under the pool's 100 connections.
LIST_CONCURRENCY = 16
# `awaitTurn`s one usage sum asks at once. The engine loads the whole thread per call (0.3 s for a 10 MB transcript), so a
# long thread's turns all at once queue past the 10 s timeout, starve the thread's other calls and cache nothing.
USAGE_CONCURRENCY = 4
# The thread directory's fill reads `list` in pages; the engine asks its runs per listed thread, so a page stays bounded.
DIRECTORY_RETRY_SECONDS = 2.0
DEFAULT_CONTEXT_LABEL = "Context"
CONTEXT_REFERENCE_PREFIX = "t3-context://v1/gigachad-context/"
# pi-host's status per error code (contract engine-host-api); used for codes arriving on the event socket.
ERROR_STATUS = {
    "invalid_input": 400,
    "not_found": 404,
    "conflict": 409,
    "unsupported": 409,
    "cursor_expired": 410,
    "unavailable": 503,
    "unauthorized": 502,
}
UNKNOWN_ERROR_STATUS = 502

ThreadId = str
HarnessId = str
Cursor = str
Item = dict[str, JsonValue]
Event = dict[str, JsonValue]
SendMode = Literal["prompt", "steer", "followUp"]
ThreadStatus = Literal["idle", "running", "waiting", "failed"]
DELIVERY_BY_MODE: dict[SendMode, str] = {"prompt": "send", "steer": "steer", "followUp": "queue"}


class EngineUnavailable(UpstreamUnavailable):
    """The engine, or pi-host in front of it, does not answer."""


class EngineBadResponse(UpstreamContractError):
    """The engine answered with a shape this client does not know, the message names the field."""


class EngineRejected(UpstreamRequestFailed):
    """The engine refused the request: `status` is pi-host's, `code` harness-bridge's `ErrorCode` (None when absent)."""

    def __init__(self, status: int, message: str, code: str | None = None) -> None:
        super().__init__(status, message)
        self.code = code


class CapabilityUnsupported(EngineRejected):
    """The thread's harness lacks `capability`."""

    def __init__(self, status: int, message: str, capability: str | None) -> None:
        super().__init__(status, message, "unsupported")
        self.capability = capability


class ThreadNotFound(LookupError):
    """The engine knows no such thread (or no such item the operation names)."""


class ModelRef(ContractModel):
    harness: HarnessId
    model: str
    thinking: str | None = None


class Model(ContractModel):
    id: str
    label: str
    thinking_levels: list[str]
    context_window: int | None


class Harness(ContractModel):
    """A harness for the model picker; `capabilities` a plain list, so it dumps to the browser's JSON string array."""

    id: HarnessId
    label: str
    available: bool = True
    unavailable_reason: str | None = None
    models: list[Model]
    capabilities: list[str]


class ImportedFrom(ContractModel):
    source: Literal["pi", "omp"]
    path: str
    continuable: bool


class ThreadSummary(ContractModel):
    thread_id: ThreadId
    title: str | None
    cwd: str
    harness: HarnessId
    model: ModelRef
    role: str | None = None
    created_at: str
    updated_at: str
    status: ThreadStatus
    archived: bool
    pinned: bool
    parent_thread_id: ThreadId | None = None
    # The harness's own id of the session (Pi's, Claude's), under which its tools file their work; None until it started
    harness_session_id: str | None = None
    imported: ImportedFrom | None = None


class SearchHit(ContractModel):
    """The *ordinal*th hit (0-based) within item *item_id*; None when the engine names no item."""

    item_id: str | None
    ordinal: int
    snippet: str


class ThreadSearchResult(ContractModel):
    thread_id: ThreadId
    hits: list[SearchHit]


class HarnessCommand(ContractModel):
    name: str
    description: str | None
    source: Literal["builtin", "extension", "skill", "prompt"]


class Checkpoint(ContractModel):
    """harness-bridge's `Checkpoint`: the thread's state once *turn* completed, captured *at* (ISO)."""

    id: str
    turn: str
    at: str


class PendingMessage(ContractModel):
    """harness-bridge's `PendingMessage`: a message waiting for delivery; `queue` is a follow-up."""

    id: str
    delivery: Literal["steer", "queue"]
    text: str
    at: str


class TokenCount(ContractModel):
    tokens: int
    estimated: bool


class ContextFileCount(TokenCount):
    path: str


class NamedTokenCount(TokenCount):
    name: str


class McpServerCount(NamedTokenCount):
    tools: list[NamedTokenCount] | None = None


class BuiltinToolsCount(TokenCount):
    tools: list[NamedTokenCount] | None = None


class ConversationParts(ContractModel):
    user: TokenCount
    assistant: TokenCount
    thinking: TokenCount
    tool_calls: TokenCount
    tool_results: TokenCount
    other: TokenCount | None = None


class ContextBreakdown(ContractModel):
    """harness-bridge's `ContextBreakdown`: where the thread's context tokens go."""

    used_tokens: int
    window_tokens: int | None
    system_prompt: TokenCount
    context_files: list[ContextFileCount]
    builtin_tools: BuiltinToolsCount
    mcp_servers: list[McpServerCount]
    conversation: TokenCount
    skills: list[NamedTokenCount] | None = None
    conversation_parts: ConversationParts | None = None
    compaction_reserve_tokens: int | None = None


class UsageMeter(ContractModel):
    """harness-bridge's `UsageMeter`: how much of a subscription window is used, and when it resets (ISO)."""

    label: str
    used_fraction: float
    resets_at: str | None


class HarnessUsage(ContractModel):
    harness: HarnessId
    meters: list[UsageMeter]


class TokenUsage(ContractModel):
    """harness-bridge's `TurnUsage` of one turn, or the sums over a thread's turns; `cost_usd` None: no cost reported."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        costs = [cost for cost in (self.cost_usd, other.cost_usd) if cost is not None]
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=sum(costs) if costs else None,
        )


@dataclass(frozen=True)
class ImageRef:
    """An image the user attaches to a message: its bytes and MIME type."""

    mime_type: str
    data: bytes


class _Session(ContractModel):
    """harness-bridge's `SessionSummary`."""

    id: ThreadId
    harness: HarnessId
    model: str
    thinking: str | None
    workspace: str
    title: str | None
    created_at: str
    updated_at: str
    status: Literal["idle", "running", "failed"]
    archived: bool
    pinned: bool
    parent: ThreadId | None = None
    harness_session_id: str | None = None


class _ResyncResult(ContractModel):
    """harness-bridge's `resyncNative` answer."""

    appended_entries: NonNegativeInt


class _Dialog(ContractModel):
    request_id: str


class _SearchMatch(ContractModel):
    session: ThreadId
    snippet: str
    item: str | None = None


class _SessionPage(ContractModel):
    items: list[_Session]
    next_cursor: Cursor | None


class _TranscriptPage(ContractModel):
    items: list[Item]
    next_cursor: Cursor | None


class _TurnResult(ContractModel):
    """harness-bridge's `TurnResult`; only a completed turn carries `usage`."""

    status: Literal["completed", "interrupted", "failed"]
    usage: TokenUsage | None = None


@dataclass(frozen=True)
class _PendingContext:
    context_id: str
    label: str
    text: str


# Context `inject_context` gave each thread, sent with its next turn.
_pending_context: dict[ThreadId, list[_PendingContext]] = {}
# The usage each ended turn counts with, None for a turn that counts nothing; an ended turn's result never changes.
_turn_usage: dict[str, TokenUsage | None] = {}


def _error(code: object, message: str, capability: object = None, status: int | None = None) -> Exception:
    """The client's exception for harness-bridge error *code*."""
    status = status or ERROR_STATUS.get(str(code), UNKNOWN_ERROR_STATUS)
    if code == "not_found":
        return ThreadNotFound(message)
    if code == "unavailable":
        return EngineUnavailable(message)
    if code == "unsupported":
        return CapabilityUnsupported(status, message, capability if isinstance(capability, str) else None)
    return EngineRejected(status, message, code if isinstance(code, str) else None)


def _rejection(exc: pi_host.PiHostRejected) -> Exception:
    """pi-host's refusal `{error: {code, message, capability?}}` as the client's exception."""
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    if not isinstance(error, dict):
        return EngineRejected(exc.status, str(exc))
    message = str(error.get("message") or exc)
    return _error(error.get("code"), message, error.get("capability"), exc.status)


async def _request(
    method: str, path: str, *, json: JsonValue = None, params: dict[str, str] | None = None, timeout: float = TIMEOUT_SECONDS
) -> httpx.Response:
    """One request to pi-host's engine routes, its failures as the client's exceptions."""
    try:
        return await pi_host._send(method, path, json=json, params=params, timeout=timeout)
    except pi_host.PiHostUnavailable as exc:
        raise EngineUnavailable(str(exc)) from exc
    except pi_host.PiHostRejected as exc:
        raise _rejection(exc) from exc


async def _call(method: str, *args: JsonValue, timeout: float = TIMEOUT_SECONDS) -> JsonValue:
    """Run the engine's *method* with *args* through pi-host and return its `result`."""
    body: JsonValue = {"method": method, "args": list(args)}
    response = await _request("POST", "/engine/call", json=body, timeout=timeout)
    try:
        answer = response.json()
    except ValueError as exc:
        raise EngineBadResponse(f"{LABEL} {method} answered no JSON") from exc
    if not isinstance(answer, dict) or "result" not in answer:
        raise EngineBadResponse(f"{LABEL} {method} answered without `result`")
    return answer["result"]


@cache
def _adapter[Result](result: type[Result]) -> TypeAdapter[Result]:
    return TypeAdapter(result)


async def _call_as[Result](result: type[Result], method: str, *args: JsonValue, timeout: float = TIMEOUT_SECONDS) -> Result:
    """`_call` with its result validated as *result*, `EngineBadResponse` naming the first bad field otherwise."""
    return _validated(result, await _call(method, *args, timeout=timeout), method)


def _validated[Result](result: type[Result], value: JsonValue, method: str) -> Result:
    """*value* as *result*, `EngineBadResponse` naming *method* and the first bad field otherwise."""
    try:
        return _adapter(result).validate_python(value)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "<root>"
        raise EngineBadResponse(f"{LABEL} {method}: field `{field}` {first['msg'].lower()}") from exc


async def _has_pending_dialog(thread_id: ThreadId) -> bool:
    """Whether an extension dialog waits for the user; a harness without dialogs never has one."""
    try:
        dialogs = await _call_as(list[_Dialog], "pendingDialogs", thread_id)
    except CapabilityUnsupported:
        return False
    return bool(dialogs)


async def _is_waiting(session: _Session) -> bool:
    # A dialog only waits inside a running turn: asking an idle thread would double a list's engine calls.
    return session.status == "running" and await _has_pending_dialog(session.id)


async def _thread_summary(session: _Session) -> ThreadSummary:
    is_waiting = await _is_waiting(session)
    _directory.put(session, is_waiting)
    return _summary_of(session, is_waiting)


def _summary_of(session: _Session, is_waiting: bool) -> ThreadSummary:
    return ThreadSummary(
        thread_id=session.id,
        title=session.title,
        cwd=session.workspace,
        harness=session.harness,
        model=ModelRef(harness=session.harness, model=session.model, thinking=session.thinking),
        created_at=session.created_at,
        updated_at=session.updated_at,
        status="waiting" if is_waiting else session.status,
        archived=session.archived,
        pinned=session.pinned,
        parent_thread_id=session.parent,
        harness_session_id=session.harness_session_id,
    )


async def harnesses() -> list[Harness]:
    return await _call_as(list[Harness], "harnesses")


@dataclass(frozen=True)
class SessionHandling:
    """What the engine does with session files on disk, from its harness catalog.

    `imports_sessions`: some harness declares `importSessions` (t3); without it the engine lists them itself (Pi).
    """

    imports_sessions: bool
    resyncs_sessions: bool


# The last catalog read's answer; None before the first read. A failed read keeps it: the engine's kind does not
# change across a pi-host restart, and routes must not flip between listing modes while a sweep reads.
_session_handling: SessionHandling | None = None


async def read_session_handling() -> SessionHandling:
    """Read the catalog's session handling and keep it; a failed read escapes and leaves the kept one."""
    global _session_handling
    capabilities = {capability for harness in await harnesses() for capability in harness.capabilities}
    _session_handling = SessionHandling(
        imports_sessions="importSessions" in capabilities, resyncs_sessions="resyncSessions" in capabilities
    )
    return _session_handling


def lists_sessions_itself() -> bool:
    """Whether the last read catalog showed an engine that lists sessions on disk instead of importing them."""
    return _session_handling is not None and not _session_handling.imports_sessions


CODING_ROLE = "coding"
"""The interactive coding role: tools, extensions and the gateway a Pi tab thread runs with."""


async def create_thread(
    cwd: Path, deviations: Deviations, role: str = CODING_ROLE, title: str | None = None
) -> ThreadSummary:
    """A new thread in *cwd* of role file *role*, on what the places resolve with *deviations*.

    pi-host's `role: null` is the empty definition (no tools, no extensions, no gateway), never what a user's thread
    wants, so it is never sent.
    """
    request: dict[str, JsonValue] = {"role": role, "workspace": str(cwd), "deviations": deviations.as_json()}
    if title is not None:
        request["title"] = title
    session = await _call_as(_Session, "createSession", request, timeout=HARNESS_TIMEOUT_SECONDS)
    return await _thread_summary(session)


PlaceName = Literal["global", "role", "project", "thread"]


class PlaceSource(ContractModel):
    """harness-bridge's `PlaceSource`: a layer read; `name` for a role, `commit` for a project place.

    The `thread` place is the thread's deviations, read from no file: it has no `path`.
    """

    place: PlaceName
    path: str | None = None
    name: str | None = None
    commit: str | None = None


class ProvenanceEntry(ContractModel):
    """harness-bridge's `ProvenanceEntry`: the layer that set a value (`from`), and the one that hid it."""

    field: str
    item: str | None = None
    from_: PlaceSource = Field(alias="from")
    hidden_by: PlaceSource | None = None


class ThreadDefaults(ContractModel):
    """What a thread runs on."""

    harness: HarnessId
    model: str
    thinking: str | None


class Resolution(ThreadDefaults):
    """pi-host's resolve answer: what a thread runs on and where each value comes from; `version` is opaque.

    `worktree`: the resolved place asks for a workspace of its own (contract places-worktree); a pi-host that does
    not answer it yet asks for none.
    """

    server_tools: dict[str, list[str]]
    worktree: bool = False
    provenance: list[ProvenanceEntry]
    layers: list[PlaceSource]
    version: str

    def place_of(self, field: str) -> PlaceName | None:
        """The layer (`global`, `role`, `project`, `thread`) that set the single value *field*; None when none did."""
        return next((entry.from_.place for entry in self.provenance if entry.field == field and entry.item is None), None)


class NewThreadDefaults(ThreadDefaults):
    """A new thread's harness, model and thinking, and the layer that set the model.

    The launcher lets the user's most recently used model override a global or role default, never a project's.
    """

    model_place: PlaceName | None


async def resolve(cwd: Path, role: str, deviations: Deviations | None = None) -> Resolution:
    """What a thread of *role* in *cwd* resolves to with *deviations*; a bad place or role file is `EngineRejected` 400."""
    body: dict[str, JsonValue] = {"workspace": str(cwd), "role": role}
    if deviations is not None:
        body["deviations"] = deviations.as_json()
    response = await _request("POST", "/engine/resolve", json=body, timeout=HARNESS_TIMEOUT_SECONDS)
    try:
        answer = response.json()
    except ValueError as exc:
        raise EngineBadResponse(f"{LABEL} resolve answered no JSON") from exc
    return _validated(Resolution, answer, "resolve")


IMPORT_ROLE = CODING_ROLE
"""The role an imported Pi session continues with: the interactive coding role, as a new Pi tab thread gets."""


async def import_session(file: Path) -> ThreadSummary:
    """A continuable thread from the Pi-format session *file* (left untouched)."""
    request: dict[str, JsonValue] = {"harness": "pi-bare", "path": str(file.resolve()), "role": IMPORT_ROLE}
    session = await _call_as(_Session, "importNative", request, timeout=HARNESS_TIMEOUT_SECONDS)
    return await _thread_summary(session)


async def resync_thread(thread_id: ThreadId) -> int:
    """Append the entries an imported thread's original file got since its import (contract engine-resync); their count.

    Refused as `EngineRejected` with code `conflict` while the thread runs or once it holds entries its original lacks.
    """
    result = await _call_as(_ResyncResult, "resyncNative", thread_id, timeout=HARNESS_TIMEOUT_SECONDS)
    return result.appended_entries


async def get_thread(thread_id: ThreadId) -> ThreadSummary:
    return await _thread_summary(await _call_as(_Session, "getSession", thread_id))


async def _thread_or_none(thread_id: ThreadId) -> ThreadSummary | None:
    try:
        return await get_thread(thread_id)
    except ThreadNotFound:
        return None


class _Directory:
    """The summaries of the threads lists asked for, in memory: each fetched once, the all-threads event stream keeps them current.

    - A repeated thread list then costs no engine call. Asking `getSession` per thread on every list made each list hundreds
      of calls, and the reloads after a backend restart queued them in pi-host until other calls timed out
    - Lazy on purpose: the engine's paged `list` asks a run projection per listed thread, so filling every thread (hidden
      factory threads included) made thousands of engine calls per backend worker after each restart
    - The stream is opened before any fetch, so no change between the two is lost; an event outranks a fetch still in flight
    - A broken stream reconnects and forgets everything, since changes in between are lost; until then lists answer from
      the last state
    """

    def __init__(self) -> None:
        self.sessions: dict[ThreadId, _Session] = {}
        self.waiting: set[ThreadId] = set()
        self.absent: set[ThreadId] = set()
        self.fetching: dict[ThreadId, asyncio.Future[None]] = {}
        self.slots = asyncio.Semaphore(LIST_CONCURRENCY)
        self.ready = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    def put(self, session: _Session, is_waiting: bool) -> None:
        if self.task is None:
            return
        self.sessions[session.id] = session
        self.absent.discard(session.id)
        if is_waiting:
            self.waiting.add(session.id)
        else:
            self.waiting.discard(session.id)

    def forget(self) -> None:
        self.sessions.clear()
        self.waiting.clear()
        self.absent.clear()

    def summary(self, thread_id: ThreadId) -> ThreadSummary | None:
        session = self.sessions.get(thread_id)
        return None if session is None else _summary_of(session, thread_id in self.waiting)

    async def ensure(self, thread_ids: list[ThreadId]) -> None:
        """Fetches the ids not known yet; a fetch another list started is awaited, not repeated."""
        unknown = [thread_id for thread_id in thread_ids if thread_id not in self.sessions and thread_id not in self.absent]
        await asyncio.gather(*(self._fetch_once(thread_id) for thread_id in dict.fromkeys(unknown)))

    async def _fetch_once(self, thread_id: ThreadId) -> None:
        if thread_id in self.sessions or thread_id in self.absent:  # fetched since `ensure` looked
            return None
        if (pending := self.fetching.get(thread_id)) is not None:
            return await asyncio.shield(pending)
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.fetching[thread_id] = done
        try:
            async with self.slots:
                session = await _call_as(_Session, "getSession", thread_id)
                is_waiting = await _is_waiting(session)
            if thread_id not in self.sessions:  # an event that arrived meanwhile is newer
                self.put(session, is_waiting)
            done.set_result(None)
        except ThreadNotFound:
            self.absent.add(thread_id)
            done.set_result(None)
        except BaseException as exc:
            done.set_exception(exc)
            done.exception()  # retrieved: a waiting list re-raises it, an unobserved one must not warn
            raise
        finally:
            self.fetching.pop(thread_id, None)

    def _apply(self, event: Event) -> None:
        thread_id = event.get("session")
        if not isinstance(thread_id, str):
            return
        match event.get("type"):
            case "session.updated":
                session = TypeAdapter(_Session).validate_python(event.get("summary"))
                self.put(session, session.status == "running" and thread_id in self.waiting)
            case "session.deleted":
                self.sessions.pop(thread_id, None)
                self.waiting.discard(thread_id)
                self.absent.add(thread_id)
            case "dialog.requested":
                self.waiting.add(thread_id)
            case "dialog.ended" | "turn.ended":
                self.waiting.discard(thread_id)

    async def _run(self) -> None:
        while True:
            try:
                stream = await open_all_events()
                try:
                    self.forget()
                    self.ready.set()
                    async for event in stream:
                        self._apply(event)
                finally:
                    await stream.aclose()
            except asyncio.CancelledError:
                raise
            except (EngineUnavailable, EngineRejected, EngineBadResponse, ValidationError) as exc:
                log.warning("Thread directory lost the engine, reconnecting in %.0f s: %s", DIRECTORY_RETRY_SECONDS, exc)
            await asyncio.sleep(DIRECTORY_RETRY_SECONDS)

    async def wait_ready(self) -> None:
        try:
            await asyncio.wait_for(self.ready.wait(), TIMEOUT_SECONDS)
        except TimeoutError as exc:
            raise EngineUnavailable(f"{LABEL} thread events are not connected after {TIMEOUT_SECONDS:.0f} s") from exc


_directory = _Directory()


def start_directory() -> None:
    """Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before."""
    if _directory.task is None:
        _directory.ready = asyncio.Event()  # bound to the running loop on first use
        _directory.slots = asyncio.Semaphore(LIST_CONCURRENCY)
        _directory.task = asyncio.create_task(_directory._run(), name="engine-thread-directory")


async def stop_directory() -> None:
    task, _directory.task = _directory.task, None
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    _directory.forget()


async def list_threads(thread_ids: Iterable[ThreadId]) -> list[ThreadSummary]:
    """The summaries of *thread_ids* in their order, unknown ids left out; from the directory once it runs."""
    ids = list(thread_ids)
    if _directory.task is None:
        return await _list_each(ids)
    await _directory.wait_ready()
    await _directory.ensure(ids)
    summaries = (_directory.summary(thread_id) for thread_id in ids)
    return [summary for summary in summaries if summary is not None]


async def _list_each(thread_ids: list[ThreadId]) -> list[ThreadSummary]:
    """The summaries of *thread_ids* asked one `getSession` each, a bounded number at once."""
    slots = asyncio.Semaphore(LIST_CONCURRENCY)

    async def bounded(thread_id: ThreadId) -> ThreadSummary | None:
        async with slots:
            return await _thread_or_none(thread_id)

    summaries = await asyncio.gather(*(bounded(thread_id) for thread_id in thread_ids))
    return [summary for summary in summaries if summary is not None]


async def list_sessions() -> list[ThreadSummary]:
    """Every session the engine lists, of any user, newest first; `status` never says `waiting` (no dialog is asked)."""
    summaries: list[ThreadSummary] = []
    cursor: Cursor | None = None
    while True:
        options: dict[str, JsonValue] = {} if cursor is None else {"cursor": cursor}
        page = await _call_as(_SessionPage, "list", options)
        summaries.extend(_summary_of(session, is_waiting=False) for session in page.items)
        cursor = page.next_cursor
        if cursor is None:
            return summaries


async def search_threads(thread_ids: Iterable[ThreadId], query: str) -> list[ThreadSearchResult]:
    """The hits of *query* among *thread_ids*, threads in the engine's order."""
    wanted = set(thread_ids)
    matches = await _call_as(list[_SearchMatch], "search", query)
    hits_by_thread: dict[ThreadId, list[SearchHit]] = {}
    for match in matches:
        if match.session not in wanted:
            continue
        hits = hits_by_thread.setdefault(match.session, [])
        ordinal = sum(hit.item_id == match.item for hit in hits)
        hits.append(SearchHit(item_id=match.item, ordinal=ordinal, snippet=match.snippet))
    return [ThreadSearchResult(thread_id=thread_id, hits=hits) for thread_id, hits in hits_by_thread.items()]


async def set_archived(thread_id: ThreadId, archived: bool) -> None:
    await _call("archive", thread_id, archived)


async def set_pinned(thread_id: ThreadId, pinned: bool) -> None:
    await _call("pin", thread_id, pinned)


async def delete_thread(thread_id: ThreadId) -> None:
    await _call("deleteSession", thread_id, timeout=HARNESS_TIMEOUT_SECONDS)


def _context_reference(context: _PendingContext) -> str:
    return f"[{context.label}]({CONTEXT_REFERENCE_PREFIX}{context.context_id})"


async def send(thread_id: ThreadId, text: str, images: Iterable[ImageRef] = (), mode: SendMode = "prompt") -> None:
    """Send a user message; context injected since the last turn travels with it and is referenced in its text."""
    pending = list(_pending_context.get(thread_id, []))
    references = [_context_reference(context) for context in pending]
    message_text = "\n\n".join([text, *references]) if references else text
    image_contents: list[JsonValue] = [
        {"type": "image", "mimeType": image.mime_type, "data": base64.b64encode(image.data).decode()} for image in images
    ]
    turn_input: dict[str, JsonValue] = {
        "message": [{"type": "text", "text": message_text}, *image_contents],
        "delivery": DELIVERY_BY_MODE[mode],
    }
    if pending:
        turn_input["context"] = [{"label": context.label, "text": context.text} for context in pending]
    await _call("send", thread_id, turn_input, timeout=HARNESS_TIMEOUT_SECONDS)
    remaining = [context for context in _pending_context.pop(thread_id, []) if context not in pending]
    if remaining:
        _pending_context[thread_id] = remaining


async def interrupt(thread_id: ThreadId) -> None:
    await _call("interrupt", thread_id)


async def set_model(thread_id: ThreadId, model: ModelRef) -> None:
    """Switch the thread's model and thinking level from its next turn; the harness cannot change."""
    session = await _call_as(_Session, "getSession", thread_id)
    if model.harness != session.harness:
        message = f"thread {thread_id} runs on harness {session.harness!r}, cannot switch to {model.harness!r}"
        raise EngineRejected(ERROR_STATUS["invalid_input"], message, "invalid_input")
    change: dict[str, JsonValue] = {"model": model.model}
    if model.thinking is not None:
        change["thinking"] = model.thinking
    await _call("setModel", thread_id, change, timeout=HARNESS_TIMEOUT_SECONDS)


async def command(thread_id: ThreadId, name: str, args: str) -> None:
    """Run harness command *name* (without its slash); its effects arrive as events."""
    await _call("runCommand", thread_id, {"name": name, "args": args}, timeout=HARNESS_TIMEOUT_SECONDS)


async def commands(thread_id: ThreadId) -> list[HarnessCommand]:
    return await _call_as(list[HarnessCommand], "commands", thread_id)


async def answer_dialog(thread_id: ThreadId, dialog_id: str, answer: JsonValue) -> None:
    """Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's."""
    dialogs = await _call_as(list[_Dialog], "pendingDialogs", thread_id)
    if all(dialog.request_id != dialog_id for dialog in dialogs):
        raise EngineRejected(ERROR_STATUS["not_found"], f"no dialog {dialog_id} is pending on thread {thread_id}", "not_found")
    await _call("answerDialog", dialog_id, answer)


async def inject_context(thread_id: ThreadId, text: str, label: str = DEFAULT_CONTEXT_LABEL) -> None:
    """Context the thread's next turn sees beside its message, not as user text.

    - Refused up front (`CapabilityUnsupported`) when the thread's harness cannot take context, so no `send` inherits it
    """
    session = await _call_as(_Session, "getSession", thread_id)
    harness = next((harness for harness in await harnesses() if harness.id == session.harness), None)
    if harness is None or "contextInjection" not in harness.capabilities:
        message = f"harness {session.harness!r} of thread {thread_id} takes no injected context"
        raise CapabilityUnsupported(ERROR_STATUS["unsupported"], message, "contextInjection")
    context = _PendingContext(context_id=uuid.uuid4().hex, label=label, text=text)
    _pending_context.setdefault(thread_id, []).append(context)


async def items(thread_id: ThreadId) -> list[Item]:
    """The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON."""
    # No limit: the engine rebuilds the whole transcript for every page, 10 pages of a long thread took 4.5 s instead of 0.5 s
    return (await _call_as(_TranscriptPage, "transcript", thread_id)).items


def without_unread_output(items: list[Item]) -> list[Item]:
    """*items* with the output of Pi extension records no view reads emptied: most of a long thread's bytes.

    - Emptied: every `pi.entry/*` (extension state, e.g. the pruner's index) and each `pi.widget/*` snapshot a later one replaced
    - Kept whole: a widget's latest snapshot, and every `_REPLY_WIDGET`, which the subagent roster finds by its request id
    - The items themselves stay: folds name their range by item id
    """
    names = {item["callId"]: str(item["name"]) for item in items if item["type"] == "tool_call"}
    results = [item for item in items if item["type"] == "tool_result"]
    latest_call_ids = {names.get(item["callId"]): item["callId"] for item in results}

    def is_unread(item: Item) -> bool:
        name = names.get(item["callId"], "") if item["type"] == "tool_result" else ""
        is_replaced = name.startswith("pi.widget/") and name != _REPLY_WIDGET and latest_call_ids[name] != item["callId"]
        return name.startswith("pi.entry/") or is_replaced

    return [{**item, "output": ""} if is_unread(item) else item for item in items]


async def context_usage(thread_id: ThreadId) -> JsonValue:
    """The thread's context fill as harness-bridge's `ContextUsage` JSON."""
    return await _call("contextUsage", thread_id)


async def checkpoints(thread_id: ThreadId) -> list[Checkpoint]:
    """The checkpoints the thread can return to, oldest first."""
    return await _call_as(list[Checkpoint], "checkpoints", thread_id)


async def fork(thread_id: ThreadId, checkpoint_id: str) -> ThreadSummary:
    """A new thread continuing *thread_id* from *checkpoint_id*; the caller registers it to its user."""
    session = await _call_as(_Session, "fork", thread_id, checkpoint_id, timeout=HARNESS_TIMEOUT_SECONDS)
    return await _thread_summary(session)


async def rewind(thread_id: ThreadId, checkpoint_id: str, restore_files: bool) -> None:
    """Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too."""
    if restore_files:
        await _call("rewind", thread_id, checkpoint_id, timeout=HARNESS_TIMEOUT_SECONDS)
        return
    await _call("rewind", thread_id, checkpoint_id, {"restoreFiles": False}, timeout=HARNESS_TIMEOUT_SECONDS)


async def pending_messages(thread_id: ThreadId) -> list[PendingMessage]:
    """The messages waiting for delivery, oldest first."""
    return await _call_as(list[PendingMessage], "pendingMessages", thread_id)


async def remove_turn(thread_id: ThreadId, turn: str, dry_run: bool, restore_files: bool) -> list[str]:
    """Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them."""
    options: dict[str, JsonValue] = {"dryRun": dry_run, "restoreFiles": restore_files}
    return await _call_as(list[str], "removeTurn", thread_id, turn, options, timeout=HARNESS_TIMEOUT_SECONDS)


async def context_breakdown(thread_id: ThreadId) -> ContextBreakdown:
    return await _call_as(ContextBreakdown, "contextBreakdown", thread_id)


async def harness_usage() -> list[HarnessUsage]:
    """The subscription meters of every harness that declares `usage`; the others are left out."""
    metered = [harness.id for harness in await harnesses() if "usage" in harness.capabilities]
    meters = await asyncio.gather(*(_call_as(list[UsageMeter], "usage", harness_id) for harness_id in metered))
    metered_meters = zip(metered, meters, strict=True)
    return [HarnessUsage(harness=harness_id, meters=harness_meters) for harness_id, harness_meters in metered_meters]


async def _ended_turn_usage(turn_id: str) -> TokenUsage | None:
    """What an ended turn counts: a completed turn's usage, None for one without usage, interrupted or failed."""
    if turn_id not in _turn_usage:
        result = await _call_as(_TurnResult, "awaitTurn", turn_id)
        _turn_usage[turn_id] = result.usage if result.status == "completed" else None
    return _turn_usage[turn_id]


async def thread_usage(thread_id: ThreadId) -> TokenUsage:
    """The token and cost sums over the thread's ended turns."""
    session, transcript = await asyncio.gather(_call_as(_Session, "getSession", thread_id), items(thread_id))
    turn_ids = list(dict.fromkeys(str(item["turn"]) for item in transcript))
    if session.status == "running":
        turn_ids = turn_ids[:-1]
    slots = asyncio.Semaphore(USAGE_CONCURRENCY)

    async def bounded(turn_id: str) -> TokenUsage | None:
        async with slots:
            return await _ended_turn_usage(turn_id)

    usages = await asyncio.gather(*(bounded(turn_id) for turn_id in turn_ids))
    return sum((usage for usage in usages if usage is not None), TokenUsage())


async def image(image_id: str, mime_type: str) -> bytes:
    """The bytes of a transcript image; *mime_type* is its `ImageRef`'s, an unknown image raises `ThreadNotFound`."""
    response = await _request("GET", f"/engine/images/{quote(image_id, safe='')}", params={"mime": mime_type})
    return response.content


def _event(frame: str | bytes) -> Event:
    """One socket frame as an `EngineEvent`, an error frame raised as the client's exception."""
    try:
        event = json.loads(frame)
    except ValueError as exc:
        raise EngineBadResponse(f"{LABEL} events sent a frame that is no JSON") from exc
    if not isinstance(event, dict):
        raise EngineBadResponse(f"{LABEL} events sent a frame that is no object")
    if event.get("type") == "error":
        error = event.get("error") if isinstance(event.get("error"), dict) else {}
        raise _error(error.get("code"), str(error.get("message") or "engine event stream failed"), error.get("capability"))
    if not isinstance(event.get("cursor"), str):
        raise EngineBadResponse(f"{LABEL} events sent an event without `cursor`")
    return event


def _connection_failure(exc: Exception) -> str:
    """A short reason for a failed event socket: an HTTP status or the error's kind, never its URL."""
    if isinstance(exc, InvalidStatus):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


async def _connect_events(scope: dict[str, str], cursor: Cursor | None) -> ClientConnection:
    """pi-host's event socket for *scope* (`session` or `all`), from after *cursor* when given.

    - A cursor travels in the first frame (contract engine-events-resume): in the URL a long thread's cursor makes
      pi-host answer 431. Errors name neither URL nor cursor, they reach the browser as the thread's error
    """
    query = scope | ({"resume": "1"} if cursor is not None else {})
    url = "ws" + pi_host.base_url().removeprefix("http") + "/engine/events?" + urlencode(query)
    try:
        headers = {"Authorization": f"Bearer {pi_host.token()}"}
    except pi_host.PiHostUnavailable as exc:
        raise EngineUnavailable(f"{LABEL} events: pi-host has no token, is it running?") from exc
    try:
        socket = await connect(url, additional_headers=headers, max_size=None, compression=None, proxy=None)
    except (OSError, WebSocketException, TimeoutError) as exc:
        raise EngineUnavailable(f"{LABEL} events refused the connection ({_connection_failure(exc)})") from exc
    if cursor is None:
        return socket
    try:
        await socket.send(json.dumps({"type": "resume", "from": cursor}))
    except ConnectionClosed as exc:
        await socket.close()
        raise EngineUnavailable(f"{LABEL} events closed before the resume ({_connection_failure(exc)})") from exc
    return socket


async def _socket_events(socket: ClientConnection, source: str) -> AsyncIterator[Event]:
    """The socket's frames as events until it closes; *source* names the stream in errors."""
    async with socket:
        try:
            async for frame in socket:
                yield _event(frame)
        except ConnectionClosedError as exc:
            close_code = exc.rcvd.code if exc.rcvd is not None else "none"
            raise EngineUnavailable(f"{LABEL} events of {source} broke off (close code {close_code})") from exc


async def events(thread_id: ThreadId, cursor: Cursor | None = None) -> AsyncIterator[Event]:
    """The thread's live `EngineEvent`s, each with its `cursor`: those after *cursor*, else from now on.

    - The stream ends when the engine closes it (after `session.deleted`); a refused cursor raises `EngineRejected`
      (410 `cursor_expired`, 400 `invalid_input`)
    """
    socket = await _connect_events({"session": thread_id}, cursor)
    async for event in _socket_events(socket, f"thread {thread_id}"):
        yield event


async def open_all_events(cursor: Cursor | None = None) -> AsyncIterator[Event]:
    """The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on.

    - A refused connection raises `EngineUnavailable` here, so a returned stream stands; iterate it at once, it owns
      the socket. A refused cursor raises `EngineRejected` (410 `cursor_expired`, 400 `invalid_input`) from the stream
    """
    socket = await _connect_events({"all": "1"}, cursor)
    return _socket_events(socket, "all threads")
