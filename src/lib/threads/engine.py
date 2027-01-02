"""The backend's client of the agent engine: starts, reads, steers and follows agent threads.

Nothing here checks that a thread or image belongs to the user: callers do.
"""

import asyncio
import base64
from collections.abc import AsyncIterator, Callable, Iterable
import contextlib
from dataclasses import dataclass
from functools import cache
import json
import logging
from pathlib import Path
from typing import Annotated, Literal, cast
from urllib.parse import quote, urlencode

import httpx
from pydantic import Field, JsonValue, SkipValidation, TypeAdapter, ValidationError
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, InvalidStatus, WebSocketException

from lib.foundation.upstream import (
    TIMEOUT_SECONDS,
    ContractModel,
    UpstreamContractError,
    UpstreamRequestFailed,
    UpstreamUnavailable,
)
from lib.model_access import genai_host
from lib.threads.thread_configs import AgentRef, Deviations, ThreadAgent

log = logging.getLogger(__name__)

LABEL = "engine"
# For calls that wait on the agent process instead of only reading.
HARNESS_TIMEOUT_SECONDS = 75.0
# Keeps a few lists under the HTTP pool's 100 connections: requests waiting for one block the event loop.
LIST_CONCURRENCY = 16
OPEN_TURN_WAIT_SECONDS = 2.0
DIRECTORY_RETRY_SECONDS = 2.0
# genai-host's HTTP status per error code, for errors that arrive on the event socket without one.
ERROR_STATUS = {
    "invalid_input": 400,
    "not_found": 404,
    "conflict": 409,
    "unsupported": 409,
    "cursor_expired": 410,
    "unavailable": 503,
    "outdated": 503,
    "client_outdated": 503,
    "unauthorized": 502,
}
UNKNOWN_ERROR_STATUS = 502

ThreadId = str
HarnessId = str
Cursor = str
Item = dict[str, JsonValue]
Event = dict[str, JsonValue]
SendMode = Literal["prompt", "steer", "followUp"]
InjectionOutcome = Literal["info", "success", "warning", "error"]
ThreadStatus = Literal["idle", "running", "waiting", "failed"]
Visibility = Literal["listed", "hidden"]
# A send to a thread in these states starts a turn; one to a running or waiting thread steers or queues.
TURN_STARTING_STATUSES: frozenset[ThreadStatus] = frozenset({"idle", "failed"})
DELIVERY_BY_MODE: dict[SendMode, str] = {"prompt": "send", "steer": "steer", "followUp": "queue"}


class EngineUnavailable(UpstreamUnavailable):
    """The engine, or genai-host in front of it, does not answer."""


class EngineUnreached(EngineUnavailable):
    """The request never got to genai-host, so it had no effect: it may be repeated."""


class EngineOutdated(EngineUnavailable):
    """The running engine is an older version that lacks the operation."""


class EngineBadResponse(UpstreamContractError):
    """The engine answered with a shape this client does not know."""


class EngineRejected(UpstreamRequestFailed):
    """The engine refused the request; the `reason` of a conflict is e.g. `running`, while a turn runs."""

    def __init__(self, status: int, message: str, code: str | None = None, reason: str | None = None) -> None:
        super().__init__(status, message, reason)
        self.code = code


class CapabilityUnsupported(EngineRejected):
    def __init__(self, status: int, message: str, capability: str | None) -> None:
        super().__init__(status, message, "unsupported")
        self.capability = capability


class ThreadNotFound(LookupError):
    """The engine knows no such thread, or not the turn, skill or image asked for."""


class ItemNotFound(LookupError):
    """The transcript holds no such item."""


class ModelRef(ContractModel, json_schema_serialization_defaults_required=True):
    harness: HarnessId
    model: str
    thinking: str | None = None


class Model(ContractModel):
    id: str
    label: str
    thinking_levels: list[str]
    context_window: int | None


class Harness(ContractModel):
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


class ThreadSummary(ContractModel, json_schema_serialization_defaults_required=True):
    thread_id: ThreadId
    title: str | None
    cwd: str
    harness: HarnessId
    model: ModelRef
    # Known only from the thread's record: `lib.threads.user_threads` fills both in. A role of None is `coding`
    role: str | None = None
    agent: ThreadAgent | None = None
    created_at: str
    updated_at: str
    status: ThreadStatus
    archived: bool
    pinned: bool
    is_read_only: bool = False
    visibility: Visibility = Field(default="listed", exclude=True)
    parent_thread_id: ThreadId | None = None
    # The harness's own id of the session, None until it started
    harness_session_id: str | None = None
    # Whether it started a factory wave: the thread routes fill it in
    is_supervisor: bool = False
    # When the user last read it, ISO 8601: `lib.threads.user_threads` fills it in for lists
    read_at: str | None = None
    imported: ImportedFrom | None = None


class SearchHit(ContractModel):
    """The *ordinal*th hit (0-based) within the item, if the engine names one."""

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


class SkillSummary(ContractModel):
    """A skill of the user's library, called as `$<name>`."""

    name: str
    description: str | None


class Skill(SkillSummary):
    """A whole skill; its relative paths refer to *directory*."""

    path: str
    directory: str
    content: str


class Checkpoint(ContractModel):
    """The thread's state once *turn* completed."""

    id: str
    turn: str
    at: str


class PendingMessage(ContractModel):
    """A message waiting for delivery; `queue` is a follow-up."""

    id: str
    delivery: Literal["steer", "queue"]
    text: str
    at: str


class _MessagePart(ContractModel):
    type: Literal["text", "image"]
    text: str = ""
    mime_type: str = ""
    data: str = ""


class MessageImage(ContractModel):
    """An image of a message, its bytes as base64."""

    mime_type: str
    data: str


class TakenBackMessage(ContractModel):
    text: str
    images: list[MessageImage]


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
    """Where the thread's context tokens go."""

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


class TokenUsage(ContractModel, json_schema_serialization_defaults_required=True):
    """The sums over a thread's turns; without a reported cost `cost_usd` is None."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None


@dataclass(frozen=True)
class ImageRef:
    mime_type: str
    data: bytes


class _Session(ContractModel):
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
    is_read_only: bool = False
    visibility: Visibility = "listed"
    parent: ThreadId | None = None
    harness_session_id: str | None = None


class _Dialog(ContractModel):
    request_id: str


class _SearchMatch(ContractModel):
    session: ThreadId
    snippet: str
    item: str | None = None


class _SessionPage(ContractModel):
    items: list[_Session]
    next_cursor: Cursor | None


class _StoredItems(ContractModel):
    # Parsed JSON needs no check of its values, which would copy a long transcript whole
    items: list[dict[str, SkipValidation[JsonValue]]]
    next_cursor: Cursor | None


TurnStatus = Literal["completed", "interrupted", "failed"]


@dataclass(frozen=True)
class TurnOutcome:
    status: TurnStatus
    # Why it failed
    message: str | None = None


class _InjectResult(ContractModel):
    turn: str | None = None  # None when the text started no turn and went into none


class SentOnce(ContractModel):
    """The turn a keyed message started; `is_repeat` when an earlier call with its key had started it."""

    turn: str
    is_repeat: bool


class _TurnResult(ContractModel):
    status: TurnStatus
    message: str | None = None


def _error(
    code: object, message: str, capability: object = None, status: int | None = None, conflict: object = None
) -> Exception:
    status = status or ERROR_STATUS.get(str(code), UNKNOWN_ERROR_STATUS)
    if code == "not_found":
        return ThreadNotFound(message)
    if code == "outdated":
        return EngineOutdated(message)
    if code == "unavailable":
        return EngineUnavailable(message)
    if code == "unsupported":
        return CapabilityUnsupported(status, message, capability if isinstance(capability, str) else None)
    reason = conflict if isinstance(conflict, str) else None
    return EngineRejected(status, message, code if isinstance(code, str) else None, reason)


def _rejection(exc: genai_host.GenaiHostRejected) -> Exception:
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    if not isinstance(error, dict):
        return EngineRejected(exc.status, str(exc))
    message = str(error.get("message") or exc)
    return _error(error.get("code"), message, error.get("capability"), exc.status, error.get("conflict"))


async def _request(
    method: str, path: str, *, json: JsonValue = None, params: dict[str, str] | None = None, timeout: float = TIMEOUT_SECONDS
) -> httpx.Response:
    try:
        return await genai_host.send_request(method, path, json=json, params=params, timeout=timeout)
    except genai_host.GenaiHostUnreached as exc:
        raise EngineUnreached(str(exc)) from exc
    except genai_host.GenaiHostUnavailable as exc:
        raise EngineUnavailable(str(exc)) from exc
    except genai_host.GenaiHostRejected as exc:
        raise _rejection(exc) from exc


async def _call(method: str, *args: JsonValue, timeout: float = TIMEOUT_SECONDS) -> JsonValue:
    """The result of the engine's *method*."""
    return _result(await _call_response(method, *args, timeout=timeout), method)


async def _call_response(method: str, *args: JsonValue, timeout: float = TIMEOUT_SECONDS) -> httpx.Response:
    body: JsonValue = {"method": method, "args": list(args)}
    return await _request("POST", "/engine/call", json=body, timeout=timeout)


def _result(
    response: httpx.Response, method: str, object_hook: Callable[[dict[str, JsonValue]], JsonValue] | None = None
) -> JsonValue:
    try:
        answer = response.json(object_hook=object_hook)
    except ValueError as exc:
        raise EngineBadResponse(f"{LABEL} {method} answered no JSON") from exc
    if not isinstance(answer, dict) or "result" not in answer:
        raise EngineBadResponse(f"{LABEL} {method} answered without `result`")
    return answer["result"]


@cache
def _adapter[Result](result: type[Result]) -> TypeAdapter[Result]:
    return TypeAdapter(result)


async def _call_as[Result](result: type[Result], method: str, *args: JsonValue, timeout: float = TIMEOUT_SECONDS) -> Result:
    return _validated(result, await _call(method, *args, timeout=timeout), method)


def _validated[Result](result: type[Result], value: JsonValue, method: str) -> Result:
    try:
        return _adapter(result).validate_python(value)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "<root>"
        raise EngineBadResponse(f"{LABEL} {method}: field `{field}` {first['msg'].lower()}") from exc


async def _has_pending_dialog(thread_id: ThreadId) -> bool:
    """Whether an extension dialog waits for the user."""
    try:
        dialogs = await _call_as(list[_Dialog], "pendingDialogs", thread_id)
    except CapabilityUnsupported:
        return False
    return bool(dialogs)


async def _is_waiting(session: _Session) -> bool:
    # A dialog only waits inside a running turn: an idle thread need not be asked
    return session.status == "running" and await _has_pending_dialog(session.id)


async def _thread_summary(session: _Session, read_since: int) -> ThreadSummary:
    """The summary of a session whose read began at the directory's change count *read_since*."""
    is_waiting = await _is_waiting(session)
    if not _directory.is_overtaken(session.id, read_since):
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
        is_read_only=session.is_read_only,
        visibility=session.visibility,
        parent_thread_id=session.parent,
        harness_session_id=session.harness_session_id,
    )


async def harnesses() -> list[Harness]:
    return await _call_as(list[Harness], "harnesses")


CODING_ROLE = "coding"


async def create_thread(
    cwd: Path,
    deviations: Deviations,
    role: str = CODING_ROLE,
    title: str | None = None,
    agent: ThreadAgent | None = None,
) -> ThreadSummary:
    """Start a thread in *cwd* with the settings its places, *role* and *agent* give, changed by *deviations*."""
    request: dict[str, JsonValue] = {"role": role, "workspace": str(cwd), "deviations": deviations.as_json()}
    if title is not None:
        request["title"] = title
    if agent is not None:
        request["agent"] = agent.ref_json()
    read_since = _directory.change_count
    session = await _call_as(_Session, "createSession", request, timeout=HARNESS_TIMEOUT_SECONDS)
    return await _thread_summary(session, read_since)


PlaceName = Literal["global", "role", "project", "agent", "thread"]


class PlaceSource(ContractModel):
    """A layer of settings that was read.

    - `global`, `role` and `project` have a `path`, a role also its `name`, a project its `commit`
    - `agent` has the agent's `id` and `version`, `thread` (the thread's own deviations) nothing more
    """

    place: PlaceName
    path: str | None = None
    name: str | None = None
    commit: str | None = None
    id: str | None = None
    version: str | None = None


class ProvenanceEntry(ContractModel):
    """The layer that set a value, and the one that hid it."""

    field: str
    item: str | None = None
    from_: PlaceSource = Field(alias="from")
    hidden_by: PlaceSource | None = None


class MissingLayerIssue(ContractModel):
    """A skill, connector or model alias the agent names is not available: it runs without it."""

    kind: Literal["missing"]
    layer: str
    name: str
    text: str


class SignInIssue(ContractModel):
    """A connector of the agent waits for `login` to be signed in."""

    kind: Literal["sign_in"]
    login: str
    text: str


class UnappliedFieldIssue(ContractModel):
    """A field of the agent has no effect here."""

    kind: Literal["unapplied"]
    field: str
    text: str


AgentIssue = Annotated[MissingLayerIssue | SignInIssue | UnappliedFieldIssue, Field(discriminator="kind")]


class AgentChoice(ContractModel):
    """An agent a thread can start with."""

    id: str
    version: str | None
    name: str
    description: str
    source: str
    origin: str | None
    issues: list[AgentIssue]


class ThreadDefaults(ContractModel):
    """What a thread runs on."""

    harness: HarnessId
    model: str
    thinking: str | None


class Resolution(ThreadDefaults):
    """What a thread runs on and where each value comes from; `issues` are those of its `agent`."""

    server_tools: dict[str, list[str]]
    # Whether the thread wants a worktree of its own. An older genai-host does not answer it
    worktree: bool = False
    provenance: list[ProvenanceEntry]
    layers: list[PlaceSource]
    version: str
    agent: ThreadAgent | None = None
    issues: list[AgentIssue] = Field(default_factory=list)

    def place_of(self, field: str) -> PlaceName | None:
        """The layer that set the single value *field*, None when none did."""
        return next((entry.from_.place for entry in self.provenance if entry.field == field and entry.item is None), None)


class NewThreadDefaults(ThreadDefaults):
    """What a new thread runs on, and the layer that set its model."""

    model_place: PlaceName | None


async def resolve(
    cwd: Path, role: str, deviations: Deviations | None = None, agent: AgentRef | None = None
) -> Resolution:
    """What a thread started with these would run on; starts nothing.

    A bad place, role or agent raises `EngineRejected` (400), an unknown agent `ThreadNotFound`.
    """
    body: dict[str, JsonValue] = {"workspace": str(cwd), "role": role}
    if deviations is not None:
        body["deviations"] = deviations.as_json()
    if agent is not None:
        body["agent"] = agent.ref_json()
    response = await _request("POST", "/engine/resolve", json=body, timeout=HARNESS_TIMEOUT_SECONDS)
    return _answer(Resolution, response, "resolve")


async def agents() -> list[AgentChoice]:
    """The agents a thread can start with, the owner's own first."""
    return _answer(list[AgentChoice], await _request("GET", "/engine/agents"), "agents")


async def skills() -> list[SkillSummary]:
    """The skills of the user's library, by name."""
    return _answer(list[SkillSummary], await _request("GET", "/engine/skills"), "skills")


async def skill(name: str) -> Skill | None:
    """The skill of the user's library."""
    if name in {".", ".."}:
        # As a path segment they would name another route: `quote` keeps dots, httpx resolves them
        return None
    try:
        response = await _request("GET", f"/engine/skills/{quote(name, safe='')}")
    except ThreadNotFound:
        return None
    return _answer(Skill, response, "skill")


def _answer[Result](result: type[Result], response: httpx.Response, method: str) -> Result:
    try:
        answer = response.json()
    except ValueError as exc:
        raise EngineBadResponse(f"{LABEL} {method} answered no JSON") from exc
    return _validated(result, answer, method)


async def get_thread(thread_id: ThreadId) -> ThreadSummary:
    read_since = _directory.change_count
    return await _thread_summary(await _call_as(_Session, "getSession", thread_id), read_since)


async def _thread_or_none(thread_id: ThreadId) -> ThreadSummary | None:
    try:
        return await get_thread(thread_id)
    except ThreadNotFound:
        return None


class _Directory:
    """The summaries of the threads asked for, each fetched once and then kept current by the engine's events."""

    def __init__(self) -> None:
        self.sessions: dict[ThreadId, _Session] = {}
        self.waiting: set[ThreadId] = set()
        self.absent: set[ThreadId] = set()
        # Orders reads against events: a read that a later change overtook must not be stored
        self.change_count = 0
        self.changed_at: dict[ThreadId, int] = {}
        self.forgotten_at = 0
        self.fetching: dict[ThreadId, asyncio.Future[None]] = {}
        self.slots = asyncio.Semaphore(LIST_CONCURRENCY)
        self.ready = asyncio.Event()
        self.has_connected = False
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

    def is_overtaken(self, thread_id: ThreadId, read_since: int) -> bool:
        """Whether the thread changed, or may have unseen, after the change count was *read_since*."""
        return self.changed_at.get(thread_id, self.forgotten_at) > read_since

    def forget(self) -> None:
        self.change_count += 1
        self.forgotten_at = self.change_count
        self.changed_at.clear()
        self.sessions.clear()
        self.waiting.clear()
        self.absent.clear()

    def summary(self, thread_id: ThreadId) -> ThreadSummary | None:
        session = self.sessions.get(thread_id)
        return None if session is None else _summary_of(session, thread_id in self.waiting)

    async def ensure(self, thread_ids: list[ThreadId]) -> None:
        """Fetch the threads not known yet."""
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
            while True:
                async with self.slots:
                    read_since = self.change_count
                    session = await _call_as(_Session, "getSession", thread_id)
                    is_waiting = await _is_waiting(session)
                if not self.is_overtaken(thread_id, read_since):
                    self.put(session, is_waiting)
                    break
                if thread_id in self.sessions or thread_id in self.absent:  # the event told us enough
                    break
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
            case _:
                return
        self.change_count += 1
        self.changed_at[thread_id] = self.change_count

    async def _run(self) -> None:
        while True:
            try:
                stream = await open_all_events()
                try:
                    self.forget()  # changes during the break are lost
                    self.ready.set()
                    self.has_connected = True
                    async for event in stream:
                        self._apply(event)
                finally:
                    self.ready.clear()
                    await stream.aclose()
            except asyncio.CancelledError:
                raise
            except (EngineUnavailable, EngineRejected, EngineBadResponse, ValidationError) as exc:
                log.warning("Thread directory lost the engine, reconnecting in %.0f s: %s", DIRECTORY_RETRY_SECONDS, exc)
            await asyncio.sleep(DIRECTORY_RETRY_SECONDS)

    async def wait_ready(self) -> None:
        """Wait for the event stream. In a long outage return with the last known state, or raise when there is none."""
        try:
            await asyncio.wait_for(self.ready.wait(), TIMEOUT_SECONDS)
        except TimeoutError as exc:
            if not self.has_connected:
                raise EngineUnavailable(f"{LABEL} thread events are not connected after {TIMEOUT_SECONDS:.0f} s") from exc


_directory = _Directory()


def start_directory() -> None:
    """Keep thread summaries in memory from now on, so that `list_threads` need not ask the engine for each."""
    if _directory.task is None:
        # New ones, as asyncio binds them to the loop that first waits on them
        _directory.ready = asyncio.Event()
        _directory.has_connected = False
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
    """The summaries of *thread_ids* in their order, unknown ids left out."""
    ids = list(thread_ids)
    if _directory.task is None:
        return await _list_each(ids)
    await _directory.wait_ready()
    await _directory.ensure(ids)
    summaries = (_directory.summary(thread_id) for thread_id in ids)
    return [summary for summary in summaries if summary is not None]


async def _list_each(thread_ids: list[ThreadId]) -> list[ThreadSummary]:
    slots = asyncio.Semaphore(LIST_CONCURRENCY)

    async def bounded(thread_id: ThreadId) -> ThreadSummary | None:
        async with slots:
            return await _thread_or_none(thread_id)

    summaries = await asyncio.gather(*(bounded(thread_id) for thread_id in thread_ids))
    return [summary for summary in summaries if summary is not None]


async def list_sessions() -> list[ThreadSummary]:
    """Every session the engine lists, of any user, newest first; one that waits for the user has status `running`."""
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
    matches = await _call_as(list[_SearchMatch], "search", query, {"sessions": [*sorted(wanted)]})
    hits_by_thread: dict[ThreadId, list[SearchHit]] = {}
    for match in matches:
        # An older engine ignores `sessions` and answers other users' threads too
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


async def rename_thread(thread_id: ThreadId, title: str) -> None:
    """Name the thread, also in its harness's own UI; a blank title is refused."""
    await _call("rename", thread_id, title)


async def require_deletable(thread_id: ThreadId) -> None:
    """Raise as `delete_thread` would now refuse, changing nothing."""
    await _call("requireDeletable", thread_id)


async def delete_thread(thread_id: ThreadId) -> None:
    await _call("deleteSession", thread_id, timeout=HARNESS_TIMEOUT_SECONDS)


async def send(thread_id: ThreadId, text: str, images: Iterable[ImageRef] = (), mode: SendMode = "prompt") -> str:
    """Send a user message and return the id of its turn."""
    turn_input: dict[str, JsonValue] = {"message": _user_content(text, images), "delivery": DELIVERY_BY_MODE[mode]}
    return await _call_as(str, "send", thread_id, turn_input, timeout=HARNESS_TIMEOUT_SECONDS)


async def send_once(thread_id: ThreadId, text: str, images: Iterable[ImageRef], message_key: str) -> SentOnce:
    """Send a user message to an idle thread unless it holds one with *message_key*; `EngineOutdated` when it knows no keys."""
    keyed_input: dict[str, JsonValue] = {"message": _user_content(text, images), "key": message_key}
    return await _call_as(SentOnce, "sendOnce", thread_id, keyed_input, timeout=HARNESS_TIMEOUT_SECONDS)


async def sent_turn(thread_id: ThreadId, message_key: str) -> str | None:
    """The turn `send_once` started with *message_key*, None while the thread holds no such message; `EngineOutdated` as there."""
    turn = await _call("sentTurn", thread_id, message_key)
    return None if turn is None else _validated(str, turn, "sentTurn")


def _user_content(text: str, images: Iterable[ImageRef]) -> list[JsonValue]:
    """A message as harness-bridge's `UserContent[]`."""
    image_contents: list[JsonValue] = [
        {"type": "image", "mimeType": image.mime_type, "data": base64.b64encode(image.data).decode()} for image in images
    ]
    return [{"type": "text", "text": text}, *image_contents]


async def inject(
    thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info", *, key: str | None = None
) -> str:
    """Give the agent *text* that is no user message, shown to the user as the line *summary*, and return its turn's id.

    - A running turn gets it between its steps, an idle thread starts one with it
    - With a *key* the call can be repeated: the thread gets one text per key. It returns once the thread holds the text, in a
      running turn only after its current step
    - The id is the latest turn's when the text got no turn of its own, such as on a repeat
    """
    context = _injected_context(text, summary, outcome, is_to_react=True)
    if key is not None:
        context["key"] = key
    result = await _call_as(_InjectResult, "injectContext", thread_id, context, timeout=HARNESS_TIMEOUT_SECONDS)
    return result.turn or await latest_turn(thread_id)


async def add_context(thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info") -> None:
    """`inject` that starts no turn: an idle thread's agent reads *text* with the next message."""
    context = _injected_context(text, summary, outcome, is_to_react=False)
    await _call("injectContext", thread_id, context, timeout=HARNESS_TIMEOUT_SECONDS)


def _injected_context(text: str, summary: str, outcome: InjectionOutcome, *, is_to_react: bool) -> dict[str, JsonValue]:
    source: dict[str, JsonValue] = {"kind": "consumer", "name": "gigachad"}
    return {"text": text, "summary": summary, "outcome": outcome, "source": source, "react": is_to_react}


async def latest_turn(thread_id: ThreadId) -> str:
    """The id of the thread's latest turn, also while it runs."""
    for item in reversed(await items(thread_id)):
        # Notices and status lines come after the conversation and can name an older turn or none
        if item["type"] not in ("notice", "status") and item["turn"]:
            return str(item["turn"])
    raise ThreadNotFound(f"thread {thread_id} has no turn")


async def turn_outcome(thread_id: ThreadId, turn_id: str) -> TurnOutcome | None:
    """How the turn ended, None while it is queued or the thread runs any turn.

    An unknown turn raises `ThreadNotFound` once the thread runs none.
    """
    try:
        async with asyncio.timeout(OPEN_TURN_WAIT_SECONDS):
            session = await _call_as(_Session, "getSession", thread_id)
            # genai-host keeps every `awaitTurn` open until the turn ends, also one given up here
            if session.status not in TURN_STARTING_STATUSES:
                return None
            result = await _call_as(_TurnResult, "awaitTurn", turn_id)
    except TimeoutError:
        return None
    return TurnOutcome(status=result.status, message=result.message)


async def interrupt(thread_id: ThreadId) -> None:
    await _call("interrupt", thread_id)


async def threads_with_subagents() -> set[ThreadId]:
    """The threads with a subagent queued, running, ended but not reported yet, or cancelled with its turn not ended yet."""
    path = "/tools/subagents/busy-threads"
    response = await _request("GET", path)
    return set(_validated(list[str], response.json(), path))


async def cancel_subagents(thread_id: ThreadId) -> None:
    """Cancel the thread's subagents; one whose turn still ends stays in `threads_with_subagents` until then."""
    await _request("POST", "/tools/subagents/cancel", params={"session": thread_id})


async def set_model(thread_id: ThreadId, model: ModelRef) -> None:
    """Switch the thread's model and thinking level from its next turn; another harness is refused."""
    session = await _call_as(_Session, "getSession", thread_id)
    if model.harness != session.harness:
        message = f"thread {thread_id} runs on harness {session.harness!r}, cannot switch to {model.harness!r}"
        raise EngineRejected(ERROR_STATUS["invalid_input"], message, "invalid_input")
    change: dict[str, JsonValue] = {"model": model.model}
    if model.thinking is not None:
        change["thinking"] = model.thinking
    await _call("setModel", thread_id, change, timeout=HARNESS_TIMEOUT_SECONDS)


async def command(thread_id: ThreadId, name: str, args: str) -> None:
    """Run harness command *name* (without its slash)."""
    await _call("runCommand", thread_id, {"name": name, "args": args}, timeout=HARNESS_TIMEOUT_SECONDS)


async def commands(thread_id: ThreadId) -> list[HarnessCommand]:
    return await _call_as(list[HarnessCommand], "commands", thread_id, timeout=HARNESS_TIMEOUT_SECONDS)


async def start_process(thread_id: ThreadId) -> None:
    """Start the thread's agent process unless it runs, so that the next message need not wait for it."""
    await commands(thread_id)  # the cheapest call for which the engine starts it


async def answer_dialog(thread_id: ThreadId, dialog_id: str, answer: JsonValue) -> None:
    """Answer an extension dialog; one not pending on this thread is refused (404)."""
    dialogs = await _call_as(list[_Dialog], "pendingDialogs", thread_id)
    if all(dialog.request_id != dialog_id for dialog in dialogs):
        raise EngineRejected(ERROR_STATUS["not_found"], f"no dialog {dialog_id} is pending on thread {thread_id}", "not_found")
    await _call("answerDialog", dialog_id, answer)


async def items(thread_id: ThreadId) -> list[Item]:
    """The whole stored transcript, oldest first."""
    # In one call: the engine rebuilds the whole transcript for every page
    response = await _call_response("transcript", thread_id)
    return await asyncio.to_thread(_stored_items, response)


def _stored_items(response: httpx.Response) -> list[Item]:
    """The items of the engine's answer. Meant for a thread: it lets others run while it parses."""

    def let_others_run(parsed: dict[str, JsonValue]) -> JsonValue:
        # Without a call back into Python the parser holds the interpreter's lock, and so the event loop, to its end
        return parsed

    method = "transcript"
    return _validated(_StoredItems, _result(response, method, let_others_run), method).items


def _without_unread_output(items: list[Item]) -> list[Item]:
    """*items* with the output of Pi extensions emptied that no view reads: their state and replaced widget snapshots."""
    names = {item["callId"]: str(item["name"]) for item in items if item["type"] == "tool_call"}
    results = [item for item in items if item["type"] == "tool_result"]
    latest_call_ids = {names.get(item["callId"]): item["callId"] for item in results}

    def is_unread(item: Item) -> bool:
        name = names.get(item["callId"], "") if item["type"] == "tool_result" else ""
        is_replaced = name.startswith("pi.widget/") and latest_call_ids[name] != item["callId"]
        return name.startswith("pi.entry/") or is_replaced

    # The items themselves stay: folds name their range by item id
    return [{**item, "output": ""} if is_unread(item) else item for item in items]


MAX_INLINE_OUTPUT_CHARS = 3_000
# Kept at each end of a longer output
KEPT_OUTPUT_CHARS = 1_000


class _OutputShortener:
    """Shortens the long tool outputs of one thread's items, which must come in transcript order.

    A result whose call it has not seen stays whole.
    """

    def __init__(self) -> None:
        self._shortened_calls: set[JsonValue] = set()

    def shorten(self, item: Item) -> Item:
        # Views show a nested call's output without opening it, and read a Pi extension's as JSON
        if item["type"] == "tool_call" and item.get("parentCallId") is None and not str(item["name"]).startswith("pi."):
            self._shortened_calls.add(item["callId"])
        if item["type"] != "tool_result" or item["callId"] not in self._shortened_calls or item.get("card") is not None:
            return item
        output = str(item["output"])
        if len(output) <= MAX_INLINE_OUTPUT_CHARS:
            return item
        left_out = len(output) - 2 * KEPT_OUTPUT_CHARS
        shortened = f"{output[:KEPT_OUTPUT_CHARS]}\n⋯ {left_out} characters left out ⋯\n{output[-KEPT_OUTPUT_CHARS:]}"
        return {**item, "output": shortened, "outputChars": len(output)}


async def with_short_outputs(thread_events: AsyncIterator[Event]) -> AsyncIterator[Event]:
    """One thread's events with long tool outputs shortened as in `transcript_page`."""
    shortener = _OutputShortener()
    async for event in thread_events:
        if event.get("type") in ("item.added", "item.updated"):
            yield {**event, "item": shortener.shorten(cast("Item", event["item"]))}
        else:
            yield event


TRANSCRIPT_PAGE_ITEMS = 200


@dataclass(frozen=True)
class EarlierItems:
    """What lies before a transcript page; `cursor` is the `before` that reads the next older one."""

    cursor: str
    tool_names: list[str]


@dataclass(frozen=True)
class TranscriptPage:
    items: list[Item]
    earlier: EarlierItems | None


def transcript_page(
    transcript: list[Item], before: str | None = None, *, since: str | None = None, whole: bool = False
) -> TranscriptPage:
    """The newest page of a thread's whole *transcript*, or the one ending before item *before*, as the browser gets it.

    - A long tool output is shortened and says its length in `outputChars`, output that no view reads is emptied
    - The page starts where a turn starts. *since* widens it back to that item unless it is gone, *whole* to the first one
    - The newest page opens with the earlier status lines that still show
    - An unknown *before* raises `ItemNotFound`
    """
    shortener = _OutputShortener()
    # Before the cut: what happens to a result depends on its call and on later results, also those of other pages
    items = [shortener.shorten(item) for item in _without_unread_output(transcript)]
    end = len(items)
    if before is not None:
        end = next((index for index, item in enumerate(items) if item["id"] == before), -1)
        if end < 0:
            raise ItemNotFound(before)
    start = 0 if whole else max(0, end - TRANSCRIPT_PAGE_ITEMS)
    if since is not None:
        start = next((index for index, item in enumerate(items[:start]) if item["id"] == since), start)
    while start > 0 and items[start - 1].get("turn") == items[start].get("turn"):
        start -= 1
    page = items[start:end]
    earlier = None
    if start > 0:
        tool_names = sorted({str(item["name"]) for item in items[:start] if item["type"] == "tool_call"})
        earlier = EarlierItems(cursor=str(items[start]["id"]), tool_names=tool_names)
    if before is None:
        earlier_status = {item["key"]: item for item in items[:start] if item["type"] == "status"}
        page = [*earlier_status.values(), *page]
    return TranscriptPage(page, earlier)


async def tool_output(thread_id: ThreadId, call_id: str) -> str | None:
    """The whole output of a call that has ended, None for any other call."""
    results = (item for item in await items(thread_id) if item["type"] == "tool_result" and item["callId"] == call_id)
    result = next(results, None)
    return None if result is None else str(result["output"])


async def context_usage(thread_id: ThreadId) -> JsonValue:
    return await _call("contextUsage", thread_id)


async def checkpoints(thread_id: ThreadId) -> list[Checkpoint]:
    """The checkpoints the thread can return to, oldest first."""
    return await _call_as(list[Checkpoint], "checkpoints", thread_id)


async def fork(thread_id: ThreadId, checkpoint_id: str) -> ThreadSummary:
    """A new thread continuing *thread_id* from *checkpoint_id*. It belongs to no user yet."""
    read_since = _directory.change_count
    session = await _call_as(_Session, "fork", thread_id, checkpoint_id, timeout=HARNESS_TIMEOUT_SECONDS)
    return await _thread_summary(session, read_since)


async def move_thread(thread_id: ThreadId, folder: Path, *, read_only: bool = False) -> ThreadSummary:
    """Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already.

    With *read_only* they cannot change the folder, else they can again.
    """
    options: list[JsonValue] = [{"readOnly": True}] if read_only else []
    read_since = _directory.change_count
    session = await _call_as(_Session, "moveSession", thread_id, str(folder), *options, timeout=HARNESS_TIMEOUT_SECONDS)
    return await _thread_summary(session, read_since)


async def pending_messages(thread_id: ThreadId) -> list[PendingMessage]:
    """The messages waiting for delivery, oldest first."""
    return await _call_as(list[PendingMessage], "pendingMessages", thread_id)


async def take_back_pending(thread_id: ThreadId, message_id: str) -> TakenBackMessage:
    """Remove a waiting message and return its content; one the agent took is refused (409)."""
    parts = await _call_as(list[_MessagePart], "takeBackPending", thread_id, message_id)
    images = [MessageImage(mime_type=part.mime_type, data=part.data) for part in parts if part.type == "image"]
    return TakenBackMessage(text="\n".join(part.text for part in parts if part.type == "text"), images=images)


async def steer_pending(thread_id: ThreadId, message_id: str) -> None:
    """Give a waiting follow-up to the running turn; one the agent took is refused (409)."""
    await _call("steerPending", thread_id, message_id)


async def remove_turn(thread_id: ThreadId, turn: str, restore_files: bool) -> list[str]:
    """Remove *turn* and every later one and return them oldest first; with *restore_files* the workspace returns too."""
    options: dict[str, JsonValue] = {"restoreFiles": restore_files}
    return await _call_as(list[str], "removeTurn", thread_id, turn, options, timeout=HARNESS_TIMEOUT_SECONDS)


async def context_breakdown(thread_id: ThreadId) -> ContextBreakdown:
    return await _call_as(ContextBreakdown, "contextBreakdown", thread_id)


async def thread_usage(thread_id: ThreadId) -> TokenUsage:
    """The token and cost sums over the thread's ended turns."""
    return await _call_as(TokenUsage, "sessionUsage", thread_id)


async def image(image_id: str, mime_type: str) -> bytes:
    """The bytes of a transcript image; an unknown one raises `ThreadNotFound`."""
    response = await _request("GET", f"/engine/images/{quote(image_id, safe='')}", params={"mime": mime_type})
    return response.content


def _event(frame: str | bytes) -> Event:
    """The event of a socket frame; an error frame is raised."""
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
    """A short reason that the browser may see: it names neither URL nor cursor."""
    if isinstance(exc, InvalidStatus):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


async def _connect_events(scope: dict[str, str], cursor: Cursor | None) -> ClientConnection:
    # The cursor travels in the first frame: a long thread's makes the URL too long for genai-host (431)
    query = scope | ({"resume": "1"} if cursor is not None else {})
    url = "ws" + genai_host.base_url().removeprefix("http") + "/engine/events?" + urlencode(query)
    try:
        headers = {"Authorization": f"Bearer {genai_host.token()}"}
    except genai_host.GenaiHostUnavailable as exc:
        raise EngineUnavailable(f"{LABEL} events: genai-host has no token, is it running?") from exc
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
    async with socket:
        try:
            async for frame in socket:
                yield _event(frame)
        except ConnectionClosedError as exc:
            close_code = exc.rcvd.code if exc.rcvd is not None else "none"
            raise EngineUnavailable(f"{LABEL} events of {source} broke off (close code {close_code})") from exc


async def events(thread_id: ThreadId, cursor: Cursor | None = None) -> AsyncIterator[Event]:
    """Connect to the thread's live events: those after *cursor*, else from now on. The stream ends once it is deleted.

    - A refused connection raises here, a refused cursor (`EngineRejected` 410 or 400) from the stream
    - Iterate the stream at once: only that closes its connection
    """
    socket = await _connect_events({"session": thread_id}, cursor)
    return _socket_events(socket, f"thread {thread_id}")


async def open_all_events(cursor: Cursor | None = None) -> AsyncIterator[Event]:
    """`events` of every thread at once."""
    socket = await _connect_events({"all": "1"}, cursor)
    return _socket_events(socket, "all threads")
