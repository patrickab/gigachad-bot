"""The backend's one client of the agent engine: threads over genai-host's engine bridge (contract engine-client).

- Speaks only genai-host's engine routes (contract engine-host-api): `POST /engine/call` runs one harness-bridge `Engine`
  method, `WS /engine/events` streams its `EngineEvent`s (one thread's, or every thread's through `?all=1`).
  A resume sends its cursor in a first `resume` frame (contract engine-events-resume), never in the URL
- Reuses `lib.model_access.genai_host` for genai-host's URL, bearer token and HTTP plumbing, so genai-host stays
  configured in one place
- Maps harness-bridge shapes to the client's: `SessionSummary` -> `ThreadSummary` (`waiting` while a dialog is pending),
  send modes prompt/steer/followUp -> deliveries send/steer/queue; transcript items and events pass through as JSON
- Errors map by the error body's `code`, never by status: `not_found` -> `ThreadNotFound`, `unsupported` ->
  `CapabilityUnsupported`, `unavailable` and connection failures -> `EngineUnavailable`, `outdated` -> its subclass
  `EngineOutdated`, others -> `EngineRejected`
- Never checks thread ownership: callers do (contract thread-ownership)
- `create_thread` sends the thread's role and deviations (contract thread-config), never a top-level harness, model or
  thinking: genai-host resolves them from the places, `{}` starting the thread on the defaults
- `resolve` asks genai-host's `POST /engine/resolve` what a role and deviations resolve to in a workspace, also whether its
  place wants a worktree of its own (`Resolution.worktree`); it writes nothing
- A thread's agent (contract thread-agents) is sent to `createSession` and `resolve` beside its role, and only when it has
  one. A genai-host that knows no agents yet answers none: `agents` is empty, `Resolution.agent` None. A `ThreadSummary`
  made here has no `agent`, as the engine knows no records: `lib.threads.user_threads` fills it in
- `skills` and `skill` read the user's skill library (genai-host's `GET /engine/skills`), which no thread loads
- `list_sessions` pages through every session the engine lists, for the update message of `backend.routes.threads`
- `image` reads genai-host's `GET /engine/images/{id}`, which serves any image id: callers check the thread is the user's
- `list_threads` answers from an in-memory directory once the backend started it (`start_directory`): each asked thread
  is fetched once and kept current by the all-threads event stream; without it (tests, scripts) it asks per thread
- `thread_usage` is the engine's own sum (contract engine-session-usage); an engine without it raises `EngineOutdated`
- `move_thread` can move a thread read-only (contract reading-session): its turns then see the folder as a read-only mount.
  An engine that ignores the option answers a thread without the mark, which raises `EngineOutdated`
- `send` answers the id of the message's turn, `turn_outcome` how that turn ended: None while it is queued or runs.
  It asks `awaitTurn` only once the thread runs no turn: genai-host keeps an abandoned one open until the turn ends, so
  polling a running turn with it piles them up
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
from typing import Annotated, Literal
from urllib.parse import quote, urlencode

import httpx
from pydantic import Field, JsonValue, TypeAdapter, ValidationError
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, InvalidStatus, WebSocketException

from lib.foundation.upstream import TIMEOUT_SECONDS, UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.model_access import genai_host
from lib.model_access.genai_host import ContractModel
from lib.threads.thread_configs import AgentRef, Deviations, ThreadAgent

log = logging.getLogger(__name__)

LABEL = "engine"
# Calls that wait on the harness (starting, forking or rewinding a session, a turn, a command) get longer than reads'
# `TIMEOUT_SECONDS`, so the backend does not hang up on work genai-host's engine is still doing.
HARNESS_TIMEOUT_SECONDS = 75.0
# Summaries one list asks for at once. Hundreds at once queue in the HTTP pool, whose waiters block the event loop for
# seconds (every other request stalls) and time out; a few lists at this bound stay under the pool's 100 connections.
LIST_CONCURRENCY = 16
# How long `turn_outcome` waits before it calls the turn still open, e.g. one queued on an idle thread; an ended turn
# answers at once.
OPEN_TURN_WAIT_SECONDS = 2.0
# The thread directory's fill reads `list` in pages; the engine asks its runs per listed thread, so a page stays bounded.
DIRECTORY_RETRY_SECONDS = 2.0
# genai-host's status per error code (contract engine-host-api); used for codes arriving on the event socket.
ERROR_STATUS = {
    "invalid_input": 400,
    "not_found": 404,
    "conflict": 409,
    "unsupported": 409,
    "cursor_expired": 410,
    "unavailable": 503,
    "outdated": 503,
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
    """The running engine is an older version lacking the operation; it is replaced once no session runs a turn."""


class EngineBadResponse(UpstreamContractError):
    """The engine answered with a shape this client does not know, the message names the field."""


class EngineRejected(UpstreamRequestFailed):
    """The engine refused the request: `status` is genai-host's, `code` harness-bridge's `ErrorCode` (None when absent)."""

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


class ThreadSummary(ContractModel, json_schema_serialization_defaults_required=True):
    thread_id: ThreadId
    title: str | None
    cwd: str
    harness: HarnessId
    model: ModelRef
    # Both from the thread's record (`lib.threads.user_threads`); role None: `coding` or no record; agent None: the role alone
    role: str | None = None
    agent: ThreadAgent | None = None
    created_at: str
    updated_at: str
    status: ThreadStatus
    archived: bool
    pinned: bool
    # Its turns see `cwd` as a read-only mount
    is_read_only: bool = False
    # `hidden` keeps it from adoption (contract factory-agent-visibility); not sent to the browser, which has no use for it
    visibility: Visibility = Field(default="listed", exclude=True)
    parent_thread_id: ThreadId | None = None
    # The harness's own id of the session (Pi's, Claude's), under which its tools file their work; None until it started
    harness_session_id: str | None = None
    # It started a factory wave (`lib.factory_client.factory_supervisors`); the thread routes fill it in
    is_supervisor: bool = False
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


class SkillSummary(ContractModel):
    """A skill of the user's library, called as `$<name>`."""

    name: str
    description: str | None


class Skill(SkillSummary):
    """The whole skill: its file's *path*, the *directory* its relative paths refer to and its text."""

    path: str
    directory: str
    content: str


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


class _MessagePart(ContractModel):
    """harness-bridge's `UserContent`."""

    type: Literal["text", "image"]
    text: str = ""
    mime_type: str = ""
    data: str = ""


class MessageImage(ContractModel):
    """An image of a message: its bytes as base64."""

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


class TokenUsage(ContractModel, json_schema_serialization_defaults_required=True):
    """harness-bridge's `TurnUsage`, here the sums over a thread's turns; `cost_usd` None: no cost reported."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None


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


class _TranscriptPage(ContractModel):
    items: list[Item]
    next_cursor: Cursor | None


TurnStatus = Literal["completed", "interrupted", "failed"]


@dataclass(frozen=True)
class TurnOutcome:
    """How a turn ended."""

    status: TurnStatus


class _InjectResult(ContractModel):
    """harness-bridge's `InjectResult` of an injection the agent reacts to: always part of a turn."""

    turn: str


class SentOnce(ContractModel):
    """The turn a keyed message started; `is_repeat` when an earlier call with its key had started it."""

    turn: str
    is_repeat: bool


class _TurnResult(ContractModel):
    """How a turn ended, of harness-bridge's `TurnResult`."""

    status: TurnStatus


def _error(code: object, message: str, capability: object = None, status: int | None = None) -> Exception:
    """The client's exception for harness-bridge error *code*."""
    status = status or ERROR_STATUS.get(str(code), UNKNOWN_ERROR_STATUS)
    if code == "not_found":
        return ThreadNotFound(message)
    if code == "outdated":
        return EngineOutdated(message)
    if code == "unavailable":
        return EngineUnavailable(message)
    if code == "unsupported":
        return CapabilityUnsupported(status, message, capability if isinstance(capability, str) else None)
    return EngineRejected(status, message, code if isinstance(code, str) else None)


def _rejection(exc: genai_host.GenaiHostRejected) -> Exception:
    """genai-host's refusal `{error: {code, message, capability?}}` as the client's exception."""
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    if not isinstance(error, dict):
        return EngineRejected(exc.status, str(exc))
    message = str(error.get("message") or exc)
    return _error(error.get("code"), message, error.get("capability"), exc.status)


async def _request(
    method: str, path: str, *, json: JsonValue = None, params: dict[str, str] | None = None, timeout: float = TIMEOUT_SECONDS
) -> httpx.Response:
    """One request to genai-host's engine routes, its failures as the client's exceptions."""
    try:
        return await genai_host.send_request(method, path, json=json, params=params, timeout=timeout)
    except genai_host.GenaiHostUnreached as exc:
        raise EngineUnreached(str(exc)) from exc
    except genai_host.GenaiHostUnavailable as exc:
        raise EngineUnavailable(str(exc)) from exc
    except genai_host.GenaiHostRejected as exc:
        raise _rejection(exc) from exc


async def _call(method: str, *args: JsonValue, timeout: float = TIMEOUT_SECONDS) -> JsonValue:
    """Run the engine's *method* with *args* through genai-host and return its `result`."""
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
        is_read_only=session.is_read_only,
        visibility=session.visibility,
        parent_thread_id=session.parent,
        harness_session_id=session.harness_session_id,
    )


async def harnesses() -> list[Harness]:
    return await _call_as(list[Harness], "harnesses")


CODING_ROLE = "coding"
"""The interactive coding role: tools, extensions and the gateway a Pi tab thread runs with."""


async def create_thread(
    cwd: Path,
    deviations: Deviations,
    role: str = CODING_ROLE,
    title: str | None = None,
    agent: ThreadAgent | None = None,
) -> ThreadSummary:
    """A new thread in *cwd* of role file *role* and *agent*, on what the places resolve with *deviations*.

    genai-host's `role: null` is the empty definition (no tools, no extensions, no gateway), never what a user's thread
    wants, so it is never sent.
    """
    request: dict[str, JsonValue] = {"role": role, "workspace": str(cwd), "deviations": deviations.as_json()}
    if title is not None:
        request["title"] = title
    if agent is not None:
        request["agent"] = agent.ref_json()
    session = await _call_as(_Session, "createSession", request, timeout=HARNESS_TIMEOUT_SECONDS)
    return await _thread_summary(session)


PlaceName = Literal["global", "role", "project", "agent", "thread"]


class PlaceSource(ContractModel):
    """harness-bridge's `PlaceSource`: a layer read; `name` for a role, `commit` for a project place.

    The `thread` place is the thread's deviations and the `agent` place the agent named by `id` and `version`: they have
    no `path`.
    """

    place: PlaceName
    path: str | None = None
    name: str | None = None
    commit: str | None = None
    id: str | None = None
    version: str | None = None


class ProvenanceEntry(ContractModel):
    """harness-bridge's `ProvenanceEntry`: the layer that set a value (`from`), and the one that hid it."""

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
"""harness-bridge's `AgentIssue`: what a person must know about an agent, `text` ready to show."""


class AgentChoice(ContractModel):
    """An agent a thread can start with; `origin` tells where an installed one came from."""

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
    """genai-host's resolve answer: what a thread runs on and where each value comes from; `version` is opaque.

    `worktree`: the resolved place asks for a workspace of its own (contract places-worktree); a genai-host that does
    not answer it yet asks for none.
    `agent`: the one it was resolved with, its version fixed and its present name; `issues` are that agent's.
    """

    server_tools: dict[str, list[str]]
    worktree: bool = False
    provenance: list[ProvenanceEntry]
    layers: list[PlaceSource]
    version: str
    agent: ThreadAgent | None = None
    issues: list[AgentIssue] = Field(default_factory=list)

    def place_of(self, field: str) -> PlaceName | None:
        """The layer (`global`, `role`, `project`, `agent`, `thread`) that set the single value *field*; None when none did."""
        return next((entry.from_.place for entry in self.provenance if entry.field == field and entry.item is None), None)


class NewThreadDefaults(ThreadDefaults):
    """A new thread's harness, model and thinking, and the layer that set the model.

    The launcher lets the user's most recently used model override a global or role default, never a project's or an agent's.
    """

    model_place: PlaceName | None


async def resolve(
    cwd: Path, role: str, deviations: Deviations | None = None, agent: AgentRef | None = None
) -> Resolution:
    """What a thread of *role* in *cwd* resolves to with *deviations* and *agent*.

    A bad place, role file or agent is `EngineRejected` 400, an unknown agent `ThreadNotFound`.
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
    try:
        response = await _request("GET", "/engine/agents")
    except EngineRejected as exc:
        is_route_unknown = exc.status == 404
        if is_route_unknown:
            return []
        raise
    return _answer(list[AgentChoice], response, "agents")


async def skills() -> list[SkillSummary]:
    """The skills of the user's library, by name."""
    return _answer(list[SkillSummary], await _request("GET", "/engine/skills"), "skills")


async def skill(name: str) -> Skill | None:
    """The library's skill *name*, None when it has none."""
    if name in {".", ".."}:
        # As a path segment they would name another route: `quote` keeps dots, httpx resolves them
        return None
    try:
        response = await _request("GET", f"/engine/skills/{quote(name, safe='')}")
    except ThreadNotFound:
        return None
    return _answer(Skill, response, "skill")


def _answer[Result](result: type[Result], response: httpx.Response, method: str) -> Result:
    """The JSON body of *response* as *result*, `EngineBadResponse` otherwise."""
    try:
        answer = response.json()
    except ValueError as exc:
        raise EngineBadResponse(f"{LABEL} {method} answered no JSON") from exc
    return _validated(result, answer, method)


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
      of calls, and the reloads after a backend restart queued them in genai-host until other calls timed out
    - Lazy on purpose: the engine's paged `list` asks a run projection per listed thread, so filling every thread (hidden
      factory threads included) made thousands of engine calls per backend worker after each restart
    - The stream is opened before any fetch, so no change between the two is lost; an event outranks a fetch still in flight
    - A broken stream reconnects and forgets everything, since changes in between are lost. Meanwhile a list waits for
      the reconnect, so one read on another stream's announcement is not answered with the state from before the drop;
      past `TIMEOUT_SECONDS` it answers from the last state. Before the first connect it raises instead
    """

    def __init__(self) -> None:
        self.sessions: dict[ThreadId, _Session] = {}
        self.waiting: set[ThreadId] = set()
        self.absent: set[ThreadId] = set()
        self.fetching: dict[ThreadId, asyncio.Future[None]] = {}
        self.slots = asyncio.Semaphore(LIST_CONCURRENCY)
        # Set while the stream stands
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
        try:
            await asyncio.wait_for(self.ready.wait(), TIMEOUT_SECONDS)
        except TimeoutError as exc:
            if not self.has_connected:
                raise EngineUnavailable(f"{LABEL} thread events are not connected after {TIMEOUT_SECONDS:.0f} s") from exc


_directory = _Directory()


def start_directory() -> None:
    """Follows the thread directory's event stream in the background (backend lifespan); lists ask per thread before."""
    if _directory.task is None:
        _directory.ready = asyncio.Event()  # bound to the running loop on first use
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
    matches = await _call_as(list[_SearchMatch], "search", query, {"sessions": [*sorted(wanted)]})
    hits_by_thread: dict[ThreadId, list[SearchHit]] = {}
    for match in matches:
        # An engine service not yet replaced after an update ignores `sessions` and answers other users' threads too.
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


async def set_visibility(thread_id: ThreadId, visibility: Visibility) -> None:
    """Mark the session listed or hidden; `EngineOutdated` while the running engine knows no visibility."""
    await _call("setVisibility", thread_id, visibility)


async def rename_thread(thread_id: ThreadId, title: str) -> None:
    """Name the session, also in its harness's own UI; a blank title is refused."""
    await _call("rename", thread_id, title)


async def require_deletable(thread_id: ThreadId) -> None:
    """Raise as `delete_thread` would now refuse, changing nothing."""
    await _call("requireDeletable", thread_id)


async def delete_thread(thread_id: ThreadId) -> None:
    await _call("deleteSession", thread_id, timeout=HARNESS_TIMEOUT_SECONDS)


async def send(thread_id: ThreadId, text: str, images: Iterable[ImageRef] = (), mode: SendMode = "prompt") -> str:
    """Send a user message; the id of the turn it is part of."""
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


async def inject(thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info") -> str:
    """Give the agent *text* that is no user message, shown to the user as the one line *summary*; the id of its turn.

    A running turn gets it between its steps, an idle thread starts one with it.
    """
    context = _injected_context(text, summary, outcome, is_to_react=True)
    return (await _call_as(_InjectResult, "injectContext", thread_id, context, timeout=HARNESS_TIMEOUT_SECONDS)).turn


async def add_context(thread_id: ThreadId, text: str, summary: str, outcome: InjectionOutcome = "info") -> None:
    """`inject` without a turn of its own: an idle thread's agent reads *text* with the next message."""
    context = _injected_context(text, summary, outcome, is_to_react=False)
    await _call("injectContext", thread_id, context, timeout=HARNESS_TIMEOUT_SECONDS)


def _injected_context(text: str, summary: str, outcome: InjectionOutcome, *, is_to_react: bool) -> dict[str, JsonValue]:
    source: dict[str, JsonValue] = {"kind": "consumer", "name": "gigachad"}
    return {"text": text, "summary": summary, "outcome": outcome, "source": source, "react": is_to_react}


async def latest_turn(thread_id: ThreadId) -> str:
    """The id of the thread's latest turn: the running one while a turn runs.

    Notices and status lines do not count: the engine lists them after the whole conversation, with the turn they were
    raised in, which may be long over, or none.
    """
    for item in reversed(await items(thread_id)):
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
            if session.status not in TURN_STARTING_STATUSES:
                return None
            result = await _call_as(_TurnResult, "awaitTurn", turn_id)
    except TimeoutError:
        return None
    return TurnOutcome(status=result.status)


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
    return await _call_as(list[HarnessCommand], "commands", thread_id, timeout=HARNESS_TIMEOUT_SECONDS)


async def answer_dialog(thread_id: ThreadId, dialog_id: str, answer: JsonValue) -> None:
    """Answer an extension dialog of *thread_id*; a dialog not pending on it is refused 404, also when another thread's."""
    dialogs = await _call_as(list[_Dialog], "pendingDialogs", thread_id)
    if all(dialog.request_id != dialog_id for dialog in dialogs):
        raise EngineRejected(ERROR_STATUS["not_found"], f"no dialog {dialog_id} is pending on thread {thread_id}", "not_found")
    await _call("answerDialog", dialog_id, answer)


async def items(thread_id: ThreadId) -> list[Item]:
    """The whole persisted transcript, oldest first, as harness-bridge's `TranscriptItem` JSON."""
    # No limit: the engine rebuilds the whole transcript for every page, 10 pages of a long thread took 4.5 s instead of 0.5 s
    return (await _call_as(_TranscriptPage, "transcript", thread_id)).items


def without_unread_output(items: list[Item]) -> list[Item]:
    """*items* with the output of Pi extension records no view reads emptied: most of a long thread's bytes.

    - Emptied: every `pi.entry/*` (extension state, e.g. the pruner's index) and each `pi.widget/*` snapshot a later one replaced
    - Kept whole: a widget's latest snapshot
    - The items themselves stay: folds name their range by item id
    """
    names = {item["callId"]: str(item["name"]) for item in items if item["type"] == "tool_call"}
    results = [item for item in items if item["type"] == "tool_result"]
    latest_call_ids = {names.get(item["callId"]): item["callId"] for item in results}

    def is_unread(item: Item) -> bool:
        name = names.get(item["callId"], "") if item["type"] == "tool_result" else ""
        is_replaced = name.startswith("pi.widget/") and latest_call_ids[name] != item["callId"]
        return name.startswith("pi.entry/") or is_replaced

    return [{**item, "output": ""} if is_unread(item) else item for item in items]


# A longer result is sent as its first and last characters: enough for a closed row (first line, exit status).
MAX_INLINE_OUTPUT_CHARS = 3_000
KEPT_OUTPUT_CHARS = 1_000


TRANSCRIPT_PAGE_ITEMS = 200


@dataclass(frozen=True)
class EarlierItems:
    """What lies before a transcript page."""

    # The `before` of the next older page
    cursor: str
    tool_names: list[str]


def transcript_page(
    items: list[Item], before: str | None = None, *, since: str | None = None, whole: bool = False
) -> tuple[list[Item], EarlierItems | None]:
    """
    The newest page of `items` (oldest first), or the one ending before item `before`, and what lies before it.

    - A page holds at least `TRANSCRIPT_PAGE_ITEMS` items and starts where a turn starts, so no tool call is cut from its result
    - With `since` the page reaches back at least to that item, unless it is gone; with `whole` to the first one. One read
      answers it: each costs the engine the whole transcript, however little it answers
    - The newest page opens with the last status line of each key set earlier: a status line shows until it is replaced
    - Raises `KeyError` when `before` is not among `items` (its turn was removed)
    """
    end = len(items)
    if before is not None:
        end = next((index for index, item in enumerate(items) if item["id"] == before), -1)
        if end < 0:
            raise KeyError(before)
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
    return page, earlier


class OutputShortener:
    """Shortens the long tool outputs of one thread's items, which come in transcript order: most of a thread's bytes.

    - A shortened result says how long it was (`outputChars`); `tool_output` answers the whole one
    - Kept whole: a result with a card (its text belongs to the card), Pi extension output (`pi.*`, read as JSON), a nested
      call's (its row shows it without opening), and one whose call this object has not seen, as it may be any of these
    """

    def __init__(self) -> None:
        self._shortened_calls: set[JsonValue] = set()

    def shorten(self, item: Item) -> Item:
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


async def tool_output(thread_id: ThreadId, call_id: str) -> str | None:
    """The whole output of a call that has ended, None for any other call."""
    results = (item for item in await items(thread_id) if item["type"] == "tool_result" and item["callId"] == call_id)
    result = next(results, None)
    return None if result is None else str(result["output"])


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


async def move_thread(thread_id: ThreadId, folder: Path, *, read_only: bool = False) -> ThreadSummary:
    """Have the idle thread's next turns run in *folder*, its history kept; the old folder may be gone already.

    With *read_only* they cannot change the folder, else they can again. `EngineOutdated` when the engine did not mark the
    thread read-only.
    """
    options: list[JsonValue] = [{"readOnly": True}] if read_only else []
    session = await _call_as(_Session, "moveSession", thread_id, str(folder), *options, timeout=HARNESS_TIMEOUT_SECONDS)
    if read_only and not session.is_read_only:
        raise EngineOutdated("The running engine cannot open a session read-only yet")
    return await _thread_summary(session)


async def require_move(thread_id: ThreadId) -> None:
    """Raise `EngineOutdated` when the running engine cannot move threads yet; changes nothing.

    An engine that can refuses the empty folder `invalid_input` before it touches the thread.
    """
    try:
        await _call("moveSession", thread_id, "")
    except EngineRejected as exc:
        if exc.code != "invalid_input":
            raise


async def rewind(thread_id: ThreadId, checkpoint_id: str, restore_files: bool) -> None:
    """Drop every turn after *checkpoint_id*; with *restore_files* the workspace returns to it too."""
    if restore_files:
        await _call("rewind", thread_id, checkpoint_id, timeout=HARNESS_TIMEOUT_SECONDS)
        return
    await _call("rewind", thread_id, checkpoint_id, {"restoreFiles": False}, timeout=HARNESS_TIMEOUT_SECONDS)


async def pending_messages(thread_id: ThreadId) -> list[PendingMessage]:
    """The messages waiting for delivery, oldest first."""
    return await _call_as(list[PendingMessage], "pendingMessages", thread_id)


async def take_back_pending(thread_id: ThreadId, message_id: str) -> TakenBackMessage:
    """Remove a message still waiting and answer its content; one the agent took is refused 409, an unknown one 404."""
    parts = await _call_as(list[_MessagePart], "takeBackPending", thread_id, message_id)
    images = [MessageImage(mime_type=part.mime_type, data=part.data) for part in parts if part.type == "image"]
    return TakenBackMessage(text="\n".join(part.text for part in parts if part.type == "text"), images=images)


async def steer_pending(thread_id: ThreadId, message_id: str) -> None:
    """Give a waiting follow-up to the running turn; refused as `take_back_pending`."""
    await _call("steerPending", thread_id, message_id)


async def remove_turn(thread_id: ThreadId, turn: str, dry_run: bool, restore_files: bool) -> list[str]:
    """Remove *turn* and every later turn, answering them oldest first; a *dry_run* only answers them."""
    options: dict[str, JsonValue] = {"dryRun": dry_run, "restoreFiles": restore_files}
    return await _call_as(list[str], "removeTurn", thread_id, turn, options, timeout=HARNESS_TIMEOUT_SECONDS)


async def context_breakdown(thread_id: ThreadId) -> ContextBreakdown:
    return await _call_as(ContextBreakdown, "contextBreakdown", thread_id)


async def thread_usage(thread_id: ThreadId) -> TokenUsage:
    """The token and cost sums over the thread's ended turns."""
    return await _call_as(TokenUsage, "sessionUsage", thread_id)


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
    """genai-host's event socket for *scope* (`session` or `all`), from after *cursor* when given.

    - A cursor travels in the first frame (contract engine-events-resume): in the URL a long thread's cursor makes
      genai-host answer 431. Errors name neither URL nor cursor, they reach the browser as the thread's error
    """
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
    """The socket's frames as events until it closes; *source* names the stream in errors."""
    async with socket:
        try:
            async for frame in socket:
                yield _event(frame)
        except ConnectionClosedError as exc:
            close_code = exc.rcvd.code if exc.rcvd is not None else "none"
            raise EngineUnavailable(f"{LABEL} events of {source} broke off (close code {close_code})") from exc


async def events(thread_id: ThreadId, cursor: Cursor | None = None) -> AsyncIterator[Event]:
    """The thread's live `EngineEvent`s, connected before it returns: those after *cursor*, else from now on.

    - A refused connection raises `EngineUnavailable` here, so a returned stream stands; iterate it at once, it owns
      the socket
    - The stream ends when the engine closes it (after `session.deleted`); a refused cursor raises `EngineRejected`
      (410 `cursor_expired`, 400 `invalid_input`) from the stream
    """
    socket = await _connect_events({"session": thread_id}, cursor)
    return _socket_events(socket, f"thread {thread_id}")


async def open_all_events(cursor: Cursor | None = None) -> AsyncIterator[Event]:
    """The live `EngineEvent`s of every thread, connected before it returns: those after *cursor*, else from now on.

    - A refused connection raises `EngineUnavailable` here, so a returned stream stands; iterate it at once, it owns
      the socket. A refused cursor raises `EngineRejected` (410 `cursor_expired`, 400 `invalid_input`) from the stream
    """
    socket = await _connect_events({"all": "1"}, cursor)
    return _socket_events(socket, "all threads")
