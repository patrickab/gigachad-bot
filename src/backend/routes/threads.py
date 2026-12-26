"""`/api/threads`: the browser's agent-thread routes and socket over `lib.engine` (contract threads-http-api).

- Every HTTP route needs host access; a thread id in the path passes `owned_thread` (another user's or unknown: 404)
- Routes that change a thread also list `changes_thread`: a preview answers 409 for a thread it did not create, before
  any other effect (contract own-threads). The browser socket closes for such a thread before reaching genai-host:
  agent-browser's sessions are machine-wide and named from the thread id, so it would steer the real thread's browser
- `GET /api/threads` mounts the git repository of every listed thread (the primary checkout, a worktree's main clone)
  as a file root with a linked project, once per repository, so the file tree shows where threads work; a repository the
  user unmounted stays unmounted
- `list_user_threads` is also `/api/pi/repos`' source for ordering repositories by recency
- Routes that create threads (create, fork, side question) register them to the user (`lib.thread_owners`) and write
  their config record (`lib.thread_configs`, contract thread-config) before the summary is answered: a new thread gets
  its role (`coding` by default) and an explicitly chosen model as deviations, a fork or side question a copy of its
  parent's record. `PUT /{id}/model` pins the record's model and thinking once the engine took the switch
- `GET /{id}/configuration` (the 'why' answer) and `GET /defaults` (a new thread's harness, model and thinking) ask
  genai-host's resolve route (`engine.resolve`); nothing here resolves or hard-codes a default model
- Side questions (/btw, contract thread-tab-parts): `POST /{id}/side-questions` forks the thread at its latest
  checkpoint (a new thread in its folder, of its role and deviations, when it has none) and records the fork as
  hidden; thread lists and search read `ThreadOwners.listed()`, so hidden forks never show there, and no
  `threads_changed` announces them. `GET /{id}/side-questions` lists them for their panel; each stays readable by id.
  `GET /{id}/items` of a side question holds only the items written after its fork was made: inherited items keep their
  old times, so `at` against the fork's registration tells them apart. Any other thread, an ordinary fork too, is whole.
  Deleting a thread deletes its side questions first, so a failure on the way leaves the thread to delete again
- Workspace threads (`lib.thread_workspaces`, contract thread-workspaces): `POST /api/threads` resolves the place
  first and, when it sets `worktree`, starts the thread in a factory workspace's folder with its context file; a send
  that starts a turn syncs the workspace and leads with a conflict not told yet (`lib.thread_sends`); while the merge
  runs and after the landing send, `!` and commands read the repository's main checkout (contract reading-session), after
  a release `!` and commands answer 409; forks and side questions are bound to the parent's workspace and read with it;
  archive and delete of the opener release it, 409 naming the other
  sessions that work in it. Factory refusals answer as `routes.factory.factory_result` maps them. Threads
  without a workspace make no factory call
- Engine failures escape to the app's `UPSTREAM_ERRORS` (503 down, 409 unsupported, the engine's status for a refusal);
  `engine.ThreadNotFound` answers 404 here. Operations harness-bridge lacks fail there as unsupported, never emulated
- Engine JSON (items, events, context usage) passes through; summaries are `lib.engine`'s camelCase models
- Long tool outputs reach the browser shortened (`engine.OutputShortener`), in `GET /{id}/items` and in events alike;
  `GET /{id}/tool-outputs/{callId}` answers a whole one when its row is opened
- `GET /{id}/images/{imageId}?mime=` serves `image/*` types only, under
  `content_policy`, so SVG among an agent's bytes runs no script on this origin (the legacy image route too);
  `imageId` is a path parameter: a Pi image id holds a `/` (its item id), which the URL decodes before routing
- `/{id}/secrets` lists and settles the thread's secret requests (`lib.thread_secrets`); a refused reference answers
  422 with the CLI's reason. A `value` answer goes only to genai-host (`genai_host.put_secret_value`) before the request
  settles; genai-host down answers 503 and the request stays open
- `/legacy/{sessionId}/...` reads Pi/OMP session files that are not threads (`lib.pi_session_files`, contract
  legacy-session-transcript): host access only, no ownership check, no engine; the session roots are the
  `session_roots` dependency so tests point it at a temp dir
- Imported threads (`lib.thread_imports`, contract imported-threads): every summary carries `imported`; a read-only
  import has no engine thread, so its summary comes from its original file, engine actions answer 409
  (`engine_thread`), `items` is empty and a subscribe yields no events; `/{id}/history` answers a read-only import's
  items from its original file and none for a continuable one, whose engine transcript is whole
- Lists and search leave out import originals their import shows (`thread_imports.hidden_original_ids`);
  sessions the sweep adopted (`lib.factory_sessions`) are listed like any owned thread
- `WS /ws`: one socket per page; each subscribe checks ownership itself and answers a refusal as an `error` frame
  - A subscription relays `engine.events` as `event` frames; a refused cursor (`cursor_expired`, `invalid_input` on a
    resume) becomes a `resync` frame, so the browser reloads instead of retrying the same cursor
  - `threads_changed` tells the owner's sockets that a listed thread is new or its summary changed, or that a factory
    agent's thread left the lists. On every worker:
    a registered, adopted or hidden thread, an archived read-only import (`lib.thread_owners.thread_changes`) and a
    change of a thread's secret requests, each announced through Postgres by its own write
  - Only on the sockets of this process: after a route changed a summary in the engine or deleted a thread, and for the
    `SUMMARY_EVENT_TYPES` events of every listed thread (contract client-data-layer): a subscription's relay
    announces its thread, one all-threads engine stream (`engine.open_all_events`, held while any socket is open) the
    rest; when that stream cannot resume, every listed thread of each user with a socket is announced once
  - `secrets_changed`, `ui_parts_changed`, `tool_status_changed` and `tool_notice` reach every socket subscribed to
    the thread on every worker: while any socket is open, the process holds one Postgres LISTEN each
    (`ThreadSecrets.changes`, `ThreadUiParts.changes`, `ThreadToolStatus.changes` and `.notices`), like the one for
    `thread_changes` ready before the first socket handles a frame
  - Postgres repeats nothing sent while a LISTEN was down: once it stands again, this process's sockets are closed
    (1012), and the browser reconnects and reads again. A `tool_notice` sent meanwhile is lost: none is stored
- `/{id}/ui-parts` lists the thread's UI-only parts (`lib.thread_ui_parts`); genai-host adds them through
  `backend.routes.tool_server`
- `/{id}/tool-status` lists the tool-server status lines set now (`lib.thread_tool_status`); genai-host sets them
  through `backend.routes.tool_server`
- `/{id}/remove-turn` drops a turn and every later one; only a real removal (not `dryRun`) announces the thread
- `/{id}/shell` (the Pi tab's `!`/`!!`, `lib.thread_shell`) runs a command in the thread's cwd and records it as a
  UI part; `/{id}/send` takes the pending `!` parts once and prepends them to the text (`lib.thread_sends`)
- `WS /{id}/browser` (contract session-browser) relays text frames, close codes and reasons unchanged between the
  Browser panel and genai-host's `/browser/stream` of the thread; same gate as `/ws` (1008), a thread that is not the
  login's closes with 4404 before genai-host is contacted, genai-host unreachable closes with 1011. Close codes no peer may
  send (1005, 1006, 1015) become 1000 towards genai-host and 1011 towards the panel
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Collection, Coroutine
from contextlib import AbstractAsyncContextManager, suppress
from dataclasses import asdict
from datetime import datetime
import logging
from pathlib import Path
import re
import threading
from typing import Annotated, Any, Literal, cast
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.routing import APIRoute
import psycopg
from psycopg_pool import ConnectionPool
from pydantic import Base64Bytes, JsonValue, SecretStr, TypeAdapter, ValidationError, model_validator
from starlette import status
from starlette.websockets import WebSocketState
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from backend.http_plumbing import content_policy, http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from backend.routes import deps
from backend.routes.deps import (
    FOREIGN_THREAD,
    Configs,
    Secrets,
    ToolStatus,
    UiParts,
    changes_thread,
    get_file_roots,
    get_pool,
    get_project_store,
    get_thread_imports,
    get_thread_owners,
    get_thread_secrets,
    get_thread_tool_status,
    get_thread_ui_parts,
    is_foreign_thread,
    owned_thread,
)
from backend.routes.factory import factory_result
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib import (
    engine,
    genai_host,
    machines,
    pi_session_files,
    repository_index,
    thread_imports,
    thread_sends,
    thread_shell,
    thread_workspaces,
    usage_report,
    usage_sync,
)
from lib.completions import THUMBNAIL_MIME, image_thumbnail
from lib.factory_supervisors import supervisor_session_ids
from lib.file_roots import FileRoots
from lib.genai_host import ContractModel
from lib.postgres_pool import get_postgres_pool
from lib.project_store import ProjectStore
from lib.thread_configs import ROLE_NAME_PATTERN, Deviations, RoleName, ThreadConfig, ThreadConfigs
from lib.thread_imports import ImportedThread, ThreadImports
from lib.thread_owners import ThreadNotOwned, ThreadOwners, thread_changes
from lib.thread_secrets import SecretReferenceRefused, SecretRequest, SecretRequestNotFound
from lib.thread_tool_status import NoticeLevel, StatusLine, ToolNotice
from lib.thread_ui_parts import UiPart
from lib.thread_workspaces import OpenedWorkspace, SessionsAtWork, WorkspaceEnded, WorkspaceTargets
from lib.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable

log = logging.getLogger(__name__)

THREAD_NOT_FOUND = "Thread not found"
READ_ONLY_THREAD = "read-only imported thread"
NOT_IMPORTED = "Thread was not imported"
CURSOR_EXPIRED = "cursor_expired"
# The refusal of a send the browser holds and repeats (`features/threads/useThreadFollowUps.ts`).
ENGINE_OUTDATED = "engine_outdated"
INVALID_INPUT = "invalid_input"
# Engine events after which the thread's summary differs: lists re-read it. An open dialog makes a thread `waiting`.
SUMMARY_EVENT_TYPES = frozenset({"session.updated", "session.deleted", "dialog.requested", "dialog.ended"})
IMAGE_MIME_PATTERN = r"^image/[A-Za-z0-9.+-]+$"
SECRET_REQUEST_NOT_FOUND = "Secret request not found"
CHANGES_LISTEN_RETRY_SECONDS = 5
THREAD_NOT_OWNED_CLOSE_CODE = 4404
# Codes that only report a missing or broken close frame: no peer may send them.
UNSENDABLE_CLOSE_CODES = frozenset({1005, 1006, 1015})
# A close frame's reason holds at most 123 bytes.
MAX_CLOSE_REASON_LENGTH = 123  # bytes

Frame = dict[str, JsonValue]
OwnedThread = Annotated[str, Depends(owned_thread)]
Owners = Annotated[ThreadOwners, Depends(get_thread_owners)]
Imports = Annotated[ThreadImports, Depends(get_thread_imports)]
Pool = Annotated[ConnectionPool, Depends(get_pool)]
Identity = Annotated[RequestIdentity, Depends(get_request_identity)]


def engine_thread(thread_id: OwnedThread, imports: Imports) -> str:
    """The owned thread's id once the engine holds it: a read-only import answers 409."""
    imported = imports.by_thread(thread_id)
    if imported is not None and imported.is_read_only:
        raise HTTPException(status_code=409, detail=READ_ONLY_THREAD)
    return thread_id


EngineThread = Annotated[str, Depends(engine_thread)]


class _UnknownThreadIs404(APIRoute):
    """Answers `engine.ThreadNotFound` (an owned thread the engine lost, an unknown dialog or image) with 404."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except engine.ThreadNotFound as exc:
                return JSONResponse(status_code=404, content={"detail": str(exc) or THREAD_NOT_FOUND})

        return handle


PREFIX = "/api/threads"
# The prefix sits on each route's own router: FastAPI refuses the root routes' empty path under a prefix-less router.
router = APIRouter(tags=["threads"])
http_router = APIRouter(dependencies=[host_access_only("agent threads")], route_class=_UnknownThreadIs404)


class NewThreadBody(ContractModel):
    """`model` None starts on what the places resolve for the role; `role` None is the coding role.

    `branch` is the one a workspace of its own forks from and merges into; None is the repository's default branch.
    """

    cwd: str
    branch: str | None = None
    model: engine.ModelRef | None = None
    role: RoleName | None = None
    title: str | None = None


class ThreadConfiguration(engine.Resolution):
    """A thread's record and what genai-host resolves it to now."""

    role: str
    deviations: Deviations


class OutgoingImage(ContractModel):
    mime_type: str
    data: Base64Bytes


class SendBody(ContractModel):
    text: str
    images: tuple[OutgoingImage, ...] = ()
    mode: engine.SendMode = "prompt"


class ModelBody(ContractModel):
    model: engine.ModelRef


class PinBody(ContractModel):
    pinned: bool


class TitleBody(ContractModel):
    title: str


class ArchiveBody(ContractModel):
    archived: bool


class CommandBody(ContractModel):
    name: str
    args: str = ""


class DialogAnswerBody(ContractModel):
    answer: JsonValue


class ForkBody(ContractModel):
    checkpoint_id: str


class RewindBody(ContractModel):
    checkpoint_id: str
    restore_files: bool


class RemoveTurnBody(ContractModel):
    turn: str
    dry_run: bool = False
    restore_files: bool = True


class RemoveTurnAnswer(ContractModel):
    dropped_turns: list[str]


class StatusLineView(ContractModel):
    server: str
    key: str
    text: str
    at: datetime

    @classmethod
    def of(cls, line: StatusLine) -> "StatusLineView":
        return cls(**asdict(line))


class ToolStatusAnswer(ContractModel):
    lines: list[StatusLineView]


class EarlierItemsAnswer(ContractModel):
    before: str
    tool_names: list[str]


class ItemsAnswer(ContractModel):
    items: list[engine.Item]
    # What the page leaves out: the `before` that reads the next older page, and the tools used there; null at the start
    earlier: EarlierItemsAnswer | None


class ToolOutputAnswer(ContractModel):
    output: str


class LegacyItemsAnswer(ContractModel):
    items: list[pi_session_files.ThreadItem]
    complete: bool


class SecretAnswerBody(ContractModel):
    """Exactly one of a reference, a value or `decline: true`."""

    reference: str | None = None
    value: SecretStr | None = None
    decline: Literal[True] | None = None

    @model_validator(mode="after")
    def _is_one_answer(self) -> "SecretAnswerBody":
        given_answers = [answer for answer in (self.reference, self.value, self.decline) if answer is not None]
        if len(given_answers) != 1:
            raise ValueError("Send exactly one of a reference, a value or decline: true")
        return self


class SecretRequestView(ContractModel):
    request_id: str
    name: str
    purpose: str
    created_at: datetime

    @classmethod
    def of(cls, request: SecretRequest) -> "SecretRequestView":
        return cls(**asdict(request))


class SecretRequestsAnswer(ContractModel):
    requests: list[SecretRequestView]


# The same limits the panel's frame sets (`components/content/HtmlFrame.tsx`).
WIDGET_PAGE_HEADERS = {
    "Content-Security-Policy": "sandbox allow-scripts; default-src https: data: blob: 'unsafe-inline' 'unsafe-eval';"
    " connect-src 'none'; form-action 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


class UiPartView(ContractModel):
    call_id: str
    tool: str
    tool_call_id: str | None
    at: datetime
    content: JsonValue

    @classmethod
    def of(cls, part: UiPart) -> "UiPartView":
        return cls(**asdict(part))


class UiPartsAnswer(ContractModel):
    parts: list[UiPartView]


class ShellBody(ContractModel):
    command: str
    context: bool


class WidgetErrorBody(ContractModel):
    message: str


class ShellAnswer(ContractModel):
    output: str
    exit_code: int | None
    truncated: bool


class _ThreadConnection:
    """One browser socket: its subscriptions and the outbox every frame goes through, so only one task writes."""

    def __init__(
        self, websocket: WebSocket, pool: ConnectionPool, owners: ThreadOwners, imports: ThreadImports, user_id: UUID
    ) -> None:
        self.websocket = websocket
        self.pool = pool
        self.owners = owners
        self.imports = imports
        self.user_id = user_id
        # None closes the socket.
        self.outbox: asyncio.Queue[Frame | None] = asyncio.Queue()
        self.subscriptions: dict[str, asyncio.Task[None]] = {}

    def post(self, frame: Frame) -> None:
        self.outbox.put_nowait(frame)

    def request_reconnect(self) -> None:
        """Close the socket after the frames posted so far: the browser reconnects and reads again."""
        self.outbox.put_nowait(None)

    async def write(self) -> None:
        while (frame := await self.outbox.get()) is not None:
            await self.websocket.send_json(frame)
        await self.websocket.close(code=status.WS_1012_SERVICE_RESTART)

    async def subscribe(self, thread_id: str, cursor: engine.Cursor | None) -> None:
        self.unsubscribe(thread_id)
        try:
            await asyncio.to_thread(self.owners.require, thread_id)
        except ThreadNotOwned:
            self.post(_error_frame(thread_id, 404, THREAD_NOT_FOUND))
            return
        imported = await asyncio.to_thread(self.imports.by_thread, thread_id)
        if imported is not None and imported.is_read_only:
            return
        self.subscriptions[thread_id] = asyncio.create_task(self._relay(thread_id, cursor))

    def unsubscribe(self, thread_id: str) -> None:
        subscription = self.subscriptions.pop(thread_id, None)
        if subscription is not None:
            subscription.cancel()

    def close(self) -> None:
        for subscription in self.subscriptions.values():
            subscription.cancel()
        self.subscriptions.clear()

    async def _relay(self, thread_id: str, cursor: engine.Cursor | None) -> None:
        """Pass the thread's engine events on until the stream ends, a failure as a `resync` or `error` frame.

        Only a deleted thread's stream is complete: any other end is an `error` too, or the browser would wait on it forever.
        """
        last_event_type = None
        shortener = engine.OutputShortener()
        try:
            async for event in engine.events(thread_id, cursor):
                last_event_type = event.get("type")
                if last_event_type in ("item.added", "item.updated"):
                    event = {**event, "item": shortener.shorten(cast("engine.Item", event["item"]))}
                if last_event_type == "pending.updated":
                    event = await _with_typed_texts(self.pool, thread_id, event)
                self.post({"type": "event", "threadId": thread_id, "event": event})
                if last_event_type in SUMMARY_EVENT_TYPES:
                    announce_changed(self.user_id, thread_id)
            if last_event_type != "session.deleted":
                log.warning("events of thread %s ended early", thread_id)
                self.post(_error_frame(thread_id, 503, "The thread's event stream ended early"))
        except engine.EngineRejected as exc:
            if _is_refused_resume(exc, cursor):
                self.post({"type": "resync", "threadId": thread_id})
            else:
                self.post(_error_frame(thread_id, exc.status, str(exc)))
        except engine.ThreadNotFound:
            self.post(_error_frame(thread_id, 404, THREAD_NOT_FOUND))
        except psycopg.Error as exc:
            log.warning("events of thread %s failed: %s", thread_id, exc)
            self.post(_error_frame(thread_id, 503, "The database is unavailable"))
        except (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed) as exc:
            log.warning("events of thread %s failed: %s", thread_id, exc)
            failure_status = 502 if isinstance(exc, UpstreamContractError) else 503
            self.post(_error_frame(thread_id, failure_status, str(exc)))
        finally:
            if self.subscriptions.get(thread_id) is asyncio.current_task():
                del self.subscriptions[thread_id]


async def _with_typed_texts(pool: ConnectionPool, thread_id: str, event: engine.Event) -> engine.Event:
    """A `pending.updated` event with the waiting messages as the user typed them."""
    pending = cast("list[dict[str, str]]", event["pending"])
    texts = await thread_sends.typed_texts(pool, thread_id, [message["text"] for message in pending])
    return event | {"pending": [message | {"text": text} for message, text in zip(pending, texts, strict=True)]}


class SubscribeFrame(ContractModel):
    type: Literal["subscribe"]
    thread_id: str
    cursor: engine.Cursor | None = None


class UnsubscribeFrame(ContractModel):
    type: Literal["unsubscribe"]
    thread_id: str


ClientFrame = TypeAdapter[SubscribeFrame | UnsubscribeFrame](SubscribeFrame | UnsubscribeFrame)

# The open sockets of each user in this process, the receivers of their `threads_changed` frames.
_connections_by_user: dict[UUID, set[_ThreadConnection]] = {}


class _ChangeRelay[Payload]:
    """The process's one LISTEN for one kind of thread change, held while any thread socket is open.

    - Each payload becomes a frame to the sockets subscribed to its thread, through *frame_of*: `(thread id, frame)`;
      a None frame leaves only the summary change to tell
    - *changes_summary*: the change shows in the thread's summary, so its owner's other sockets hear `threads_changed` too
    """

    def __init__(
        self,
        frame_type: str,
        changes: Callable[[], AbstractAsyncContextManager[AsyncIterator[Payload]]],
        frame_of: Callable[[Payload], tuple[str, Frame | None]],
        *,
        changes_summary: bool = False,
    ) -> None:
        self._frame_type = frame_type
        self._changes = changes
        self._frame_of = frame_of
        self._changes_summary = changes_summary
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Listen unless already listening; returns once the LISTEN stands or its first attempt failed."""
        if self._task is not None:
            return
        has_tried = asyncio.Event()
        self._task = asyncio.create_task(self._relay_forever(has_tried))
        await has_tried.wait()

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _relay_forever(self, has_tried: asyncio.Event) -> None:
        has_missed_changes = False
        while True:
            try:
                async with self._changes() as payloads:
                    if has_missed_changes:
                        # Only now: a page that read again before the LISTEN could miss a change again
                        _reconnect_all_sockets()
                        has_missed_changes = False
                    has_tried.set()
                    async for payload in payloads:
                        thread_id, frame = self._frame_of(payload)
                        if frame is not None:
                            self._announce(thread_id, frame)
                        if self._changes_summary:
                            await _announce_to_owner(thread_id)
            except Exception:
                # Like `backend.sync`'s listener: a lost LISTEN is retried, sockets keep working meanwhile.
                log.exception("Listening for %s failed; retrying", self._frame_type)
            has_missed_changes = True
            has_tried.set()
            await asyncio.sleep(CHANGES_LISTEN_RETRY_SECONDS)

    def _announce(self, thread_id: str, frame: Frame) -> None:
        """Tell this process's sockets subscribed to the thread."""
        for connections in _connections_by_user.values():
            for connection in connections:
                if thread_id in connection.subscriptions:
                    connection.post(frame)


def _reconnect_all_sockets() -> None:
    for connections in _connections_by_user.values():
        for connection in connections:
            connection.request_reconnect()


def _changed_frame(frame_type: str) -> Callable[[str], tuple[str, Frame]]:
    """A changed thread id as its `{type: <frame_type>, threadId}` frame."""
    return lambda thread_id: (thread_id, {"type": frame_type, "threadId": thread_id})


def _summary_change_only(thread_id: str) -> tuple[str, None]:
    return thread_id, None


class NoticeView(ContractModel):
    id: str
    level: NoticeLevel
    text: str
    action: JsonValue = None
    at: datetime


def _tool_notice_frame(notice: ToolNotice) -> tuple[str, Frame]:
    view = NoticeView(id=notice.notice_id, level=notice.level, text=notice.text, action=notice.action, at=notice.at)
    notice_json = view.model_dump(mode="json", by_alias=True, exclude_none=True)
    return notice.thread_id, {"type": "tool_notice", "threadId": notice.thread_id, "notice": notice_json}


# Each LISTEN opens on the pool of the moment it starts (tests swap the pool).
_change_relays = (
    _ChangeRelay("threads_changed", lambda: thread_changes(get_pool()), _summary_change_only, changes_summary=True),
    _ChangeRelay("secrets_changed", lambda: get_thread_secrets().changes(), _changed_frame("secrets_changed"), changes_summary=True),
    _ChangeRelay("ui_parts_changed", lambda: get_thread_ui_parts().changes(), _changed_frame("ui_parts_changed")),
    _ChangeRelay("tool_status_changed", lambda: get_thread_tool_status().changes(), _changed_frame("tool_status_changed")),
    _ChangeRelay("tool_notice", lambda: get_thread_tool_status().notices(), _tool_notice_frame),
)


def _users_with_sockets() -> list[UUID]:
    return [user_id for user_id, connections in _connections_by_user.items() if connections]


def _listed_threads(user_id: UUID) -> list[str]:
    return ThreadOwners(deps.get_postgres_pool(), user_id).listed()


def _is_listed_for(user_id: UUID, thread_id: str) -> bool:
    return ThreadOwners(deps.get_postgres_pool(), user_id).is_listed(thread_id)


def _is_subscribed_by(user_id: UUID, thread_id: str) -> bool:
    """Whether a socket of the user relays the thread, whose own relay then announces its summary changes."""
    return any(thread_id in connection.subscriptions for connection in _connections_by_user.get(user_id, ()))


def _is_change_announced_to(user_id: UUID, thread_id: str) -> bool:
    return ThreadOwners(deps.get_postgres_pool(), user_id).is_change_announced(thread_id)


async def _announce_to_owner(thread_id: str) -> None:
    for user_id in _users_with_sockets():
        if await asyncio.to_thread(_is_change_announced_to, user_id, thread_id):
            announce_changed(user_id, thread_id)


class _SummaryWatch:
    """The process's one engine event stream over all threads, held while any thread socket is open.

    - A summary-changing event of a listed thread whose owner has a socket here becomes their `threads_changed`;
      a thread one of the owner's sockets subscribes to is left to that subscription's relay
    - After a drop it resumes from its last cursor; where it cannot (a refused cursor, or it had no cursor yet), it
      announces every listed thread of each user with a socket once the stream stands again
    """

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._watch_forever())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _watch_forever(self) -> None:
        cursor: engine.Cursor | None = None
        has_missed_events = False
        while True:
            try:
                stream = await engine.open_all_events(cursor)
                if has_missed_events:
                    await self._announce_all_listed()
                    has_missed_events = False
                async for event in stream:
                    if event.get("type") in SUMMARY_EVENT_TYPES:
                        await self._announce_to_owner(str(event.get("session")))
                    cursor = str(event["cursor"])
            except engine.EngineRejected as exc:
                if _is_refused_resume(exc, cursor):
                    cursor = None
                    has_missed_events = True
                    continue
                log.warning("Watching all threads' events was refused; retrying: %s", exc)
            except Exception:
                # Like `_ChangeRelay`: a lost stream is retried, sockets keep working meanwhile.
                log.exception("Watching all threads' events failed; retrying")
            # Without a cursor nothing replays what happens until the stream stands again.
            has_missed_events = has_missed_events or cursor is None
            await asyncio.sleep(CHANGES_LISTEN_RETRY_SECONDS)

    async def _announce_to_owner(self, thread_id: str) -> None:
        for user_id in _users_with_sockets():
            if _is_subscribed_by(user_id, thread_id):
                continue
            if await asyncio.to_thread(_is_listed_for, user_id, thread_id):
                announce_changed(user_id, thread_id)

    async def _announce_all_listed(self) -> None:
        for user_id in _users_with_sockets():
            listed = await asyncio.to_thread(_listed_threads, user_id)
            if listed:
                announce_changed(user_id, *listed)


_summary_watch = _SummaryWatch()


def _is_refused_resume(exc: engine.EngineRejected, cursor: engine.Cursor | None) -> bool:
    """Whether the engine refused to resume from *cursor*: retrying the same cursor cannot help."""
    is_invalid_cursor = cursor is not None and exc.code == INVALID_INPUT
    return exc.code == CURSOR_EXPIRED or is_invalid_cursor


def _error_frame(thread_id: str, error_status: int, message: str) -> Frame:
    return {"type": "error", "threadId": thread_id, "status": error_status, "message": message}


def announce_changed(user_id: UUID, *thread_ids: str) -> None:
    """Tell the user's sockets in this process that these threads' summaries changed."""
    for connection in _connections_by_user.get(user_id, ()):
        connection.post({"type": "threads_changed", "threadIds": list(thread_ids)})


def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]:
    """Announces a changed thread to the request user's sockets."""
    return lambda thread_id: announce_changed(identity.user_id, thread_id)


AnnounceChanged = Annotated[Callable[[str], None], Depends(get_change_announcer)]


def _matches_filter(summary: engine.ThreadSummary, archived: bool | None, cwd: str | None) -> bool:
    is_archive_match = archived is None or summary.archived == archived
    is_cwd_match = cwd is None or summary.cwd == cwd
    return is_archive_match and is_cwd_match


@http_router.get("/harnesses")
async def get_harnesses() -> list[engine.Harness]:
    return await engine.harnesses()


def _read_only_summaries(imports: list[ImportedThread]) -> list[engine.ThreadSummary]:
    """Summaries of read-only imports from their files; one whose file is gone is left out."""
    summaries = [thread_imports.read_only_summary(imported) for imported in imports]
    return [summary for summary in summaries if summary is not None]


def _with_imports(
    summaries: list[engine.ThreadSummary], imports_by_thread: dict[str, ImportedThread]
) -> list[engine.ThreadSummary]:
    """Engine summaries with their import facts; reads the original files of continuable imports."""
    return [thread_imports.with_imported(summary, imports_by_thread.get(summary.thread_id)) for summary in summaries]


async def _with_open_secrets(summaries: list[engine.ThreadSummary]) -> list[engine.ThreadSummary]:
    """The summaries, a running thread that asks the user for a secret as `waiting`."""
    running_ids = [summary.thread_id for summary in summaries if summary.status == "running"]
    if not running_ids:
        return summaries
    waiting_ids = await asyncio.to_thread(get_thread_secrets().threads_with_open_requests, running_ids)
    return [
        summary.model_copy(update={"status": "waiting"}) if summary.thread_id in waiting_ids else summary
        for summary in summaries
    ]


def _with_supervisors(summaries: list[engine.ThreadSummary]) -> list[engine.ThreadSummary]:
    supervisor_ids = supervisor_session_ids()
    return [
        summary.model_copy(update={"is_supervisor": True})
        if summary.harness_session_id in supervisor_ids or summary.thread_id in supervisor_ids
        else summary
        for summary in summaries
    ]


async def _summaries(thread_ids: list[str], imports_by_thread: dict[str, ImportedThread]) -> list[engine.ThreadSummary]:
    """Summaries of the threads in *thread_ids* order: engine threads from the engine, read-only imports from files."""
    read_only_imports = [
        imports_by_thread[thread_id]
        for thread_id in thread_ids
        if thread_id in imports_by_thread and imports_by_thread[thread_id].is_read_only
    ]
    read_only_ids = {imported.thread_id for imported in read_only_imports}
    engine_summaries = await engine.list_threads([thread_id for thread_id in thread_ids if thread_id not in read_only_ids])
    engine_summaries = await _with_open_secrets(engine_summaries)
    engine_summaries = await asyncio.to_thread(_with_supervisors, engine_summaries)
    read_only_summaries = await asyncio.to_thread(_read_only_summaries, read_only_imports)
    engine_summaries = await asyncio.to_thread(_with_imports, engine_summaries, imports_by_thread)
    summaries_by_id = {summary.thread_id: summary for summary in engine_summaries}
    summaries_by_id |= {summary.thread_id: summary for summary in read_only_summaries}
    return [summaries_by_id[thread_id] for thread_id in thread_ids if thread_id in summaries_by_id]


async def _listed_thread_ids(owners: ThreadOwners, imports: ThreadImports) -> list[str]:
    """The ids lists show, newest registered first; without import originals their import shows."""
    listed = await asyncio.to_thread(owners.listed)
    hidden_originals = await asyncio.to_thread(thread_imports.hidden_original_ids, imports, listed)
    return [thread_id for thread_id in listed if thread_id not in hidden_originals]


async def list_user_threads(
    owners: ThreadOwners, imports: ThreadImports, only: Collection[str] | None = None
) -> list[engine.ThreadSummary]:
    """The user's threads but side questions, newest registered first; those of *only* when given."""
    listed = await _listed_thread_ids(owners, imports)
    if only is not None:
        listed = [thread_id for thread_id in listed if thread_id in only]
    imports_by_thread = await asyncio.to_thread(imports.by_threads, listed)
    return await _summaries(listed, imports_by_thread)


# Concurrent thread lists (several tabs) must not both find a repository unmounted and give it two projects.
_MOUNTING_THREAD_REPOSITORIES = threading.Lock()


def _mount_thread_repositories(summaries: list[engine.ThreadSummary], roots: FileRoots, projects: ProjectStore) -> None:
    """Mount the repository of every thread, each new mount with its project, so files and contexts work there."""
    with _MOUNTING_THREAD_REPOSITORIES:
        for folder in roots.mount_repositories_of(summary.cwd for summary in summaries):
            repository_index.add(folder)
            projects.ensure_folder_project(str(folder))


@http_router.get("")
async def get_threads(
    owners: Owners,
    imports: Imports,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    archived: bool | None = None,
    cwd: str | None = None,
    thread_id: Annotated[list[str] | None, Query(alias="threadId")] = None,
) -> list[engine.ThreadSummary]:
    """The user's threads but side questions, newest registered first; a filter left out does not filter.

    - *thread_id* names the threads to answer, so a client re-reads the changed ones alone; one no list shows is left out
    - Mounts the repositories of the threads read, those *archived* and *cwd* filter out included
    """
    summaries = await list_user_threads(owners, imports, thread_id)
    await asyncio.to_thread(_mount_thread_repositories, summaries, roots, projects)
    return [summary for summary in summaries if _matches_filter(summary, archived, cwd)]


@http_router.post("")
async def post_thread(
    body: NewThreadBody, owners: Owners, configs: Configs, pool: Pool, identity: Identity
) -> engine.ThreadSummary:
    """Start a thread in *cwd*, or in a factory workspace of its own when its resolved place sets `worktree`.

    - A folder in no repository registered with the factory starts as without `worktree`; any other refusal fails
    """
    config = ThreadConfig(role=body.role or engine.CODING_ROLE, deviations=Deviations.of_model(body.model))
    cwd = Path(body.cwd)
    resolution = await engine.resolve(cwd, config.role, config.deviations)
    opened = None
    if resolution.worktree:
        owner = str(identity.user_id)
        opened = await factory_result(thread_workspaces.open_workspace(cwd, body.title or cwd.name, owner, body.branch))
    if opened is None:
        return await _create_registered_thread(cwd, config, body.title, owners, configs)
    return await _start_in_workspace(opened, config, body.title, owners, configs, pool)


async def _create_registered_thread(
    cwd: Path, config: ThreadConfig, title: str | None, owners: ThreadOwners, configs: ThreadConfigs
) -> engine.ThreadSummary:
    summary = await engine.create_thread(cwd, config.deviations, role=config.role, title=title)
    await asyncio.to_thread(owners.register, summary.thread_id)
    await asyncio.to_thread(configs.create, summary.thread_id, config)
    return summary


async def _start_in_workspace(
    opened: OpenedWorkspace,
    config: ThreadConfig,
    title: str | None,
    owners: ThreadOwners,
    configs: ThreadConfigs,
    pool: ConnectionPool,
) -> engine.ThreadSummary:
    """A thread in the workspace's folder that reads its context file; a thread that does not start releases it."""
    workspace_config = config.model_copy(update={"deviations": opened.with_context_file(config.deviations)})
    try:
        summary = await _create_registered_thread(opened.folder, workspace_config, title, owners, configs)
        await thread_workspaces.bind_opener(pool, summary.thread_id, opened)
    except BaseException:
        await thread_workspaces.release_unbound(opened.workspace.id)
        raise
    return summary


# Declared before the `/{thread_id}` routes, which would otherwise take `defaults` for a thread id.
@http_router.get("/defaults")
async def get_defaults(
    cwd: str, role: Annotated[str, Query(pattern=ROLE_NAME_PATTERN)] = engine.CODING_ROLE
) -> engine.NewThreadDefaults:
    """The harness, model and thinking a new thread of *role* in *cwd* starts on without deviations, and the layer of the model."""
    resolution = await engine.resolve(Path(cwd), role)
    return engine.NewThreadDefaults(
        harness=resolution.harness,
        model=resolution.model,
        thinking=resolution.thinking,
        model_place=resolution.place_of("model"),
    )


@http_router.get("/branches")
async def get_branches(cwd: str) -> WorkspaceTargets | None:
    """The branches a new thread in *cwd* can start from; null when it would get no workspace of its own."""
    resolution = await engine.resolve(Path(cwd), engine.CODING_ROLE)
    return await factory_result(thread_workspaces.workspace_targets(Path(cwd))) if resolution.worktree else None


@http_router.get("/skills")
async def get_skills() -> list[engine.SkillSummary]:
    """The user's skill library: a message opening with `$<name>` hands that skill to the agent."""
    return await engine.skills()


@http_router.get("/search")
async def get_search(owners: Owners, imports: Imports, q: str) -> list[engine.ThreadSearchResult]:
    listed = await _listed_thread_ids(owners, imports)
    return await engine.search_threads(listed, q)


def session_roots() -> tuple[Path, ...]:
    """Where legacy session files are searched."""
    return pi_session_files.session_roots()


SessionRoots = Annotated[tuple[Path, ...], Depends(session_roots)]
SESSION_NOT_FOUND = "Session not found"


async def _legacy_session_file(session_id: str, roots: tuple[Path, ...]) -> Path:
    path = await asyncio.to_thread(pi_session_files.find_session_file, session_id, roots)
    if path is None:
        raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
    return path


@http_router.get("/legacy/{session_id}/items")
async def get_legacy_items(session_id: str, roots: SessionRoots) -> LegacyItemsAnswer:
    """The active branch of a session file that is not a thread; `complete` is false when a line did not parse."""
    path = await _legacy_session_file(session_id, roots)
    transcript = await asyncio.to_thread(pi_session_files.read_transcript, path, session_id)
    return LegacyItemsAnswer(items=transcript.items, complete=transcript.is_complete)


@http_router.get("/legacy/{session_id}/images/{entry_id}/{image_index}")
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response:
    """An image of a legacy session entry; a stored type other than `image/*` is treated as absent."""
    path = await _legacy_session_file(session_id, roots)
    image = await asyncio.to_thread(pi_session_files.read_image, path, entry_id, image_index)
    if image is None or not re.fullmatch(IMAGE_MIME_PATTERN, image.mime_type):
        raise HTTPException(status_code=404, detail="Image not found")
    headers = {"X-Content-Type-Options": "nosniff", **content_policy(image.mime_type)}
    return Response(content=image.data, media_type=image.mime_type, headers=headers)


# Declared before the `/{thread_id}` routes, which would otherwise take `usage` for a thread id.
@http_router.get("/usage")
async def get_harness_usage() -> list[engine.HarnessUsage]:
    """The subscription meters of every harness that reports them."""
    return await engine.harness_usage()


@http_router.get("/usage/report")
async def get_usage_report(
    time_range: Annotated[usage_report.TimeRange, Query(alias="range")] = "30d",
    granularity: usage_report.Granularity = "daily",
    refresh: bool = False,
) -> dict[str, Any]:
    """Tokens and cost of every harness's sessions on every host of the network, for the usage dashboard (`lib.usage_report`).

    The backend refreshes the data every few minutes; `refresh` reads this host's changed session files first.
    """
    if refresh:
        await asyncio.to_thread(usage_report.refresh, get_postgres_pool())
    names = await machines.host_names()
    return await asyncio.to_thread(usage_report.usage_report, get_postgres_pool(), time_range, granularity, names)


@http_router.get("/usage/changes")
def get_usage_changes(after: Annotated[int, Query(ge=0)] = 0, feed: UUID | None = None) -> usage_sync.UsageChanges:
    """This host's usage records that another host of the user does not hold yet (`lib.usage_sync`)."""
    return usage_sync.changes_after(get_postgres_pool(), feed, after)


@http_router.get("/{thread_id}")
async def get_thread(thread_id: OwnedThread, imports: Imports) -> engine.ThreadSummary:
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is None or not imported.is_read_only:
        # Without `_with_open_secrets`: an open view follows the engine's status, and no event ends a secret's `waiting`
        summary = await engine.get_thread(thread_id)
        return await asyncio.to_thread(thread_imports.with_imported, summary, imported)
    summary = await asyncio.to_thread(thread_imports.read_only_summary, imported)
    if summary is None:
        raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
    return summary


@http_router.get("/{thread_id}/items")
async def get_items(
    thread_id: OwnedThread,
    imports: Imports,
    owners: Owners,
    before: Annotated[str | None, Query()] = None,
    since: Annotated[str | None, Query()] = None,
    whole: Annotated[bool, Query()] = False,
) -> ItemsAnswer:
    """
    A page of the persisted transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`).

    `since` widens it back to that item, `whole` to the transcript's first.

    Without unread extension output and with long tool outputs shortened.
    """
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is not None and imported.is_read_only:
        return ItemsAnswer(items=[], earlier=None)
    items = await engine.items(thread_id)
    forked_at = await asyncio.to_thread(owners.side_question_created_at, thread_id)
    if forked_at is not None:
        # The inherited copy can be megabytes, and the panel shows only what was asked in the fork
        items = [item for item in items if datetime.fromisoformat(str(item["at"])) > forked_at]
    shortener = engine.OutputShortener()
    # Before the cut: the shortener reads a result's tool from the call it saw
    shown = [shortener.shorten(item) for item in engine.without_unread_output(items)]
    try:
        page, earlier = engine.transcript_page(shown, before, since=since, whole=whole)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Transcript item not found") from error
    left_out = EarlierItemsAnswer(before=earlier.cursor, tool_names=earlier.tool_names) if earlier else None
    return ItemsAnswer(items=page, earlier=left_out)


@http_router.get("/{thread_id}/tool-outputs/{call_id:path}", dependencies=[Depends(engine_thread)])
async def get_tool_output(thread_id: OwnedThread, call_id: str, response: Response) -> ToolOutputAnswer:
    """The whole output of an ended tool call, whose items carry it shortened."""
    output = await engine.tool_output(thread_id, call_id)
    if output is None:
        raise HTTPException(status_code=404, detail="Tool output not found")
    # An ended call's output never changes, and each read makes the engine rebuild the transcript
    response.headers["Cache-Control"] = "private, max-age=31536000, immutable"
    return ToolOutputAnswer(output=output)


@http_router.get("/{thread_id}/history")
async def get_history(thread_id: OwnedThread, imports: Imports) -> LegacyItemsAnswer:
    """An imported thread's items from before its import, read from the original file."""
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is None:
        raise HTTPException(status_code=404, detail=NOT_IMPORTED)
    history = await asyncio.to_thread(thread_imports.read_history, imported)
    if history is None:
        raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
    return LegacyItemsAnswer(items=history.items, complete=history.is_complete)


@http_router.get("/{thread_id}/images/{image_id:path}", dependencies=[Depends(engine_thread)])
async def get_image(
    image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)], thumbnail: bool = False
) -> Response:
    """An image a transcript item refers to, served as *mime*, its `ImageRef`'s type, or as a small WebP *thumbnail*."""
    content = await engine.image(image_id, mime)
    if thumbnail and (small := await asyncio.to_thread(image_thumbnail, content)) is not None:
        content, mime = small, THUMBNAIL_MIME
    # An image id never gets other bytes: the browser may keep it, each fetch runs through the engine
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, max-age=31536000, immutable",
        **content_policy(mime),
    }
    return Response(content=content, media_type=mime, headers=headers)


@http_router.post("/{thread_id}/send", status_code=204, dependencies=[changes_thread])
async def post_send(thread_id: EngineThread, body: SendBody, pool: Pool) -> None:
    """Send the text after the output of every `!` run since the last send, a workspace conflict not told yet first."""
    images = [engine.ImageRef(mime_type=image.mime_type, data=image.data) for image in body.images]
    try:
        with http_errors((WorkspaceEnded, 409, None)):
            await factory_result(thread_sends.send(pool, thread_id, body.text, images, body.mode))
    except engine.EngineOutdated as exc:
        detail = {"code": ENGINE_OUTDATED, "message": await _engine_update_message()}
        raise HTTPException(status_code=503, detail=detail) from exc


async def _engine_update_message() -> str:
    """What the engine's replacement waits for: it happens once no session of any user runs a turn."""
    try:
        running = sum(session.status == "running" for session in await engine.list_sessions())
    except (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed):
        running = 0  # the count is a hint: without it the send is still refused as one to repeat
    if running == 0:
        return "The engine must be updated before this session can go on"
    sessions = "1 session is" if running == 1 else f"{running} sessions are"
    return f"The engine must be updated before this session can go on, and {sessions} still running"


@http_router.post("/{thread_id}/shell", dependencies=[changes_thread])
async def post_shell(thread_id: EngineThread, body: ShellBody, ui_parts: UiParts, pool: Pool) -> ShellAnswer:
    """Run the command in the thread's folder and record it; with `context` its output goes with the next send.

    - It runs read-only in the repository's main checkout where the thread reads that; 409 after a release
    """
    with http_errors((WorkspaceEnded, 409, None)):
        place = await factory_result(thread_workspaces.shell_place(pool, thread_id))
    with http_errors((OSError, 422, None)):
        run = await thread_shell.run_shell(body.command, place.folder, is_read_only=place.is_read_only)
    await asyncio.to_thread(ui_parts.add, thread_id, thread_shell.shell_part(body.command, run, body.context))
    return ShellAnswer(output=run.output, exit_code=run.exit_code, truncated=run.is_truncated)


@http_router.post("/{thread_id}/interrupt", status_code=204, dependencies=[changes_thread])
async def post_interrupt(thread_id: EngineThread, secrets: Secrets) -> None:
    """Stop the running turn; the secrets it asked for are declined, as nobody waits for them any more."""
    await engine.interrupt(thread_id)
    await asyncio.to_thread(secrets.decline_open, thread_id)


@http_router.put("/{thread_id}/model", status_code=204, dependencies=[changes_thread])
async def put_model(thread_id: EngineThread, body: ModelBody, configs: Configs, announce: AnnounceChanged) -> None:
    """Switch the model, then pin it in the record; a switch the engine refuses (another harness) changes no record."""
    await engine.set_model(thread_id, body.model)
    await asyncio.to_thread(configs.set_model, thread_id, body.model)
    announce(thread_id)


@http_router.get("/{thread_id}/configuration", response_model_exclude_unset=True)
async def get_configuration(thread_id: OwnedThread, configs: Configs) -> ThreadConfiguration:
    """The thread's role and deviations, and what they resolve to now with where each value comes from."""
    config = await asyncio.to_thread(configs.get, thread_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Thread has no configuration record")
    summary = await engine.get_thread(thread_id)
    resolution = await engine.resolve(Path(summary.cwd), config.role, config.deviations)
    return ThreadConfiguration(role=config.role, deviations=config.deviations, **resolution.model_dump(exclude_unset=True))


@http_router.put("/{thread_id}/pin", status_code=204, dependencies=[changes_thread])
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None:
    await engine.set_pinned(thread_id, body.pinned)
    announce(thread_id)


@http_router.put("/{thread_id}/title", status_code=204, dependencies=[changes_thread])
async def put_title(thread_id: EngineThread, body: TitleBody, announce: AnnounceChanged) -> None:
    await engine.rename_thread(thread_id, body.title)
    announce(thread_id)


async def _release_opened_workspace(pool: ConnectionPool, thread_id: str) -> None:
    with http_errors(((SessionsAtWork, WorkspaceEnded), 409, None)):
        await factory_result(thread_workspaces.release_opened(pool, thread_id))


@http_router.post("/{thread_id}/archive", status_code=204, dependencies=[changes_thread])
async def post_archive(
    thread_id: OwnedThread, body: ArchiveBody, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None:
    """A read-only import keeps its archived state in its record, every other thread in the engine.

    - Archiving the thread a workspace was opened for ends its turn and releases the workspace first; a refused release,
      as while a fork or side question works in it (409), fails the archive
    """
    if body.archived:
        await _release_opened_workspace(pool, thread_id)
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is not None and imported.is_read_only:
        await asyncio.to_thread(imports.set_archived, thread_id, body.archived)
    else:
        await engine.set_archived(thread_id, body.archived)
        announce(thread_id)


async def _delete_side_questions(owners: ThreadOwners, thread_id: str) -> None:
    """Delete the thread's side questions, running ones too; one the engine no longer has is only forgotten."""
    for side_question_id in await asyncio.to_thread(owners.side_questions, thread_id):
        with suppress(engine.ThreadNotFound):
            await engine.delete_thread(side_question_id)
        await asyncio.to_thread(owners.forget, side_question_id)


@http_router.delete("/{thread_id}", status_code=204, dependencies=[changes_thread])
async def delete_thread(
    thread_id: OwnedThread, owners: Owners, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None:
    """Forgetting the owner drops an import's record too; a read-only import has no engine thread to delete.

    - Deleting the thread a workspace was opened for ends its turn and releases the workspace first; a refused release, as
      while a fork or side question works in it (409), fails the delete
    """
    await _release_opened_workspace(pool, thread_id)
    await _delete_side_questions(owners, thread_id)
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is None or not imported.is_read_only:
        await engine.delete_thread(thread_id)
    await asyncio.to_thread(owners.forget, thread_id)
    announce(thread_id)


@http_router.get("/{thread_id}/commands")
async def get_commands(thread_id: EngineThread) -> list[engine.HarnessCommand]:
    return await engine.commands(thread_id)


@http_router.post("/{thread_id}/command", status_code=204, dependencies=[changes_thread])
async def post_command(thread_id: EngineThread, body: CommandBody, pool: Pool) -> None:
    """Run the harness command where the thread's next turn belongs, as it can start one; 409 after a release."""
    with http_errors((WorkspaceEnded, 409, None)):
        await factory_result(thread_sends.run_command(pool, thread_id, body.name, body.args))


@http_router.post("/{thread_id}/dialogs/{dialog_id}", status_code=204, dependencies=[changes_thread])
async def post_dialog_answer(thread_id: EngineThread, dialog_id: str, body: DialogAnswerBody) -> None:
    await engine.answer_dialog(thread_id, dialog_id, body.answer)


@http_router.get("/{thread_id}/context-usage")
async def get_context_usage(thread_id: EngineThread) -> JsonValue:
    return await engine.context_usage(thread_id)


@http_router.get("/{thread_id}/context-breakdown", response_model_exclude_unset=True)
async def get_context_breakdown(thread_id: EngineThread) -> engine.ContextBreakdown:
    return await engine.context_breakdown(thread_id)


@http_router.get("/{thread_id}/pending")
async def get_pending(thread_id: EngineThread, pool: Pool) -> list[engine.PendingMessage]:
    """The messages waiting for delivery, oldest first, as the user typed them."""
    pending = await engine.pending_messages(thread_id)
    texts = await thread_sends.typed_texts(pool, thread_id, [message.text for message in pending])
    return [message.model_copy(update={"text": text}) for message, text in zip(pending, texts, strict=True)]


@http_router.post("/{thread_id}/pending/{message_id}/take-back", dependencies=[changes_thread])
async def post_take_back_pending(thread_id: EngineThread, message_id: str, pool: Pool) -> engine.TakenBackMessage:
    """Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone."""
    with http_errors((WorkspaceEnded, 409, None)):
        return await thread_sends.take_back(pool, thread_id, message_id)


@http_router.post("/{thread_id}/pending/{message_id}/steer", status_code=204, dependencies=[changes_thread])
async def post_steer_pending(thread_id: EngineThread, message_id: str) -> None:
    """Give a waiting follow-up to the running turn instead of a turn of its own; refused as a take-back."""
    await engine.steer_pending(thread_id, message_id)


@http_router.post("/{thread_id}/remove-turn", dependencies=[changes_thread])
async def post_remove_turn(thread_id: EngineThread, body: RemoveTurnBody, announce: AnnounceChanged) -> RemoveTurnAnswer:
    """Remove the turn and every later one; a dry run only answers which, and announces nothing."""
    dropped_turns = await engine.remove_turn(thread_id, body.turn, body.dry_run, body.restore_files)
    if not body.dry_run:
        announce(thread_id)
    return RemoveTurnAnswer(dropped_turns=dropped_turns)


@http_router.get("/{thread_id}/tool-status")
async def get_tool_status(thread_id: OwnedThread, tool_status: ToolStatus) -> ToolStatusAnswer:
    """The tool-server status lines set now on the thread."""
    lines = await asyncio.to_thread(tool_status.lines, thread_id)
    return ToolStatusAnswer(lines=[StatusLineView.of(line) for line in lines])


@http_router.get("/{thread_id}/secrets")
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer:
    """The thread's open secret requests, oldest first."""
    open_requests = await asyncio.to_thread(secrets.open_requests, thread_id)
    return SecretRequestsAnswer(requests=[SecretRequestView.of(request) for request in open_requests])


@http_router.post("/{thread_id}/secrets/{request_id}", status_code=204)
async def post_secret_answer(thread_id: OwnedThread, request_id: str, body: SecretAnswerBody, secrets: Secrets) -> None:
    """Answer an open request with a reference that resolves now or with a value genai-host takes, or decline it."""
    with http_errors((SecretRequestNotFound, 404, SECRET_REQUEST_NOT_FOUND), (SecretReferenceRefused, 422, None)):
        if body.reference is not None:
            await asyncio.to_thread(secrets.answer, thread_id, request_id, body.reference)
        elif body.value is not None:
            await asyncio.to_thread(secrets.require_open, thread_id, request_id)
            await genai_host.put_secret_value(request_id, thread_id, body.value.get_secret_value())
            await asyncio.to_thread(secrets.answer_by_value, thread_id, request_id)
        else:
            await asyncio.to_thread(secrets.decline, thread_id, request_id)


@http_router.get("/{thread_id}/ui-parts")
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer:
    """The thread's UI-only parts, oldest first."""
    parts = await asyncio.to_thread(ui_parts.parts, thread_id)
    return UiPartsAnswer(parts=[UiPartView.of(part) for part in parts])


@http_router.get("/{thread_id}/widgets/{widget_id}/page", response_class=HTMLResponse)
async def get_widget_page(thread_id: OwnedThread, widget_id: str, ui_parts: UiParts) -> HTMLResponse:
    """A widget's newest version as a page of its own; the sandbox gives it an opaque origin, so it reaches nothing of the app."""
    part = await asyncio.to_thread(ui_parts.widget, thread_id, widget_id)
    if part is None or not isinstance(part.content, dict):
        raise HTTPException(status_code=404, detail="Widget not found")
    return HTMLResponse(str(part.content.get("html", "")), headers=WIDGET_PAGE_HEADERS)


@http_router.post("/{thread_id}/widgets/{widget_id}/errors", status_code=204)
async def post_widget_error(thread_id: OwnedThread, widget_id: str, body: WidgetErrorBody, ui_parts: UiParts) -> None:
    """A script error of the shown widget; the agent gets it with the thread's next send, each one once per version."""
    await asyncio.to_thread(ui_parts.add_widget_error, thread_id, widget_id, body.message)


@http_router.get("/{thread_id}/checkpoints")
async def get_checkpoints(thread_id: OwnedThread) -> list[engine.Checkpoint]:
    """The checkpoints the thread can return to, oldest first."""
    return await engine.checkpoints(thread_id)


@http_router.get("/{thread_id}/usage")
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage:
    """The thread's token and cost sums over its ended turns."""
    return await engine.thread_usage(thread_id)


@http_router.post("/{thread_id}/fork", dependencies=[changes_thread])
async def post_fork(
    thread_id: OwnedThread, body: ForkBody, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary:
    """A new thread from the checkpoint with a copy of the parent's record, registered to the user before it is answered.

    - The fork works in its parent's workspace, if any, without releasing it
    """
    parent_config = await asyncio.to_thread(configs.get, thread_id)
    summary = await engine.fork(thread_id, body.checkpoint_id)
    await asyncio.to_thread(owners.register, summary.thread_id)
    await thread_workspaces.bind_to_parent(pool, summary.thread_id, thread_id)
    if parent_config is not None:
        await asyncio.to_thread(configs.create, summary.thread_id, parent_config)
    return summary


async def _latest_checkpoint(thread_id: str) -> engine.Checkpoint | None:
    """The thread's newest checkpoint; None when it has none or its harness keeps none."""
    try:
        checkpoints = await engine.checkpoints(thread_id)
    except engine.CapabilityUnsupported:
        return None
    return checkpoints[-1] if checkpoints else None


@http_router.post("/{thread_id}/side-questions", dependencies=[changes_thread])
async def post_side_question(
    thread_id: EngineThread, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary:
    """A hidden fork of the thread at its latest checkpoint for a /btw question; the thread itself is untouched.

    - Without a checkpoint it is a new thread of the parent's role and deviations; a parent without record (made
      before records existed) gives role `coding` on its current model. A reading parent's one is made read-only before
      anybody can use it, as a fork is by itself
    - The side question gets a copy of the parent's record, or of the one it was created with, and its workspace
    """
    config = await asyncio.to_thread(configs.get, thread_id)
    checkpoint = await _latest_checkpoint(thread_id)
    if checkpoint is None:
        parent = await engine.get_thread(thread_id)
        config = config or ThreadConfig(role=engine.CODING_ROLE, deviations=Deviations.of_model(parent.model))
        summary = await engine.create_thread(Path(parent.cwd), config.deviations, role=config.role)
        if parent.is_read_only:
            summary = await engine.move_thread(summary.thread_id, Path(parent.cwd), read_only=True)
    else:
        summary = await engine.fork(thread_id, checkpoint.id)
    await asyncio.to_thread(owners.register_side_question, summary.thread_id, thread_id)
    await thread_workspaces.bind_to_parent(pool, summary.thread_id, thread_id)
    if config is not None:
        await asyncio.to_thread(configs.create, summary.thread_id, config)
    return summary


@http_router.get("/{thread_id}/side-questions")
async def get_side_questions(thread_id: OwnedThread, owners: Owners) -> list[engine.ThreadSummary]:
    """The thread's side questions, oldest first."""
    side_question_ids = await asyncio.to_thread(owners.side_questions, thread_id)
    return await _summaries(side_question_ids, {})


@http_router.post("/{thread_id}/rewind", status_code=204, dependencies=[changes_thread])
async def post_rewind(thread_id: OwnedThread, body: RewindBody, announce: AnnounceChanged) -> None:
    """Return the thread to the checkpoint; its status and update time change."""
    await engine.rewind(thread_id, body.checkpoint_id, body.restore_files)
    announce(thread_id)


async def _serve(connection: _ThreadConnection) -> None:
    """Handle client frames until the browser leaves; a frame of no known shape closes the socket."""
    writer = asyncio.create_task(connection.write())
    _connections_by_user.setdefault(connection.user_id, set()).add(connection)
    try:
        for relay in _change_relays:
            await relay.start()
        _summary_watch.start()
        async for text in connection.websocket.iter_text():
            try:
                frame = ClientFrame.validate_json(text)
            except ValidationError:
                await connection.websocket.close(code=status.WS_1003_UNSUPPORTED_DATA)
                return
            if isinstance(frame, SubscribeFrame):
                await connection.subscribe(frame.thread_id, frame.cursor)
            else:
                connection.unsubscribe(frame.thread_id)
    finally:
        _connections_by_user[connection.user_id].discard(connection)
        connection.close()
        writer.cancel()
        if not any(_connections_by_user.values()):
            for relay in _change_relays:
                await relay.stop()
            await _summary_watch.stop()


@router.websocket(f"{PREFIX}/ws")
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None:
    # Refusals accept first: a close before the handshake becomes HTTP 403, and the browser sees 1006 for every case.
    await websocket.accept()
    if not is_allowed_websocket(websocket, identity):
        await websocket.close(code=POLICY_VIOLATION)
        return
    connection = _ThreadConnection(websocket, get_pool(), get_thread_owners(identity), get_thread_imports(), identity.user_id)
    await _serve(connection)


def _sendable_close_code(code: int | None, fallback: int) -> int:
    return fallback if code is None or code in UNSENDABLE_CLOSE_CODES else code


async def _panel_to_browser_stream(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Forward the panel's text frames until it leaves, then close genai-host's socket with the panel's code."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            code = _sendable_close_code(message.get("code"), status.WS_1000_NORMAL_CLOSURE)
            await upstream.close(code, message.get("reason") or "")
            return
        if (text := message.get("text")) is not None:
            await upstream.send(text)


async def _browser_stream_to_panel(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Forward genai-host's text frames until it closes."""
    async for message in upstream:
        if isinstance(message, str):
            await websocket.send_text(message)


async def _relay_browser_stream(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Relay both ways until either side closes, then close the other with the same code and reason."""
    relays = [
        asyncio.create_task(_panel_to_browser_stream(websocket, upstream)),
        asyncio.create_task(_browser_stream_to_panel(websocket, upstream)),
    ]
    try:
        await asyncio.wait(relays, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for relay in relays:
            relay.cancel()
        await asyncio.gather(*relays, return_exceptions=True)
        await upstream.close()
    if websocket.client_state == WebSocketState.CONNECTED:
        code = _sendable_close_code(upstream.close_code, status.WS_1011_INTERNAL_ERROR)
        with suppress(RuntimeError, ConnectionClosed):
            await websocket.close(code, upstream.close_reason or "")


@router.websocket(f"{PREFIX}/{{thread_id}}/browser")
async def thread_browser_socket(
    websocket: WebSocket, thread_id: str, identity: Annotated[RequestIdentity, Depends(get_request_identity)]
) -> None:
    # Refusals accept first, as `/ws` does: a close before the handshake reaches the browser as 1006 for every case.
    await websocket.accept()
    if not is_allowed_websocket(websocket, identity):
        await websocket.close(code=POLICY_VIOLATION)
        return
    try:
        await asyncio.to_thread(get_thread_owners(identity).require, thread_id)
    except ThreadNotOwned:
        await websocket.close(code=THREAD_NOT_OWNED_CLOSE_CODE, reason=THREAD_NOT_FOUND)
        return
    if await asyncio.to_thread(is_foreign_thread, thread_id):
        await websocket.close(code=POLICY_VIOLATION, reason=FOREIGN_THREAD)
        return
    try:
        upstream = await genai_host.open_browser_stream(thread_id)
    except genai_host.GenaiHostUnavailable as exc:
        reason = str(exc).encode()[:MAX_CLOSE_REASON_LENGTH].decode(errors="ignore")
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR, reason=reason)
        return
    await _relay_browser_stream(websocket, upstream)


router.include_router(http_router, prefix=PREFIX)
