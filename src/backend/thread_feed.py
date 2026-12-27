"""The hub behind the page's agent-thread WebSocket (contract threads-http-api): what reaches the open sockets of this process.

- `backend.routes.threads` checks origin and identity of `WS /api/threads/ws` and hands the accepted socket to `serve`;
  its other routes tell the hub of a summary they changed through `announce_changed`
- One socket per page; each subscribe checks ownership itself and answers a refusal as an `error` frame. A read-only
  import has no engine thread: its subscribe yields no events
- An accepted subscribe is answered with `subscribed` (contract thread-subscribed-frame) once the engine's event
  socket is connected, before its first `event`: what the browser reads from then on misses no event. A read-only
  import is answered at once
- A subscription relays `engine.events` as `event` frames, long tool outputs shortened; a refused cursor
  (`cursor_expired`, `invalid_input` on a resume) becomes a `resync` frame, so the browser reloads instead of retrying
  the same cursor
- `threads_changed` tells the owner's sockets that a listed thread is new or its summary changed, or that a factory
  agent's thread left the lists
  - On every worker: a registered, adopted or hidden thread, an archived read-only import
    (`lib.threads.thread_owners.thread_changes`) and a change of a thread's secret requests, each announced through Postgres by
    its own write
  - Only on the sockets of this process: after a route changed a summary in the engine or deleted a thread, and for the
    `SUMMARY_EVENT_TYPES` events of every listed thread (contract client-data-layer): a subscription's relay
    announces its thread, one all-threads engine stream (`engine.open_all_events`, held while any socket is open) the
    rest; when that stream cannot resume, every listed thread of each user with a socket is announced once
- `secrets_changed`, `ui_parts_changed`, `tool_status_changed` and `tool_notice` reach every socket subscribed to
  the thread on every worker: while any socket is open, the process holds one Postgres LISTEN each
  (`ThreadSecrets.changes`, `ThreadUiParts.changes`, `ThreadToolStatus.changes` and `.notices`), like the one for
  `thread_changes` ready before the first socket handles a frame
- `asks_changed` and `decided_changed` (contract decision-push), without content, reach every socket on every worker:
  the open asks or the decided entries changed (`lib.threads.decision_asks.decision_changes`, one LISTEN for both)
- Postgres repeats nothing sent while a LISTEN was down: once it stands again, this process's sockets are closed
  (1012), and the browser reconnects and reads again. A `tool_notice` sent meanwhile is lost: none is stored
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, suppress
from datetime import datetime
import logging
from typing import Literal, cast
from uuid import UUID

from fastapi import WebSocket
import psycopg
from psycopg_pool import ConnectionPool
from pydantic import JsonValue, TypeAdapter, ValidationError
from starlette import status

from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.model_access.genai_host import ContractModel
from lib.threads import engine, thread_sends
from lib.threads.decision_asks import decision_changes
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners, thread_changes
from lib.threads.thread_secrets import ThreadSecrets
from lib.threads.thread_tool_status import NoticeLevel, ThreadToolStatus, ToolNotice
from lib.threads.thread_ui_parts import ThreadUiParts

log = logging.getLogger(__name__)

THREAD_NOT_FOUND = "Thread not found"
CURSOR_EXPIRED = "cursor_expired"
INVALID_INPUT = "invalid_input"
# Engine events after which the thread's summary differs: lists re-read it. An open dialog makes a thread `waiting`.
SUMMARY_EVENT_TYPES = frozenset({"session.updated", "session.deleted", "dialog.requested", "dialog.ended"})
CHANGES_LISTEN_RETRY_SECONDS = 5

Frame = dict[str, JsonValue]


class _ThreadConnection:
    """One browser socket: its subscriptions and the outbox every frame goes through, so only one task writes."""

    def __init__(self, websocket: WebSocket, pool: ConnectionPool, user_id: UUID) -> None:
        self.websocket = websocket
        self.pool = pool
        self.owners = ThreadOwners(pool, user_id)
        self.imports = ThreadImports(pool)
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
            self.post(_subscribed_frame(thread_id, cursor))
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
            events = await engine.events(thread_id, cursor)
            self.post(_subscribed_frame(thread_id, cursor))
            async for event in events:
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
    """The process's one LISTEN for one kind of change, held while any thread socket is open.

    - Each payload becomes a frame through *frame_of*: `(thread id, frame)` for the sockets subscribed to that thread,
      `(None, frame)` for every socket; a None frame leaves only the summary change to tell
    - *changes_summary*: the change shows in the thread's summary, so its owner's other sockets hear `threads_changed` too
    """

    def __init__(
        self,
        frame_type: str,
        changes: Callable[[ConnectionPool], AbstractAsyncContextManager[AsyncIterator[Payload]]],
        frame_of: Callable[[Payload], tuple[str | None, Frame | None]],
        *,
        changes_summary: bool = False,
    ) -> None:
        self._frame_type = frame_type
        self._changes = changes
        self._frame_of = frame_of
        self._changes_summary = changes_summary
        self._task: asyncio.Task[None] | None = None

    async def start(self, pool: ConnectionPool) -> None:
        """Listen unless already listening; returns once the LISTEN stands or its first attempt failed."""
        if self._task is not None:
            return
        has_tried = asyncio.Event()
        self._task = asyncio.create_task(self._relay_forever(pool, has_tried))
        await has_tried.wait()

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _relay_forever(self, pool: ConnectionPool, has_tried: asyncio.Event) -> None:
        has_missed_changes = False
        while True:
            try:
                async with self._changes(pool) as payloads:
                    if has_missed_changes:
                        # Only now: a page that read again before the LISTEN could miss a change again
                        _reconnect_all_sockets()
                        has_missed_changes = False
                    has_tried.set()
                    async for payload in payloads:
                        thread_id, frame = self._frame_of(payload)
                        if frame is not None:
                            self._announce(thread_id, frame)
                        if self._changes_summary and thread_id is not None:
                            await _announce_to_owner(pool, thread_id)
            except Exception:
                # Like `backend.sync`'s listener: a lost LISTEN is retried, sockets keep working meanwhile.
                log.exception("Listening for %s failed; retrying", self._frame_type)
            has_missed_changes = True
            has_tried.set()
            await asyncio.sleep(CHANGES_LISTEN_RETRY_SECONDS)

    def _announce(self, thread_id: str | None, frame: Frame) -> None:
        """Tell this process's sockets subscribed to the thread, or all of them without one."""
        for connections in _connections_by_user.values():
            for connection in connections:
                if thread_id is None or thread_id in connection.subscriptions:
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


def _decision_frame(changed_list: str) -> tuple[None, Frame]:
    """A changed list of decisions as its `{type: <list>_changed}` frame to every socket."""
    return None, {"type": f"{changed_list}_changed"}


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


_change_relays = (
    _ChangeRelay("threads_changed", thread_changes, _summary_change_only, changes_summary=True),
    _ChangeRelay(
        "secrets_changed",
        lambda pool: ThreadSecrets(pool).changes(),
        _changed_frame("secrets_changed"),
        changes_summary=True,
    ),
    _ChangeRelay("ui_parts_changed", lambda pool: ThreadUiParts(pool).changes(), _changed_frame("ui_parts_changed")),
    _ChangeRelay("tool_status_changed", lambda pool: ThreadToolStatus(pool).changes(), _changed_frame("tool_status_changed")),
    _ChangeRelay("tool_notice", lambda pool: ThreadToolStatus(pool).notices(), _tool_notice_frame),
    _ChangeRelay("decisions_changed", decision_changes, _decision_frame),
)


def _users_with_sockets() -> list[UUID]:
    return [user_id for user_id, connections in _connections_by_user.items() if connections]


def _is_subscribed_by(user_id: UUID, thread_id: str) -> bool:
    """Whether a socket of the user relays the thread, whose own relay then announces its summary changes."""
    return any(thread_id in connection.subscriptions for connection in _connections_by_user.get(user_id, ()))


async def _announce_to_owner(pool: ConnectionPool, thread_id: str) -> None:
    for user_id in _users_with_sockets():
        if await asyncio.to_thread(ThreadOwners(pool, user_id).is_change_announced, thread_id):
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

    def start(self, pool: ConnectionPool) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._watch_forever(pool))

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _watch_forever(self, pool: ConnectionPool) -> None:
        cursor: engine.Cursor | None = None
        has_missed_events = False
        while True:
            try:
                stream = await engine.open_all_events(cursor)
                if has_missed_events:
                    await self._announce_all_listed(pool)
                    has_missed_events = False
                async for event in stream:
                    if event.get("type") in SUMMARY_EVENT_TYPES:
                        await self._announce_to_owner(pool, str(event.get("session")))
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

    async def _announce_to_owner(self, pool: ConnectionPool, thread_id: str) -> None:
        for user_id in _users_with_sockets():
            if _is_subscribed_by(user_id, thread_id):
                continue
            if await asyncio.to_thread(ThreadOwners(pool, user_id).is_listed, thread_id):
                announce_changed(user_id, thread_id)

    async def _announce_all_listed(self, pool: ConnectionPool) -> None:
        for user_id in _users_with_sockets():
            listed = await asyncio.to_thread(ThreadOwners(pool, user_id).listed)
            if listed:
                announce_changed(user_id, *listed)


_summary_watch = _SummaryWatch()


def _is_refused_resume(exc: engine.EngineRejected, cursor: engine.Cursor | None) -> bool:
    """Whether the engine refused to resume from *cursor*: retrying the same cursor cannot help."""
    is_invalid_cursor = cursor is not None and exc.code == INVALID_INPUT
    return exc.code == CURSOR_EXPIRED or is_invalid_cursor


def _subscribed_frame(thread_id: str, cursor: engine.Cursor | None) -> Frame:
    return {"type": "subscribed", "threadId": thread_id, "resumed": cursor is not None}


def _error_frame(thread_id: str, error_status: int, message: str) -> Frame:
    return {"type": "error", "threadId": thread_id, "status": error_status, "message": message}


def announce_changed(user_id: UUID, *thread_ids: str) -> None:
    """Tell the user's sockets in this process that these threads' summaries changed."""
    for connection in _connections_by_user.get(user_id, ()):
        connection.post({"type": "threads_changed", "threadIds": list(thread_ids)})


async def serve(websocket: WebSocket, pool: ConnectionPool, user_id: UUID) -> None:
    """Handle the user's accepted socket until the browser leaves; a frame of no known shape closes it."""
    connection = _ThreadConnection(websocket, pool, user_id)
    writer = asyncio.create_task(connection.write())
    _connections_by_user.setdefault(user_id, set()).add(connection)
    try:
        for relay in _change_relays:
            await relay.start(pool)
        _summary_watch.start(pool)
        async for text in websocket.iter_text():
            try:
                frame = ClientFrame.validate_json(text)
            except ValidationError:
                await websocket.close(code=status.WS_1003_UNSUPPORTED_DATA)
                return
            if isinstance(frame, SubscribeFrame):
                await connection.subscribe(frame.thread_id, frame.cursor)
            else:
                connection.unsubscribe(frame.thread_id)
    finally:
        _connections_by_user[user_id].discard(connection)
        connection.close()
        writer.cancel()
        if not any(_connections_by_user.values()):
            for relay in _change_relays:
                await relay.stop()
            await _summary_watch.stop()
