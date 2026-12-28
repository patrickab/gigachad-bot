"""Records how the backend performs (requests, socket messages, event loop lag) and starts the jobs on stored records.

- `RequestRecordsMiddleware` sees every request and socket, so no route records itself. It must be the outermost middleware:
  bytes are then the ones after compression, and refusals of the inner ones are recorded too
- Provides the areas `http.request`, `ws.sent`, `loop.stall` and `sample.loop`, and the trace: a request's
  `X-Trace-Id`, or a new one, is the current trace while the request runs and stands in its answer. A socket has none,
  it is not one action
- A request's `X-Page` header, set by the frontend, adds its cause, device, surface and size class to its record, and
  records an agent browser's request as instance `agent`. One that is not well-formed is ignored
- A name is a route template, never a path. An answer nothing routed, such as a UI file or a refusal, is `(no route)`
- An unhandled exception is recorded as status 500: Starlette answers it outside this middleware, without the trace header
- Socket bytes are the message's before the WebSocket compression, which the server does below ASGI
- `compact_forever` and `export_factory_figures_forever` run `perf.compact` and `perf.factory_export` as low-priority
  processes of their own, at start and then hourly. All backends of a machine may run them. What they print, such as
  broken lines left behind, goes to the backend's log, as does the stderr of a failed run
- Works with `lib.foundation.perf`; `backend.server` adds the middleware and starts the jobs
"""

import asyncio
from asyncio.subprocess import DEVNULL, PIPE
import contextlib
from functools import partial
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from lib.foundation.background import repeat
from lib.foundation.perf import Action, Outcome, action, record, tally
from lib.foundation.process_owner import owned_environment

PROCESS_NAME = "backend"
TRACE_HEADER = "x-trace-id"
PAGE_HEADER = "x-page"
NO_ROUTE = "(no route)"
# `<cause>;<device>;<surface>;<size class, or - for none>`, then `;agent` in an agent's browser
_PAGE = re.compile(
    r"(?P<cause>user|background);"
    r"(?P<device>phone|app|desktop);"
    r"(?P<surface>start|session|chat|canvas|document|workbench|board|task|plans|diff|plugin|sessions|files|other);"
    r"(?P<size>0|1-9|10-99|100-999|1000\+|-)"
    r"(?P<agent>;agent)?"
)
# Frames are written with their type first. Only that place is read: a `type` further in belongs to the content.
_MESSAGE_TYPE = re.compile(r'\{"type": ?"([A-Za-z][A-Za-z0-9_.-]{0,39})"')

LOOP_TICK_SECONDS = 0.05
LOOP_STALL_MS = 200
LOOP_SAMPLE_SECONDS = 10

REPOSITORY = Path(__file__).resolve().parents[2]
COMPACT_MODULE = "perf.compact"
COMPACT_INTERVAL_SECONDS = 60 * 60
FACTORY_EXPORT_MODULE = "perf.factory_export"
FACTORY_EXPORT_INTERVAL_SECONDS = 60 * 60


class RequestRecordsMiddleware:
    """Record every HTTP answer, and every message sent over a WebSocket."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        # FastAPI leaves the matched route in this dict. Made here, it is shared with the copies of the scope that inner
        # middlewares pass on, such as `TransferMiddleware` for a gzip request.
        scope.setdefault("fastapi", {})
        if scope["type"] == "http":
            await self._serve_request(scope, receive, send)
        else:
            await self.app(scope, receive, _recording_socket_send(scope, send))

    async def _serve_request(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = Headers(scope=scope)
        with action(headers.get(TRACE_HEADER)) as request_action:
            answer = _Answer(scope, request_action, _PAGE.fullmatch(headers.get(PAGE_HEADER, "")))

            async def send_recorded(message: Message) -> None:
                if message["type"] == "http.response.start":
                    message = answer.start(message)
                await send(message)
                if message["type"] == "http.response.body":
                    answer.add_body(message)

            try:
                await self.app(scope, receive, send_recorded)
            except (asyncio.CancelledError, ClientDisconnect):
                answer.finish("cancelled")
                raise
            except Exception:
                answer.fail()
                raise
            answer.finish("cancelled")  # without effect unless the app ended before its answer did


class _Answer:
    """The answer to one request, recorded once: at its last byte, an event stream at its first."""

    def __init__(self, scope: Scope, request_action: Action, page: re.Match[str] | None) -> None:
        self._scope = scope
        self._action = request_action
        self._page = page
        self._started = perf_counter()
        self._status: int | None = None
        self._is_event_stream = False
        self._byte_count = 0
        self._is_recorded = False

    def start(self, message: Message) -> Message:
        """Note the status, return the message with the trace header."""
        headers = list(message.get("headers", ()))
        self._status = message["status"]
        self._is_event_stream = Headers(raw=headers).get("content-type", "").startswith("text/event-stream")
        return {**message, "headers": [*headers, (TRACE_HEADER.encode(), self._action.trace.encode())]}

    def add_body(self, message: Message) -> None:
        body = message.get("body", b"")
        self._byte_count += len(body)
        is_last = not message.get("more_body", False)
        if is_last or (self._is_event_stream and body):
            self.finish(_outcome(self._status or 200))

    def fail(self) -> None:
        self._status = self._status or 500
        self.finish("error")

    def finish(self, outcome: Outcome) -> None:
        if self._is_recorded:
            return
        self._is_recorded = True
        elapsed_ms = (perf_counter() - self._started) * 1000
        detail: dict[str, str | int | bool] = _page_detail(self._page)
        if self._status is not None:
            detail["status"] = self._status
        if self._is_event_stream:
            detail["stream"] = True
        record(
            "http.request",
            f"{self._scope['method']} {_route_template(self._scope)}",
            ms=max(0.0, elapsed_ms - self._action.model_ms),  # parallel model waits add up to more than the elapsed time
            bytes=None if self._is_event_stream else self._byte_count,
            outcome=outcome,
            trace=self._action.trace,
            detail=detail,
            is_agent=self._page is not None and self._page["agent"] is not None,
        )


def _page_detail(page: re.Match[str] | None) -> dict[str, str | int | bool]:
    if page is None:
        return {}
    detail: dict[str, str | int | bool] = {name: page[name] for name in ("cause", "device", "surface")}
    if page["size"] != "-":
        detail["size"] = page["size"]
    return detail


def _outcome(status: int) -> Outcome:
    if status == 304:
        return "not_modified"
    if status >= 500:
        return "error"
    return "refused" if status >= 400 else "ok"


def _route_template(scope: Scope) -> str:
    """The matched route's path with its parameters' names. `scope["route"]` alone lacks the prefix of an included router."""
    included = scope["fastapi"].get("effective_route_context")
    route = getattr(included, "starlette_route", None) or included or scope.get("route")
    return getattr(route, "path_format", NO_ROUTE)


def _recording_socket_send(scope: Scope, send: Send) -> Send:
    async def send_recorded(message: Message) -> None:
        await send(message)
        if message["type"] == "websocket.send":
            message_type, byte_count = _describe_socket_message(message)
            tally("ws.sent", f"{_route_template(scope)} {message_type}", byte_count)

    return send_recorded


def _describe_socket_message(message: Message) -> tuple[str, int]:
    """The message's type and size in bytes, without parsing it."""
    text = message.get("text")
    if text is None:
        return "binary", len(message.get("bytes") or b"")
    byte_count = len(text) if text.isascii() else len(text.encode())
    found = _MESSAGE_TYPE.match(text)
    return found[1] if found else "other", byte_count


async def watch_event_loop() -> None:
    """Record every stall of the event loop from `LOOP_STALL_MS` on and samples of its lag, until cancelled.

    - A stall's `ms` is the time between two ticks: up to one tick more than the stall, so that none of this length is
      missed
    - A sample every `LOOP_SAMPLE_SECONDS` tells by how much the ticks since the last one came late
    """
    sample_started = perf_counter()
    lags_ms: list[float] = []
    while True:
        tick_started = perf_counter()
        await asyncio.sleep(LOOP_TICK_SECONDS)
        tick_ended = perf_counter()
        tick_ms = (tick_ended - tick_started) * 1000
        if tick_ms >= LOOP_STALL_MS:
            record("loop.stall", PROCESS_NAME, ms=tick_ms)
        lags_ms.append(max(0.0, tick_ms - LOOP_TICK_SECONDS * 1000))  # a timer may fire a clock step early
        if tick_ended - sample_started >= LOOP_SAMPLE_SECONDS:
            detail = {
                "interval_ms": (tick_ended - sample_started) * 1000,
                "max_lag_ms": max(lags_ms),
                "mean_lag_ms": sum(lags_ms) / len(lags_ms),
            }
            record("sample.loop", PROCESS_NAME, detail=detail)
            sample_started, lags_ms = tick_ended, []


async def compact_forever() -> None:
    """Compact the days that have ended, now and then regularly."""
    await repeat(
        partial(_run_low_priority, COMPACT_MODULE),
        COMPACT_INTERVAL_SECONDS,
        "Compacting the performance records failed",
    )


async def export_factory_figures_forever() -> None:
    """Bring the stored factory figures up to date, now and then regularly."""
    await repeat(
        partial(_run_low_priority, FACTORY_EXPORT_MODULE),
        FACTORY_EXPORT_INTERVAL_SECONDS,
        "Exporting the factory figures failed",
    )


async def _run_low_priority(module: str) -> None:
    """Run the module in a process of its own, ended on cancellation; a failed run raises with its stderr."""
    command = ("nice", "-n", "19", sys.executable, "-m", module)
    process = await asyncio.create_subprocess_exec(
        *command, cwd=REPOSITORY, env=owned_environment(os.environ), stdin=DEVNULL, stderr=PIPE
    )
    try:
        _, errors = await process.communicate()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        await process.wait()
        raise
    if process.returncode != 0:
        raise RuntimeError(f"{module} ended with status {process.returncode}: {errors.decode(errors='replace')}")
