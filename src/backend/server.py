# FastAPI app assembly: middleware, routers and lifespan of the backend. Works with config and backend.websocket_origin.
# Traps: CORS allows CORS_ORIGINS plus the desktop app origin, but credentials and private-network access stay tied to an
# exact CORS_ORIGINS list (never the `*` default); production refuses `*` at import. ForeignOriginMiddleware refuses HTTP
# requests of untrusted origins for every route, KnownHostMiddleware requests and WebSockets of unknown host names; both sit
# inside CORS, which answers preflights first. `start_background_jobs` is the one list of the periodic jobs
# (lib.foundation.background) and of where each runs. The malloc limits must be set before the worker's threads start.
# Performance recording starts first and stops last: its start takes its variable out of the environment children inherit.
# RequestRecordsMiddleware is added last, which makes it the outermost: it records what the others answer.

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import ctypes
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from psycopg_pool import ConnectionPool

from backend import machine_samples, request_records
from backend.http_plumbing import TransferMiddleware, widen_socket_compression
from backend.routes import (
    architecture,
    assets,
    canvases,
    chat,
    config,
    decisions,
    deploy,
    dictation,
    documents,
    factory,
    factory_preview,
    file_attach,
    file_git,
    file_roots,
    file_watch,
    files,
    fileviewer,
    histories,
    jupyter,
    latex,
    library,
    logins,
    machines,
    models,
    neovim,
    ocr,
    perf,
    pi,
    plugins,
    projects,
    repo_map,
    scheduled_tasks,
    share_links,
    sync,
    terminal,
    theme,
    thread_workspace,
    threads,
    tool_server,
    workbench,
)
from backend.routes.upstream import UPSTREAM_ERRORS
from backend.sync import get_change_broker
from backend.ui import UiFiles
from backend.websocket_origin import ForeignOriginMiddleware, KnownHostMiddleware
from config import APP_ORIGINS, CORS_ORIGINS, is_cors_unsafe_for_production, is_development, is_preview, is_production
from lib.content.architecture_workspace import ArchitectureError, ArchitectureNotFound
from lib.content.c4_service import C4ServiceUnavailable
from lib.factory_client import mounted_repositories, plan_starts
from lib.foundation import upstream
from lib.foundation.background import BackgroundJobs
from lib.foundation.heavy_jobs import cancel_jobs, reset_cancel
from lib.foundation.perf import start_recording, stop_recording
from lib.foundation.process_owner import reap_orphans, stop_owned
from lib.host_files.file_roots_repository import all_mounted_folders
from lib.host_programs import jupyter_service, plugin_service
from lib.machine_sync import claude_accounts, claude_api_keys, login_sync, settings_sync, usage_sync
from lib.model_access import ollama_models, usage_report
from lib.previews import preview_cleanup
from lib.storage.data_store import StorageConflictError
from lib.storage.db_schema import database_url, upgrade
from lib.storage.postgres_pool import close_postgres_pool, get_postgres_pool
from lib.threads import engine, factory_sessions, repository_index, spare_threads, task_scheduler, workspace_follow_ups

log = logging.getLogger(__name__)

if is_cors_unsafe_for_production():
    raise RuntimeError("GIGACHAD_CORS_ORIGINS must list exact browser origins in production, never `*`")


# `asyncio.to_thread` runs on the loop's default executor, only `min(32, cpus + 4)` workers (12 on 8 cores).
# Streaming chats hold one worker per pending token, sandbox runs and Neovim sessions one for their whole
# lifetime, so a few of those starved short calls (chat save, canvas load, change replay) for seconds.
# Workers start lazily, and database work stays bounded by the connection pool.
DEFAULT_EXECUTOR_WORKERS = 64


def widen_default_executor() -> None:
    """Give the running loop a default executor that long-lived blocking work cannot exhaust."""
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=DEFAULT_EXECUTOR_WORKERS, thread_name_prefix="to-thread")
    )


# `mallopt` parameters from glibc's malloc.h.
M_TRIM_THRESHOLD = -1
M_ARENA_MAX = -8

MALLOC_ARENAS = 2
MALLOC_TRIM_THRESHOLD_BYTES = 128 * 1024


def limit_retained_memory() -> None:
    """Make glibc return memory freed after large answers instead of keeping it in an arena per thread.

    Set by call, not by `MALLOC_*` variables: those would reach every program the backend starts.
    """
    if sys.platform != "linux":
        return
    mallopt = ctypes.CDLL(None).mallopt
    for parameter, value in ((M_ARENA_MAX, MALLOC_ARENAS), (M_TRIM_THRESHOLD, MALLOC_TRIM_THRESHOLD_BYTES)):
        if not mallopt(parameter, value):
            log.warning("glibc refused mallopt(%d, %d)", parameter, value)


# How soon a factory release promoted after this start gets the mounts
MOUNT_REGISTRATION_RETRY_S = 120


async def _register_mounts(pool: ConnectionPool) -> None:
    """Once per start: what was mounted while the factory did not answer, or by another host.

    Again until the factory answers with a release that knows the setup form."""
    while not await mounted_repositories.register(await asyncio.to_thread(all_mounted_folders, pool)):
        await asyncio.sleep(MOUNT_REGISTRATION_RETRY_S)


def start_background_jobs() -> BackgroundJobs:
    """Start the periodic jobs this backend runs, beside what it does for requests."""
    pool = get_postgres_pool()
    jobs = BackgroundJobs()
    jobs.start("loop-watch", request_records.watch_event_loop())
    jobs.start("factory-session-sweep", factory_sessions.sweep_forever(pool))
    # In a preview for its own threads only.
    jobs.start("workspace-follow-ups", workspace_follow_ups.carry_on_forever(pool))
    # A preview starts no task by itself, it only follows the runs asked for by hand.
    jobs.start("task-scheduler", task_scheduler.run_forever(pool, fires_due=not is_preview()))
    if not is_preview():
        # These end real previews, start plans or threads in the user's real repositories or parse every session file into a
        # fresh database. The machine is sampled by the backends that start previews.
        jobs.start("preview-cleanup", preview_cleanup.clean_up_forever())
        jobs.start("app-slot-upkeep", preview_cleanup.maintain_app_slots_forever())
        jobs.start("spare-threads", spare_threads.keep_forever(pool))
        jobs.start("plan-starts", plan_starts.sweep_forever())
        jobs.start("mounted-repositories", _register_mounts(pool))
        jobs.start("usage-refresh", usage_report.refresh_forever(pool))
        jobs.start("perf-compaction", request_records.compact_forever())
        jobs.start("factory-figures-export", request_records.export_factory_figures_forever())
        jobs.start("machine-samples", machine_samples.sample_forever())
        if is_production() or is_development():  # only reads from the other hosts
            jobs.start("usage-sync", usage_sync.pull_forever(pool))
        if is_production():  # exchanges with the other hosts
            jobs.start("settings-sync", settings_sync.sync_forever(pool))
            renewal_turn = login_sync.RenewalTurn()
            jobs.start("login-sync", login_sync.sync_forever(pool, renewal_turn))
            jobs.start("claude-api-key-sync", claude_api_keys.sync_forever(pool))
            jobs.start("claude-limit-watch", claude_accounts.leave_used_up_forever(pool, renewal_turn))
    return jobs


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    limit_retained_memory()
    start_recording(request_records.PROCESS_NAME)
    if reaped := reap_orphans():  # children an earlier backend left behind when it died without stopping them
        log.warning("Stopped %d processes an earlier backend left running: %s", len(reaped), reaped)
    widen_default_executor()
    # Pi's provider `ollama` follows the installed models, so genai-host's gateway serves them (Ollama down: no-op).
    asyncio.get_running_loop().run_in_executor(None, ollama_models.sync_pi_provider)
    upgrade(database_url())
    # Pi's start folders: requests serve the stored list at once, this rescan of `~` brings it up to date.
    asyncio.get_running_loop().run_in_executor(None, repository_index.sweep_quietly)
    reset_cancel()
    from lib.content import extract_queue

    await extract_queue.start()
    await get_change_broker().start(database_url())
    engine.start_directory()
    background_jobs = start_background_jobs()
    yield
    await plugin_service.aclose()
    await background_jobs.stop()
    await engine.stop_directory()
    cancel_jobs()
    await jupyter_service.aclose()
    await upstream.close_clients()
    if stopped := stop_owned():  # what Neovim sessions left running: language servers, programs they ran
        log.info("Stopped %d processes the backend's children left running: %s", len(stopped), stopped)
    await extract_queue.stop()
    await get_change_broker().stop()
    close_postgres_pool()
    stop_recording()


widen_socket_compression()
app = FastAPI(title="gigachad-bot", lifespan=lifespan, exception_handlers=UPSTREAM_ERRORS)

# Inside CORS, so 304s and gzipped bodies still carry the CORS headers.
app.add_middleware(TransferMiddleware)
# CORS keeps a foreign page from reading an answer, not from sending the request.
# Inside CORS as well, so preflights are answered there and a refusal carries the headers CORS gives that origin.
app.add_middleware(ForeignOriginMiddleware)
# Inside CORS too: a page of a listed origin can read which host was refused.
app.add_middleware(KnownHostMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[*CORS_ORIGINS, *APP_ORIGINS],
    allow_methods=["*"],
    allow_headers=["*"],
    # pdf.js only requests the byte ranges it needs when it can read these on a split-origin deployment.
    expose_headers=["Accept-Ranges", "Content-Range", request_records.TRACE_HEADER],
    # Chrome's Private Network Access check blocks a public origin (e.g. the
    # Vercel frontend) from fetching a server whose resolved address is in a
    # private range (Tailscale's CGNAT 100.64.0.0/10) unless the preflight
    # response explicitly grants it. Only grant it when the allow-list is an
    # exact set of origins. Granting it alongside the wildcard default would
    # let any public web page reach this unauthenticated backend.
    allow_private_network="*" not in CORS_ORIGINS,
    # The frontend switches to credentialed requests to escape a dead pooled connection. Echoing any origin with
    # credentials would be unsafe, so only exact allow-lists grant them.
    allow_credentials="*" not in CORS_ORIGINS,
    # A split-origin frontend preflights every distinct URL (custom `X-Device-Id` header):
    # cache each for Chrome's 2 h cap, not Starlette's 10 min.
    max_age=7200,
)
# Outermost: the bytes it counts are compressed, and refusals and preflights are recorded too.
app.add_middleware(request_records.RequestRecordsMiddleware)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


def _json_error(status: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
    async def handle(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    return handle


# Architecture routes raise their store's vocabulary; map it to HTTP once here rather than per handler.
# Starlette resolves a handler along the exception's MRO, so a subclass entry wins over its base (not-found is 404, not 400).
# A stale revision is a precondition failure, not a server error: the client must reload and retry.
for _exception, _status in (
    (ArchitectureNotFound, 404),
    (ArchitectureError, 400),
    (C4ServiceUnavailable, 503),
    # A stale revision or taken name. Project rename and document rename map it to 409 themselves.
    (StorageConflictError, 412),
):
    app.add_exception_handler(_exception, _json_error(_status))


for _router in (
    chat.router,
    architecture.router,
    config.router,
    theme.router,
    documents.router,
    files.router,
    file_watch.router,
    assets.router,
    fileviewer.router,
    histories.router,
    models.router,
    neovim.router,
    terminal.router,
    jupyter.router,
    latex.router,
    workbench.router,
    deploy.router,
    machines.router,
    logins.router,
    library.router,
    file_roots.router,
    file_attach.router,
    file_git.router,
    ocr.router,
    dictation.router,
    perf.router,
    projects.router,
    plugins.router,
    repo_map.router,
    sync.router,
    canvases.router,
    share_links.owner_router,
    share_links.guest_router,
    pi.router,
    threads.router,
    thread_workspace.router,
    scheduled_tasks.router,
    # Internal: genai-host's bearer token instead of a Tailnet identity.
    tool_server.router,
    factory.router,
    factory_preview.router,
    decisions.router,
):
    app.include_router(_router)

# Last: it takes every path no route above has.
app.mount("/", UiFiles(), name="ui")
