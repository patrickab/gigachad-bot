"""The backend app: its middleware, routes, background jobs, and what it starts and stops with each worker process."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import ctypes
import gc
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import iter_route_contexts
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
    vault_access,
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
from lib.machine_sync import vault_access as vault_access_sync
from lib.model_access import ollama_models, usage_report
from lib.previews import preview_cleanup
from lib.storage.data_store import NameTaken, StorageConflictError
from lib.storage.db_schema import database_url, upgrade
from lib.storage.postgres_pool import close_postgres_pool, get_postgres_pool
from lib.threads import (
    child_sessions,
    engine,
    factory_sessions,
    limit_resumes,
    repository_index,
    spare_threads,
    task_scheduler,
    workspace_follow_ups,
)

log = logging.getLogger(__name__)

if is_cors_unsafe_for_production():
    raise RuntimeError("GIGACHAD_CORS_ORIGINS must list exact browser origins in production, never `*`")


# A kernel start can hold a thread of `asyncio.to_thread` for minutes, git on a large repository as long as it takes.
# With the stdlib's `min(32, cpus + 4)` threads a few of them would keep short calls, such as saving a chat, waiting.
DEFAULT_EXECUTOR_WORKERS = 64


def widen_default_executor() -> None:
    """Let the running loop answer short `asyncio.to_thread` calls while long ones run."""
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=DEFAULT_EXECUTOR_WORKERS, thread_name_prefix="to-thread")
    )


# `mallopt` parameters of glibc's malloc.h
M_TRIM_THRESHOLD = -1
M_ARENA_MAX = -8

MALLOC_ARENAS = 2
MALLOC_TRIM_THRESHOLD_BYTES = 128 * 1024


def limit_retained_memory() -> None:
    """Make glibc return freed memory to the system. Takes effect for threads started afterwards."""
    if sys.platform != "linux":
        return
    # By call: `MALLOC_*` variables would reach every program the backend starts
    mallopt = ctypes.CDLL(None).mallopt
    for parameter, value in ((M_ARENA_MAX, MALLOC_ARENAS), (M_TRIM_THRESHOLD, MALLOC_TRIM_THRESHOLD_BYTES)):
        if not mallopt(parameter, value):
            log.warning("glibc refused mallopt(%d, %d)", parameter, value)


MOUNT_REGISTRATION_RETRY_SECONDS = 120


async def _register_mounts_until_accepted(pool: ConnectionPool) -> None:
    """Tell the factory of every mounted folder, again until it answers with a release that takes them."""
    while not await mounted_repositories.register(await asyncio.to_thread(all_mounted_folders, pool)):
        await asyncio.sleep(MOUNT_REGISTRATION_RETRY_SECONDS)


def start_background_jobs() -> BackgroundJobs:
    """Start the background jobs that belong to this environment: production, development or a preview."""
    pool = get_postgres_pool()
    jobs = BackgroundJobs()
    jobs.start("loop-watch", request_records.watch_event_loop())
    jobs.start("factory-session-sweep", factory_sessions.sweep_forever(pool))
    jobs.start("workspace-follow-ups", workspace_follow_ups.carry_on_forever(pool))
    jobs.start("task-scheduler", task_scheduler.run_forever(pool, fires_due=not is_preview()))
    jobs.start("child-sessions", child_sessions.run_forever(pool))
    jobs.start("limit-resumes", limit_resumes.run_forever(pool))
    if not is_preview():
        # They act on the user's real previews, plans and repositories, or measure the whole machine
        jobs.start("preview-cleanup", preview_cleanup.clean_up_forever())
        jobs.start("app-slot-upkeep", preview_cleanup.maintain_app_slots_forever())
        jobs.start("spare-threads", spare_threads.keep_forever(pool))
        jobs.start("plan-starts", plan_starts.sweep_forever())
        jobs.start("mounted-repositories", _register_mounts_until_accepted(pool))
        jobs.start("usage-refresh", usage_report.refresh_forever(pool))
        jobs.start("perf-compaction", request_records.compact_forever())
        jobs.start("factory-figures-export", request_records.export_factory_figures_forever())
        jobs.start("machine-samples", machine_samples.sample_forever())
        if is_production() or is_development():
            jobs.start("usage-sync", usage_sync.pull_forever(pool))
        if is_production():
            jobs.start("settings-sync", settings_sync.sync_forever(pool))
            renewal_turn = login_sync.RenewalTurn()
            jobs.start("login-sync", login_sync.sync_forever(pool, renewal_turn))
            jobs.start("claude-api-key-sync", claude_api_keys.sync_forever(pool))
            jobs.start("vault-access-sync", vault_access_sync.sync_forever(pool))
            jobs.start("claude-limit-watch", claude_accounts.leave_used_up_forever(pool, renewal_turn))
    return jobs


def build_routes(served_app: FastAPI) -> None:
    """Build the routes of included routers, which FastAPI otherwise does on the event loop at the first request."""
    for _route_context in iter_route_contexts(served_app.routes):
        pass


@asynccontextmanager
async def lifespan(served_app: FastAPI) -> AsyncIterator[None]:
    limit_retained_memory()  # before any thread starts
    # Before any child starts: this takes the recorder's variable out of the environment they inherit
    start_recording(request_records.PROCESS_NAME)
    if reaped := reap_orphans():
        log.warning("Stopped %d processes an earlier backend left running: %s", len(reaped), reaped)
    widen_default_executor()
    asyncio.get_running_loop().run_in_executor(None, ollama_models.sync_pi_provider)
    # In a thread, to share the time the start waits for the database
    routes_built = asyncio.get_running_loop().run_in_executor(None, build_routes, served_app)
    upgrade(database_url())
    asyncio.get_running_loop().run_in_executor(None, repository_index.sweep_quietly)
    reset_cancel()
    from lib.content import extract_queue

    await extract_queue.start()
    await get_change_broker().start(get_postgres_pool())
    engine.start_directory()
    await routes_built
    # A full collection stops every thread: keep it off the objects that live as long as the process
    gc.collect()  # first, or the start's garbage would be frozen for good
    gc.freeze()
    background_jobs = start_background_jobs()
    yield
    await plugin_service.aclose()
    await background_jobs.stop()
    await engine.stop_directory()
    cancel_jobs()
    await jupyter_service.aclose()
    await upstream.close_clients()
    if stopped := stop_owned():
        log.info("Stopped %d processes the backend's children left running: %s", len(stopped), stopped)
    await extract_queue.stop()
    await get_change_broker().stop()
    close_postgres_pool()
    stop_recording()


CHROME_LONGEST_PREFLIGHT_CACHE_SECONDS = 7200

widen_socket_compression()
app = FastAPI(title="gigachad-bot", lifespan=lifespan, exception_handlers=UPSTREAM_ERRORS)

# The middleware added last is the outermost. These are inside CORS, which answers preflights itself and puts its headers on
# their refusals and 304s too
app.add_middleware(TransferMiddleware)
app.add_middleware(ForeignOriginMiddleware)
app.add_middleware(KnownHostMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[*CORS_ORIGINS, *APP_ORIGINS],
    allow_methods=["*"],
    allow_headers=["*"],
    # From another origin the page reads only these: pdf.js needs the first two to load a file by byte ranges,
    # the repo map's graph is polled by its `ETag` and would be sent whole every time without it
    expose_headers=["Accept-Ranges", "Content-Range", "ETag", request_records.TRACE_HEADER],
    # Chrome lets a public page, such as the Vercel frontend, reach a private address only with this grant.
    # Beside the `*` default it would let any web page reach this backend, which has no login of its own
    allow_private_network="*" not in CORS_ORIGINS,
    # The frontend sends credentials to escape a dead pooled connection. Never for the `*` default
    allow_credentials="*" not in CORS_ORIGINS,
    max_age=CHROME_LONGEST_PREFLIGHT_CACHE_SECONDS,
)
# Outermost: it counts bytes after compression and records refusals and preflights too
app.add_middleware(request_records.RequestRecordsMiddleware)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


def _json_error(status: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
    async def handle(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    return handle


# The entry of a subclass wins over that of its base class
for _exception, _status in (
    (ArchitectureNotFound, 404),
    (ArchitectureError, 400),
    (C4ServiceUnavailable, 503),
    (StorageConflictError, 412),
    (NameTaken, 409),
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
    vault_access.router,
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
    tool_server.router,
    factory.router,
    factory_preview.router,
    decisions.router,
):
    app.include_router(_router)

# Last: it takes every path no route above has
app.mount("/", UiFiles(), name="ui")
