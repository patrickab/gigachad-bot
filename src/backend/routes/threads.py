"""`/api/threads`: the browser's agent-thread routes and socket over `lib.threads.engine` (contract threads-http-api).

- Every HTTP route needs host access; a thread id in the path passes `owned_thread` (another user's or unknown: 404)
- Routes that change a thread also list `changes_thread`: a preview answers 409 for a thread it did not create, before
  any other effect (contract own-threads). The browser socket closes for such a thread before reaching genai-host:
  agent-browser's sessions are machine-wide and named from the thread id, so it would steer the real thread's browser
- `GET /api/threads` mounts the git repository of every listed thread (the primary checkout, a worktree's main clone)
  as a file root with a linked project, once per repository, so the file tree shows where threads work; a repository the
  user unmounted stays unmounted
- How a thread is started, forked, asked a side question, archived, deleted and listed is owned by `lib.threads.user_threads`: the
  routes check access, map its errors and announce the changes. `PUT /{id}/model` pins the record's model and thinking
  once the engine took the switch
- `GET /{id}/configuration` (the 'why' answer) and `GET /defaults` (a new thread's harness, model and thinking) ask
  genai-host's resolve route (`engine.resolve`); nothing here resolves or hard-codes a default model
- A thread's agent (contract thread-agents): `POST /api/threads` and `GET /defaults` take one beside the coding role only,
  any other role with it is 400; genai-host's resolution answers an unknown agent 404 and an invalid one 400 before anything
  is created. Its version is fixed in the record at the start, every summary names it
- Side questions (/btw, contract thread-tab-parts): `POST /{id}/side-questions` starts one, which no `threads_changed`
  announces, as no list shows it; `GET /{id}/side-questions` lists them for their panel; each stays readable by id.
  `GET /{id}/items` of a side question holds only the items written after its fork was made: inherited items keep their
  old times, so `at` against the fork's registration tells them apart. Any other thread, an ordinary fork too, is whole
- Workspace threads (`lib.threads.thread_workspaces`, contract thread-workspaces): `POST /api/threads` resolves the place
  first and, when it sets `worktree`, starts the thread in a factory workspace's folder with its context file; a send
  that starts a turn syncs the workspace and leads with a conflict not told yet (`lib.threads.thread_sends`); while the merge
  runs and after the landing send, `!` and commands read the repository's main checkout (contract reading-session), after
  a release `!` and commands answer 409; forks and side questions are bound to the parent's workspace and read with it;
  archive and delete of the opener release it, 409 naming the other
  sessions that work in it. Factory refusals answer as `routes.factory.factory_result` maps them. Threads
  without a workspace make no factory call
- Engine failures escape to the app's `UPSTREAM_ERRORS` (503 down, 409 unsupported, the engine's status for a refusal);
  `engine.ThreadNotFound` answers 404 here. Operations harness-bridge lacks fail there as unsupported, never emulated
- Engine JSON (items, events, context usage) passes through; summaries are `lib.threads.engine`'s camelCase models
- Long tool outputs reach the browser shortened (`engine.OutputShortener`), in `GET /{id}/items` and in events alike;
  `GET /{id}/tool-outputs/{callId}` answers a whole one when its row is opened
- `GET /{id}/images/{imageId}?mime=` serves `image/*` types only, under
  `content_policy`, so SVG among an agent's bytes runs no script on this origin (the legacy image route too);
  `imageId` is a path parameter: a Pi image id holds a `/` (its item id), which the URL decodes before routing
- `/{id}/secrets` lists and settles the thread's secret requests (`lib.threads.thread_secrets`); a refused reference answers
  422 with the CLI's reason. A `value` answer goes only to genai-host (`genai_host.put_secret_value`) before the request
  settles; genai-host down answers 503 and the request stays open
- `/legacy/{sessionId}/...` reads Pi/OMP session files that are not the user's threads (`lib.model_access.pi_session_files`,
  contract legacy-session-transcript): host access only, no ownership check, no engine; the session roots are the
  `session_roots` dependency so tests point it at a temp dir. A factory agent that ran as engine threads (contract
  agent-session-read) answers those threads' Pi session files, found only through the factory's record of the asked
  session (`lib.factory_client.factory_agent_sessions`)
- Imported threads (`lib.threads.thread_imports`, contract imported-threads): every summary carries `imported`; a read-only
  import has no engine thread, so its summary comes from its original file, engine actions answer 409
  (`engine_thread`), `items` is empty and a subscribe yields no events; `/{id}/history` answers a read-only import's
  items from its original file and none for a continuable one, whose engine transcript is whole
- Lists and search leave out import originals their import shows (`thread_imports.hidden_original_ids`);
  sessions the sweep adopted (`lib.threads.factory_sessions`) are listed like any owned thread
- `WS /ws`: one socket per page. Origin and identity are checked here, `backend.thread_feed` serves it; a route that
  changed a summary in the engine or deleted a thread announces it there
- `/{id}/ui-parts` lists the thread's UI-only parts (`lib.threads.thread_ui_parts`); genai-host adds them through
  `backend.routes.tool_server`
- `/{id}/tool-status` lists the tool-server status lines set now (`lib.threads.thread_tool_status`); genai-host sets them
  through `backend.routes.tool_server`
- `/{id}/remove-turn` drops a turn and every later one; only a real removal (not `dryRun`) announces the thread
- `/{id}/shell` (the Pi tab's `!`/`!!`, `lib.threads.thread_shell`) runs a command in the thread's cwd and records it as a
  UI part; `/{id}/send` takes the pending `!` parts once and prepends them to the text (`lib.threads.thread_sends`).
  A `message_key` lets the browser repeat a send without an answer (contract thread-send-once)
- `WS /{id}/browser` (contract session-browser) relays text frames, close codes and reasons unchanged between the
  Browser panel and genai-host's `/browser/stream` of the thread; same gate as `/ws` (1008), a thread that is not the
  login's closes with 4404 before genai-host is contacted, genai-host unreachable closes with 1011. Close codes no peer may
  send (1005, 1006, 1015) become 1000 towards genai-host and 1011 towards the panel
"""

import asyncio
from collections.abc import Callable, Coroutine
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import re
import threading
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.routing import APIRoute
from psycopg_pool import ConnectionPool
from pydantic import Base64Bytes, Field, JsonValue, SecretStr, model_validator
from starlette import status
from starlette.websockets import WebSocketState
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from backend import thread_feed
from backend.http_plumbing import content_policy, http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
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
    owned_thread,
)
from backend.routes.factory import factory_result
from backend.thread_feed import THREAD_NOT_FOUND
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.content.project_store import ProjectStore
from lib.factory_client import factory_agent_sessions, mounted_repositories
from lib.factory_client.factory_workspaces import WorkspaceTargets
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.host_files.file_roots import FileRoots
from lib.machine_sync import machines, usage_sync
from lib.model_access import genai_host, pi_session_files, usage_report
from lib.model_access.completions import THUMBNAIL_MIME, image_thumbnail
from lib.model_access.genai_host import ContractModel
from lib.storage.postgres_pool import get_postgres_pool
from lib.threads import (
    engine,
    repository_index,
    spare_threads,
    thread_imports,
    thread_sends,
    thread_shell,
    thread_workspaces,
    user_threads,
)
from lib.threads.own_threads import is_foreign_thread
from lib.threads.thread_configs import ROLE_NAME_PATTERN, AgentRef, Deviations, RoleName
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners
from lib.threads.thread_secrets import SecretReferenceRefused, SecretRequest, SecretRequestNotFound
from lib.threads.thread_tool_status import StatusLine
from lib.threads.thread_ui_parts import UiPart
from lib.threads.thread_workspaces import MessageAlreadySent, SessionsAtWork, WorkspaceEnded

READ_ONLY_THREAD = "read-only imported thread"
NOT_IMPORTED = "Thread was not imported"
# The refusal of a send the browser holds and repeats (`features/threads/useThreadFollowUps.ts`).
ENGINE_OUTDATED = "engine_outdated"
IMAGE_MIME_PATTERN = r"^image/[A-Za-z0-9.+-]+$"
SECRET_REQUEST_NOT_FOUND = "Secret request not found"
THREAD_NOT_OWNED_CLOSE_CODE = 4404
# Codes that only report a missing or broken close frame: no peer may send them.
UNSENDABLE_CLOSE_CODES = frozenset({1005, 1006, 1015})
# A close frame's reason holds at most 123 bytes.
MAX_CLOSE_REASON_LENGTH = 123  # bytes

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

    `agent` is an `AgentChoice`'s id, None starts the role alone.

    `branch` is the one a workspace of its own forks from and merges into; None is the repository's default branch.
    """

    cwd: str
    branch: str | None = None
    model: engine.ModelRef | None = None
    role: RoleName | None = None
    agent: str | None = None
    title: str | None = None


class ThreadConfiguration(engine.Resolution, json_schema_serialization_defaults_required=True):
    """A thread's record and what genai-host resolves it to now; `agent` is the record's, `issues` are today's."""

    role: str
    deviations: Deviations


class OutgoingImage(ContractModel):
    mime_type: str
    data: Base64Bytes


class SendBody(ContractModel):
    text: str
    images: tuple[OutgoingImage, ...] = ()
    mode: engine.SendMode = "prompt"
    # The alias keeps the contract's name, which the class would turn into camelCase.
    message_key: str | None = Field(default=None, alias="message_key", min_length=1, max_length=100)

    @model_validator(mode="after")
    def _only_a_prompt_has_a_key(self) -> Self:
        if self.message_key is not None and self.mode != "prompt":
            raise ValueError("message_key needs mode prompt")
        return self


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
    # The items follow this one, which the caller holds; None: they are the whole transcript
    after: str | None = None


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


def get_change_announcer(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Callable[[str], None]:
    """Announces a changed thread to the request user's sockets."""
    return lambda thread_id: thread_feed.announce_changed(identity.user_id, thread_id)


AnnounceChanged = Annotated[Callable[[str], None], Depends(get_change_announcer)]


def _matches_filter(summary: engine.ThreadSummary, archived: bool | None, cwd: str | None) -> bool:
    is_archive_match = archived is None or summary.archived == archived
    is_cwd_match = cwd is None or summary.cwd == cwd
    return is_archive_match and is_cwd_match


@http_router.get("/harnesses")
async def get_harnesses() -> list[engine.Harness]:
    return await engine.harnesses()


# Concurrent thread lists (several tabs) must not both find a repository unmounted and give it two projects.
_MOUNTING_THREAD_REPOSITORIES = threading.Lock()


def _mount_thread_repositories(
    summaries: list[engine.ThreadSummary], roots: FileRoots, projects: ProjectStore
) -> list[str]:
    """Mount the repository of every thread, each new mount with its project, so files and contexts work there.

    Answers the new mounts.
    """
    with _MOUNTING_THREAD_REPOSITORIES:
        mounted = roots.mount_repositories_of(summary.cwd for summary in summaries)
        for folder in mounted:
            repository_index.add(folder)
            projects.ensure_folder_project(str(folder))
    return [str(folder) for folder in mounted]


@http_router.get("")
async def get_threads(
    owners: Owners,
    imports: Imports,
    configs: Configs,
    secrets: Secrets,
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    after_answer: BackgroundTasks,
    archived: bool | None = None,
    cwd: str | None = None,
    thread_id: Annotated[list[str] | None, Query(alias="threadId")] = None,
) -> list[engine.ThreadSummary]:
    """The user's threads but side questions, newest registered first; a filter left out does not filter.

    - *thread_id* names the threads to answer, so a client re-reads the changed ones alone; one no list shows is left out
    - Mounts the repositories of the threads read, those *archived* and *cwd* filter out included
    """
    summaries = await user_threads.list_threads(owners, imports, secrets, thread_id)
    mounted = await asyncio.to_thread(_mount_thread_repositories, summaries, roots, projects)
    if mounted:
        after_answer.add_task(mounted_repositories.register, mounted)
    matching = [summary for summary in summaries if _matches_filter(summary, archived, cwd)]
    return await user_threads.with_records(configs, matching)


def _agent_ref(agent_id: str | None, role: str) -> AgentRef | None:
    """The current version of the agent, None without one; 400 beside another role than coding."""
    if agent_id is None:
        return None
    if role != engine.CODING_ROLE:
        raise HTTPException(status_code=400, detail=f"An agent runs on the role {engine.CODING_ROLE}, not on {role}")
    return AgentRef(id=agent_id)


@http_router.post("")
async def post_thread(
    body: NewThreadBody, pool: Pool, identity: Identity
) -> engine.ThreadSummary:
    """Start a thread in *cwd*, or in a workspace of its own when its place sets `worktree`; at once when a spare fits."""
    role = body.role or engine.CODING_ROLE
    started = spare_threads.start_thread(
        pool,
        identity.user_id,
        Path(body.cwd),
        role=role,
        model=body.model,
        agent=_agent_ref(body.agent, role),
        title=body.title,
        branch=body.branch,
    )
    return await factory_result(started)


# Declared before the `/{thread_id}` routes, which would otherwise take `defaults` for a thread id.
@http_router.get("/defaults")
async def get_defaults(
    cwd: str,
    role: Annotated[str, Query(pattern=ROLE_NAME_PATTERN)] = engine.CODING_ROLE,
    agent: str | None = None,
) -> engine.NewThreadDefaults:
    """The harness, model and thinking a new thread of *role* and *agent* in *cwd* starts on without deviations.

    With the layer that set the model.
    """
    resolution = await engine.resolve(Path(cwd), role, agent=_agent_ref(agent, role))
    return engine.NewThreadDefaults(
        harness=resolution.harness,
        model=resolution.model,
        thinking=resolution.thinking,
        model_place=resolution.place_of("model"),
    )


@http_router.get("/branches")
async def get_branches(cwd: str) -> WorkspaceTargets | None:
    """The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`).

    Null outside git, and where the place itself sets no worktree.
    """
    resolution = await engine.resolve(Path(cwd), engine.CODING_ROLE)
    return await factory_result(thread_workspaces.workspace_targets(Path(cwd))) if resolution.worktree else None


@http_router.get("/unmerged")
def get_unmerged(owners: Owners, pool: Pool) -> list[str]:
    """The listed threads whose workspace holds work not merged into its target, also after its worktree was released."""
    unmerged = thread_workspaces.unmerged_threads(pool)
    return [thread_id for thread_id in owners.listed() if thread_id in unmerged]


@http_router.get("/subagents")
async def get_with_subagents(owners: Owners) -> list[str]:
    """The listed threads a subagent of the factory still works for: a turn's own subagents end with it."""
    return await user_threads.with_running_subagents(owners)


@http_router.get("/skills")
async def get_skills() -> list[engine.SkillSummary]:
    """The user's skill library: a message opening with `$<name>` hands that skill to the agent."""
    return await engine.skills()


@http_router.get("/search")
async def get_search(owners: Owners, imports: Imports, q: str) -> list[engine.ThreadSearchResult]:
    return await user_threads.search(owners, imports, q)


def session_roots() -> tuple[Path, ...]:
    """Where legacy session files are searched."""
    return pi_session_files.session_roots()


SessionRoots = Annotated[tuple[Path, ...], Depends(session_roots)]
SESSION_NOT_FOUND = "Session not found"
SESSION_MESSAGES_MISSING = "This session has no messages on disk: they are not written yet, or were deleted"


@dataclass(frozen=True)
class _LegacySession:
    """The files that hold a session: its own one and, for a factory agent run as engine threads, theirs."""

    own_file: Path | None
    thread_files: list[Path]
    has_missing_thread: bool = False

    @property
    def files(self) -> list[Path]:
        return [*([self.own_file] if self.own_file else []), *self.thread_files]


def _find_legacy_session(session_id: str, roots: tuple[Path, ...]) -> _LegacySession:
    recorded = factory_agent_sessions.recorded_session(session_id)
    if recorded is None or not recorded.thread_ids:
        # A recorded session's file lies in its folder: the roots are walked only when it is not there, e.g. a moved folder
        own_file = recorded.own_file if recorded else None
        own_file = own_file or pi_session_files.find_session_file(session_id, roots)
        if own_file is None:
            raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
        return _LegacySession(own_file, thread_files=[])

    thread_roots = pi_session_files.interactive_session_roots()
    found_files = [pi_session_files.find_session_file(thread_id, thread_roots) for thread_id in recorded.thread_ids]
    thread_files = [path for path in found_files if path is not None]
    if not thread_files:
        raise HTTPException(status_code=404, detail=SESSION_MESSAGES_MISSING)
    return _LegacySession(recorded.own_file, thread_files, has_missing_thread=len(thread_files) < len(found_files))


def _read_legacy_transcript(session_id: str, roots: tuple[Path, ...]) -> pi_session_files.SessionTranscript:
    """The own file's items, then each thread's, oldest thread first.

    Beside threads, the own file's `harness` items are left out: the factory's log entries, which no view draws and
    which would grow in the middle of the joined list.
    """
    session = _find_legacy_session(session_id, roots)
    items: list[pi_session_files.ThreadItem] = []
    is_complete = not session.has_missing_thread
    for path in session.files:
        transcript = pi_session_files.read_transcript(path, session_id)
        is_hidden_log = bool(session.thread_files) and path == session.own_file
        items += [item for item in transcript.items if not (is_hidden_log and item["kind"] == "harness")]
        is_complete = is_complete and transcript.is_complete
    return pi_session_files.SessionTranscript(items=items, is_complete=is_complete)


def _read_legacy_image(
    session_id: str, entry_id: str, image_index: int, roots: tuple[Path, ...]
) -> pi_session_files.StoredImage | None:
    files = _find_legacy_session(session_id, roots).files
    images = (pi_session_files.read_image(path, entry_id, image_index) for path in files)
    return next((image for image in images if image is not None), None)


@http_router.get("/legacy/{session_id}/items")
async def get_legacy_items(session_id: str, roots: SessionRoots, after: str | None = None) -> LegacyItemsAnswer:
    """The conversation of a session that is not the user's thread: the active branch of each of its files.

    `complete` is false when a line did not parse or one of its engine threads has no file. Only what follows the item
    *after* while that is in the list, for callers that read a running session again.
    """
    transcript = await asyncio.to_thread(_read_legacy_transcript, session_id, roots)
    held = next((index for index, item in enumerate(transcript.items) if item["itemId"] == after), None) if after else None
    items = transcript.items if held is None else transcript.items[held + 1 :]
    return LegacyItemsAnswer(items=items, complete=transcript.is_complete, after=None if held is None else after)


@http_router.get("/legacy/{session_id}/images/{entry_id}/{image_index}")
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response:
    """An image of a legacy session entry; a stored type other than `image/*` is treated as absent."""
    image = await asyncio.to_thread(_read_legacy_image, session_id, entry_id, image_index, roots)
    if image is None or not re.fullmatch(IMAGE_MIME_PATTERN, image.mime_type):
        raise HTTPException(status_code=404, detail="Image not found")
    headers = {"X-Content-Type-Options": "nosniff", **content_policy(image.mime_type)}
    return Response(content=image.data, media_type=image.mime_type, headers=headers)


@http_router.get("/usage/report")
async def get_usage_report(
    time_range: Annotated[usage_report.TimeRange, Query(alias="range")] = "30d",
    granularity: usage_report.Granularity = "daily",
    refresh: bool = False,
) -> dict[str, Any]:
    """Tokens and cost of all harness sessions on every host of the network, for the usage dashboard (`lib.model_access.usage_report`).

    The backend refreshes the data every few minutes; `refresh` reads this host's changed session files first.
    """
    if refresh:
        await asyncio.to_thread(usage_report.refresh, get_postgres_pool())
    names = await machines.host_names()
    return await asyncio.to_thread(usage_report.usage_report, get_postgres_pool(), time_range, granularity, names)


@http_router.get("/usage/changes")
def get_usage_changes(after: Annotated[int, Query(ge=0)] = 0, feed: UUID | None = None) -> usage_sync.UsageChanges:
    """This host's usage records that another host of the user does not hold yet (`lib.machine_sync.usage_sync`)."""
    return usage_sync.changes_after(get_postgres_pool(), feed, after)


@http_router.get("/{thread_id}")
async def get_thread(thread_id: OwnedThread, imports: Imports, configs: Configs) -> engine.ThreadSummary:
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is None or not imported.is_read_only:
        # Unlike in lists, an open secret request does not make it `waiting`: an open view follows the engine's status, and no
        # event would end that `waiting`
        summary = await asyncio.to_thread(thread_imports.with_imported, await engine.get_thread(thread_id), imported)
        (summary,) = await user_threads.with_records(configs, [summary])
        return summary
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
    """Send the text after the output of every `!` run since the last send, a workspace conflict not told yet first.

    A repeat of a `message_key` the thread holds answers the same and changes nothing.
    """
    images = [engine.ImageRef(mime_type=image.mime_type, data=image.data) for image in body.images]
    try:
        with http_errors((WorkspaceEnded, 409, None)):
            await factory_result(thread_sends.send(pool, thread_id, body.text, images, body.mode, body.message_key))
        await asyncio.to_thread(spare_threads.note_use, pool, thread_id)
    except MessageAlreadySent:
        return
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
    """The thread's role, deviations and agent, and what they resolve to now with where each value comes from."""
    config = await asyncio.to_thread(configs.get, thread_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Thread has no configuration record")
    summary = await engine.get_thread(thread_id)
    resolution = await engine.resolve(Path(summary.cwd), config.role, config.deviations, config.agent)
    resolved = resolution.model_dump(exclude_unset=True, exclude={"agent", "issues"})
    return ThreadConfiguration(
        role=config.role, deviations=config.deviations, agent=config.agent, issues=resolution.issues, **resolved
    )


@http_router.put("/{thread_id}/pin", status_code=204, dependencies=[changes_thread])
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None:
    await engine.set_pinned(thread_id, body.pinned)
    announce(thread_id)


@http_router.put("/{thread_id}/title", status_code=204, dependencies=[changes_thread])
async def put_title(thread_id: EngineThread, body: TitleBody, announce: AnnounceChanged) -> None:
    await engine.rename_thread(thread_id, body.title)
    announce(thread_id)


# The thread's workspace cannot be released now, which fails its archive or delete.
RELEASE_REFUSED = ((SessionsAtWork, WorkspaceEnded), 409, None)


@http_router.post("/{thread_id}/archive", status_code=204, dependencies=[changes_thread])
async def post_archive(
    thread_id: OwnedThread, body: ArchiveBody, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None:
    """Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released."""
    with http_errors(RELEASE_REFUSED):
        is_to_announce = await factory_result(user_threads.set_archived(pool, imports, thread_id, body.archived))
    if is_to_announce:
        announce(thread_id)


@http_router.delete("/{thread_id}", status_code=204, dependencies=[changes_thread])
async def delete_thread(
    thread_id: OwnedThread, owners: Owners, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None:
    """Delete the thread and its side questions; 409 while the workspace it was opened for cannot be released."""
    with http_errors(RELEASE_REFUSED):
        await factory_result(user_threads.delete(pool, owners, imports, thread_id))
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


@http_router.get("/{thread_id}/plots/{call_id}")
async def get_plot(thread_id: OwnedThread, call_id: str, ui_parts: UiParts) -> dict[str, JsonValue]:
    """The Plotly figure of a plot the agent showed, which the list of parts leaves out."""
    figure = await asyncio.to_thread(ui_parts.figure, thread_id, call_id)
    if not isinstance(figure, dict):
        raise HTTPException(status_code=404, detail="Plot not found")
    return figure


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
    """A new thread from the checkpoint, which works in its parent's workspace, if any."""
    return await user_threads.fork(pool, owners, configs, thread_id, body.checkpoint_id)


@http_router.post("/{thread_id}/side-questions", dependencies=[changes_thread])
async def post_side_question(
    thread_id: EngineThread, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary:
    """A hidden fork of the thread for a /btw question; the thread itself is untouched."""
    return await user_threads.start_side_question(pool, owners, configs, thread_id)


@http_router.get("/{thread_id}/side-questions")
async def get_side_questions(
    thread_id: OwnedThread, owners: Owners, configs: Configs, secrets: Secrets
) -> list[engine.ThreadSummary]:
    """The thread's side questions, oldest first."""
    return await user_threads.with_records(configs, await user_threads.side_questions(owners, secrets, thread_id))


@http_router.post("/{thread_id}/rewind", status_code=204, dependencies=[changes_thread])
async def post_rewind(thread_id: OwnedThread, body: RewindBody, pool: Pool, announce: AnnounceChanged) -> None:
    """Return the thread to the checkpoint; its status and update time change."""
    await engine.rewind(thread_id, body.checkpoint_id, body.restore_files)
    await thread_workspaces.forget_told_reading(pool, thread_id)
    announce(thread_id)


@router.websocket(f"{PREFIX}/ws")
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None:
    # Refusals accept first: a close before the handshake becomes HTTP 403, and the browser sees 1006 for every case.
    await websocket.accept()
    if not is_allowed_websocket(websocket, identity):
        await websocket.close(code=POLICY_VIOLATION)
        return
    await thread_feed.serve(websocket, get_pool(), identity.user_id)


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
