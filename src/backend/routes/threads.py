"""`/api/threads`: the browser's HTTP routes and sockets for its agent threads and for legacy session files.

A thread in the path must be the user's: another user's and an unknown one answer the same 404. A preview reads the
threads it did not create but answers 409 to a change of them, except on the routes that take `ThreadOpenToPreviews`.
"""

import asyncio
from collections.abc import Callable, Coroutine
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.routing import APIRoute
import psycopg
from psycopg_pool import ConnectionPool
from pydantic import Base64Bytes, Field, JsonValue, SecretStr, TypeAdapter, model_validator
from starlette import status
from starlette.websockets import WebSocketState
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from backend import thread_feed
from backend.http_plumbing import content_policy, http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from backend.reverse_proxy import relay_until_first_ends
from backend.routes.deps import (
    FOREIGN_THREAD,
    Configs,
    Logs,
    Secrets,
    ThreadOpenToPreviews,
    ToolStatus,
    UiParts,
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
from lib.foundation.upstream import ContractModel, UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.host_files.file_roots import FileRoots
from lib.machine_sync import machines, usage_sync, vault_access
from lib.model_access import genai_host, pi_session_files, usage_report
from lib.model_access.completions import THUMBNAIL_MIME, image_thumbnail
from lib.model_access.generated_models import SubagentReport, SubagentRow
from lib.storage.postgres_pool import get_postgres_pool
from lib.threads import (
    engine,
    passkeys,
    repository_index,
    spare_threads,
    thread_imports,
    thread_sends,
    thread_shell,
    thread_workspaces,
    user_threads,
)
from lib.threads.own_threads import is_foreign_thread
from lib.threads.session_log import Briefing, SessionDecision, SessionLogEntry, SessionLogs, SessionTopic
from lib.threads.thread_configs import AgentRef, Deviations
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners
from lib.threads.thread_secrets import SecretReferenceRefused, SecretRequest, SecretRequestNotFound, ThreadSecrets
from lib.threads.thread_tool_status import StatusLine
from lib.threads.thread_ui_parts import UiPart
from lib.threads.thread_workspaces import MessageAlreadySent, SessionsAtWork, WorkspaceEnded

log = logging.getLogger(__name__)

READ_ONLY_THREAD = "read-only imported thread"
NOT_IMPORTED = "Thread was not imported"
# Error code of a refused send, which the browser holds and repeats.
ENGINE_OUTDATED = "engine_outdated"
IMAGE_MIME_PATTERN = r"^image/[A-Za-z0-9.+-]+$"
SECRET_REQUEST_NOT_FOUND = "Secret request not found"
THREAD_NOT_OWNED_CLOSE_CODE = 4404
# Codes that only report a missing or broken close frame: no peer may send them.
UNSENDABLE_CLOSE_CODES = frozenset({1005, 1006, 1015})
# The most a WebSocket close frame has room for.
MAX_CLOSE_REASON_BYTES = 123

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
    """`model` None is the coding role's configured default. `agent` is an `AgentChoice`'s id.

    `branch`: where a workspace of the thread's own starts and merges into, None for the repository's default branch.
    """

    cwd: str
    branch: str | None = None
    model: engine.ModelRef | None = None
    agent: str | None = None
    title: str | None = None


class ThreadConfiguration(engine.Resolution, json_schema_serialization_defaults_required=True):
    """A thread's stored role, agent and deviations, and what they resolve to now."""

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


class RemoveTurnBody(ContractModel):
    turn: str
    restore_files: bool = True


class RemoveTurnAnswer(ContractModel):
    dropped_turns: list[str]


class ToolStatusAnswer(ContractModel):
    lines: list[StatusLine]


class EarlierItemsAnswer(ContractModel):
    before: str
    tool_names: list[str]


class ItemsAnswer(ContractModel):
    items: list[engine.Item]
    # The `before` that reads the next older page, and the tools used in what is left out; null at the transcript's start
    earlier: EarlierItemsAnswer | None


_ITEM = TypeAdapter(engine.Item)
_EARLIER = TypeAdapter(EarlierItemsAnswer | None)


class ToolOutputAnswer(ContractModel):
    output: str


class LegacyItemsAnswer(ContractModel):
    items: list[pi_session_files.ThreadItem]
    complete: bool
    # The items follow this one, which the caller holds; None for the whole transcript
    after: str | None = None


class PasskeyApproval(ContractModel):
    is_always_allowed: bool
    vault: passkeys.Vault | None = None
    """Where a new passkey goes; only for a request to create one."""


class SecretAnswerBody(ContractModel):
    """Exactly one of a reference, a value, `decline: true` or, for a passkey request, an approval."""

    reference: str | None = None
    value: SecretStr | None = None
    decline: Literal[True] | None = None
    approval: PasskeyApproval | None = None

    @model_validator(mode="after")
    def _is_one_answer(self) -> "SecretAnswerBody":
        given_answers = [answer for answer in (self.reference, self.value, self.decline, self.approval) if answer is not None]
        if len(given_answers) != 1:
            raise ValueError("Send exactly one of a reference, a value, an approval or decline: true")
        return self


class SecretRequestsAnswer(ContractModel):
    requests: list[SecretRequest]


# The sandbox gives the untrusted page an opaque origin. The panel's frame (`HtmlFrame.tsx`) sets the same limits.
WIDGET_PAGE_HEADERS = {
    "Content-Security-Policy": "sandbox allow-scripts; default-src https: data: blob: 'unsafe-inline' 'unsafe-eval';"
    " connect-src 'none'; form-action 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


class SessionLogAnswer(ContractModel):
    entries: list[SessionLogEntry]
    decisions: list[SessionDecision]
    topics: list[SessionTopic]


class BriefingsAnswer(ContractModel):
    briefings: dict[str, Briefing]


class SeenReportsBody(ContractModel):
    until: datetime
    """When the newest report the user has read was made."""


class RejectedDecisionBody(ContractModel):
    code: str
    asked_at: datetime
    """Which question the user saw under the code."""


class UiPartsAnswer(ContractModel):
    parts: list[UiPart]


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
    return lambda thread_id: thread_feed.announce_changed(identity.user_id, thread_id)


AnnounceChanged = Annotated[Callable[[str], None], Depends(get_change_announcer)]


@http_router.get("/harnesses")
async def get_harnesses() -> list[engine.Harness]:
    return await engine.harnesses()


def _mount_thread_repositories(
    summaries: list[engine.ThreadSummary], roots: FileRoots, projects: ProjectStore
) -> list[str]:
    """Mount the threads' repositories, each with a project, but those the user unmounted; answers the new mounts."""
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
    thread_id: Annotated[list[str] | None, Query(alias="threadId")] = None,
) -> list[engine.ThreadSummary]:
    """The user's threads but side questions, newest registered first; *thread_id* asks for these alone.

    Mounts the repositories of the threads as file roots with a project.
    """
    summaries = await user_threads.list_threads(owners, imports, secrets, thread_id)
    mounted = await asyncio.to_thread(_mount_thread_repositories, summaries, roots, projects)
    if mounted:
        after_answer.add_task(mounted_repositories.register, mounted)
    return await user_threads.with_records(configs, summaries)


def _agent_ref(agent_id: str | None) -> AgentRef | None:
    return None if agent_id is None else AgentRef(id=agent_id)


@http_router.post("")
async def post_thread(
    body: NewThreadBody, pool: Pool, identity: Identity
) -> engine.ThreadSummary:
    """Start a coding thread in *cwd*, or in a workspace of its own where the settings of *cwd* ask for a worktree."""
    started = spare_threads.start_thread(
        pool,
        identity.user_id,
        Path(body.cwd),
        role=engine.CODING_ROLE,
        model=body.model,
        agent=_agent_ref(body.agent),
        title=body.title,
        branch=body.branch,
    )
    return await factory_result(started)


# Declared before the `/{thread_id}` routes, which would otherwise take `defaults` for a thread id.
@http_router.get("/defaults")
async def get_defaults(cwd: str, agent: str | None = None) -> engine.NewThreadDefaults:
    """What a new coding thread with *agent* in *cwd* starts on, and which layer of settings chose the model."""
    resolution = await engine.resolve(Path(cwd), engine.CODING_ROLE, agent=_agent_ref(agent))
    return engine.NewThreadDefaults(
        harness=resolution.harness,
        model=resolution.model,
        thinking=resolution.thinking,
        model_place=resolution.place_of("model"),
    )


@http_router.get("/branches")
async def get_branches(cwd: str) -> WorkspaceTargets | None:
    """The branches a new thread in *cwd* can start from, or why it gets no worktree (`no_worktree`).

    Null outside git, and where the settings of *cwd* ask for no worktree.
    """
    resolution = await engine.resolve(Path(cwd), engine.CODING_ROLE)
    return await factory_result(thread_workspaces.workspace_targets(Path(cwd))) if resolution.worktree else None


@http_router.get("/briefings")
async def get_briefings(owners: Owners, logs: Logs) -> BriefingsAnswer:
    """The briefing of each of the user's threads that has a report, by thread id."""
    thread_ids = await asyncio.to_thread(owners.listed)
    return BriefingsAnswer(briefings=await asyncio.to_thread(logs.briefings, thread_ids))


@http_router.get("/unmerged")
def get_unmerged(owners: Owners, pool: Pool) -> list[str]:
    """The listed threads whose workspace holds work not merged into its target, also after its worktree was released."""
    unmerged = thread_workspaces.unmerged_threads(pool)
    return [thread_id for thread_id in owners.listed() if thread_id in unmerged]


@http_router.get("/subagents")
async def get_with_subagents(owners: Owners) -> list[str]:
    """The listed threads a subagent still works for: one of its own or of the factory."""
    return await user_threads.with_running_subagents(owners)


@http_router.get("/skills")
async def get_skills() -> list[engine.SkillSummary]:
    """The user's skill library: a message opening with `$<name>` hands that skill to the agent."""
    return await engine.skills()


@http_router.get("/search")
async def get_search(owners: Owners, imports: Imports, q: str) -> list[engine.ThreadSearchResult]:
    return await user_threads.search(owners, imports, q)


def session_roots() -> tuple[Path, ...]:
    return pi_session_files.session_roots()


SessionRoots = Annotated[tuple[Path, ...], Depends(session_roots)]
SESSION_NOT_FOUND = "Session not found"
SESSION_MESSAGES_MISSING = "This session has no messages on disk: they are not written yet, or were deleted"


@dataclass(frozen=True)
class _LegacySession:
    """The files that hold a session: its own and, for a factory agent run as engine threads, theirs."""

    own_file: Path | None
    thread_files: list[Path]
    has_missing_thread: bool = False

    @property
    def files(self) -> list[Path]:
        return [*([self.own_file] if self.own_file else []), *self.thread_files]


def _find_legacy_session(session_id: str, roots: tuple[Path, ...]) -> _LegacySession:
    recorded = factory_agent_sessions.recorded_session(session_id)
    if recorded is None or not recorded.thread_ids:
        # A recorded file can be missing from its folder, e.g. after a move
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
    """The own file's items, then each thread's, oldest thread first."""
    session = _find_legacy_session(session_id, roots)
    items: list[pi_session_files.ThreadItem] = []
    is_complete = not session.has_missing_thread
    for path in session.files:
        transcript = pi_session_files.read_transcript(path, session_id)
        # Beside threads the own file is a growing log, which would insert items into the middle of the joined list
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
    """The conversation of a session that is not the user's thread, or what follows its item *after*.

    An unknown *after* answers the whole. `complete` is false when a line did not parse or a file is missing.
    """
    transcript = await asyncio.to_thread(_read_legacy_transcript, session_id, roots)
    held = next((index for index, item in enumerate(transcript.items) if item["itemId"] == after), None) if after else None
    items = transcript.items if held is None else transcript.items[held + 1 :]
    return LegacyItemsAnswer(items=items, complete=transcript.is_complete, after=None if held is None else after)


@http_router.get("/legacy/{session_id}/images/{entry_id}/{image_index}")
async def get_legacy_image(session_id: str, entry_id: str, image_index: int, roots: SessionRoots) -> Response:
    """An image of a legacy session; a stored type other than `image/*` answers 404."""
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
    """Tokens and cost of all sessions on every host; `refresh` reads this host's changed session files first."""
    if refresh:
        await asyncio.to_thread(usage_report.refresh, get_postgres_pool())
    names = await machines.host_names()
    return await asyncio.to_thread(usage_report.usage_report, get_postgres_pool(), time_range, granularity, names)


@http_router.get("/usage/changes")
def get_usage_changes(after: Annotated[int, Query(ge=0)] = 0, feed: UUID | None = None) -> usage_sync.UsageChanges:
    """This host's usage records that another host of the user does not hold yet."""
    return usage_sync.changes_after(get_postgres_pool(), feed, after)


@http_router.get("/{thread_id}")
async def get_thread(thread_id: OwnedThread, imports: Imports, configs: Configs) -> engine.ThreadSummary:
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is None or not imported.is_read_only:
        # Unlike in lists, an open secret request does not make it `waiting`: no event would end that in an open view
        summary = await asyncio.to_thread(thread_imports.with_imported, await engine.get_thread(thread_id), imported)
        (summary,) = await asyncio.to_thread(user_threads.with_supervisors, [summary])
        (summary,) = await user_threads.with_records(configs, [summary])
        return summary
    summary = await asyncio.to_thread(thread_imports.read_only_summary, imported)
    if summary is None:
        raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
    return summary


@http_router.get("/{thread_id}/items", response_model=ItemsAnswer)
async def get_items(
    thread_id: OwnedThread,
    imports: Imports,
    owners: Owners,
    before: Annotated[str | None, Query()] = None,
    since: Annotated[str | None, Query()] = None,
    whole: Annotated[bool, Query()] = False,
) -> Response:
    """A page of the transcript, oldest first: the newest, or the one before item `before` (an answer's `earlier`).

    `since` widens it back to that item, `whole` to the first. Long tool outputs are shortened. A read-only import
    has no items here, a side question only those after its fork.
    """
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is not None and imported.is_read_only:
        return _items_response(engine.TranscriptPage(items=[], earlier=None))
    transcript = await engine.items(thread_id)
    forked_at = await asyncio.to_thread(owners.side_question_created_at, thread_id)

    def page_response() -> Response:
        items = transcript
        if forked_at is not None:
            # Items copied at the fork keep their old times
            items = [item for item in transcript if datetime.fromisoformat(str(item["at"])) > forked_at]
        return _items_response(engine.transcript_page(items, before, since=since, whole=whole))

    try:
        return await asyncio.to_thread(page_response)
    except engine.ItemNotFound as error:
        raise HTTPException(status_code=404, detail="Transcript item not found") from error


def _items_response(page: engine.TranscriptPage) -> Response:
    """*page* as the JSON of an `ItemsAnswer`.

    Written item by item: one call for a long transcript would hold the interpreter's lock, and so the event loop.
    """
    items = b",".join([_ITEM.dump_json(item) for item in page.items])
    earlier = page.earlier
    left_out = EarlierItemsAnswer(before=earlier.cursor, tool_names=earlier.tool_names) if earlier else None
    body = b'{"items":[%b],"earlier":%b}' % (items, _EARLIER.dump_json(left_out, by_alias=True))
    return Response(body, media_type="application/json")


@http_router.get("/{thread_id}/tool-outputs/{call_id:path}", dependencies=[Depends(engine_thread)])
async def get_tool_output(thread_id: OwnedThread, call_id: str, response: Response) -> ToolOutputAnswer:
    """The whole output of an ended tool call."""
    output = await engine.tool_output(thread_id, call_id)
    if output is None:
        raise HTTPException(status_code=404, detail="Tool output not found")
    # An ended call's output never changes
    response.headers["Cache-Control"] = "private, max-age=31536000, immutable"
    return ToolOutputAnswer(output=output)


@http_router.get("/{thread_id}/subagents")
async def get_subagents(thread_id: OwnedThread) -> list[SubagentRow]:
    """The subagents the thread started, oldest first, ended ones included."""
    return await genai_host.subagents(thread_id)


@http_router.get("/{thread_id}/subagents/{subagent_id}/report")
async def get_subagent_report(thread_id: OwnedThread, subagent_id: str) -> SubagentReport:
    return await genai_host.subagent_report(thread_id, subagent_id)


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


# A `path` parameter: a Pi image id holds a `/`, which the URL decodes before routing.
@http_router.get("/{thread_id}/images/{image_id:path}", dependencies=[Depends(engine_thread)])
async def get_image(
    image_id: str, mime: Annotated[str, Query(pattern=IMAGE_MIME_PATTERN)], thumbnail: bool = False
) -> Response:
    """An image of a transcript item, served as *mime* or as a small WebP *thumbnail*."""
    content = await engine.image(image_id, mime)
    if thumbnail and (small := await asyncio.to_thread(image_thumbnail, content)) is not None:
        content, mime = small, THUMBNAIL_MIME
    # An image id never gets other bytes
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, max-age=31536000, immutable",
        **content_policy(mime),
    }
    return Response(content=content, media_type=mime, headers=headers)


@http_router.post("/{thread_id}/send", status_code=204)
async def post_send(thread_id: EngineThread, body: SendBody, pool: Pool, logs: Logs) -> None:
    """Send a message, preceded by what the agent was not told yet: `!` output and a conflict of its workspace.

    A repeat of a `message_key` the thread holds answers the same and changes nothing.
    """
    images = [engine.ImageRef(mime_type=image.mime_type, data=image.data) for image in body.images]
    try:
        with http_errors((WorkspaceEnded, 409, None)):
            await factory_result(thread_sends.send(pool, thread_id, body.text, images, body.mode, body.message_key))
        await asyncio.to_thread(spare_threads.note_use, pool, thread_id)
    except MessageAlreadySent:
        # The first request may have failed after the engine took the message: its answers are noted below
        pass
    except engine.EngineOutdated as exc:
        detail = {"code": ENGINE_OUTDATED, "message": await _engine_update_message()}
        raise HTTPException(status_code=503, detail=detail) from exc
    await _note_answers(logs, thread_id, body.text)


async def _note_answers(logs: SessionLogs, thread_id: str, text: str) -> None:
    """Settle the decisions a delivered message answers.

    A database failure leaves them open: answering it as an error would make the user send the message twice.
    """
    try:
        await asyncio.to_thread(logs.note_message, thread_id, text)
    except psycopg.Error:
        log.exception("a message of thread %s was sent, the decisions it answers stay open", thread_id)


async def _engine_update_message() -> str:
    try:
        running = sum(session.status == "running" for session in await engine.list_sessions())
    except (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed):
        running = 0  # the count is a hint: without it the send is still refused as one to repeat
    if running == 0:
        return "The engine must be updated before this session can go on"
    sessions = "1 session is" if running == 1 else f"{running} sessions are"
    return f"The engine must be updated before this session can go on, and {sessions} still running"


@http_router.post("/{thread_id}/shell")
async def post_shell(thread_id: EngineThread, body: ShellBody, ui_parts: UiParts, pool: Pool) -> ShellAnswer:
    """Run the command in the thread's folder and record it; with `context` its output goes with the next send.

    Read-only while the thread reads the repository's main checkout; 409 once its workspace was released.
    """
    with http_errors((WorkspaceEnded, 409, None)):
        place = await factory_result(thread_workspaces.shell_place(pool, thread_id))
    with http_errors((OSError, 422, None)):
        run = await thread_shell.run_shell(body.command, place.folder, is_read_only=place.is_read_only)
    await asyncio.to_thread(ui_parts.add, thread_id, thread_shell.shell_part(body.command, run, body.context))
    return ShellAnswer(output=run.output, exit_code=run.exit_code, truncated=run.is_truncated)


@http_router.post("/{thread_id}/interrupt", status_code=204)
async def post_interrupt(thread_id: EngineThread, secrets: Secrets) -> None:
    """Stop the running turn and decline the secrets it asked for."""
    await engine.interrupt(thread_id)
    await asyncio.to_thread(secrets.decline_open, thread_id)


@http_router.put("/{thread_id}/model", status_code=204)
async def put_model(thread_id: EngineThread, body: ModelBody, configs: Configs, announce: AnnounceChanged) -> None:
    """Switch the thread's model; one of another harness is refused."""
    await engine.set_model(thread_id, body.model)
    await asyncio.to_thread(configs.set_model, thread_id, body.model)
    announce(thread_id)


@http_router.get("/{thread_id}/configuration", response_model_exclude_unset=True)
async def get_configuration(thread_id: OwnedThread, configs: Configs) -> ThreadConfiguration:
    config = await asyncio.to_thread(configs.get, thread_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Thread has no configuration record")
    summary = await engine.get_thread(thread_id)
    resolution = await engine.resolve(Path(summary.cwd), config.role, config.deviations, config.agent)
    resolved = resolution.model_dump(exclude_unset=True, exclude={"agent", "issues"})
    return ThreadConfiguration(
        role=config.role, deviations=config.deviations, agent=config.agent, issues=resolution.issues, **resolved
    )


@http_router.put("/{thread_id}/pin", status_code=204)
async def put_pin(thread_id: EngineThread, body: PinBody, announce: AnnounceChanged) -> None:
    await engine.set_pinned(thread_id, body.pinned)
    announce(thread_id)


@http_router.put("/{thread_id}/title", status_code=204)
async def put_title(thread_id: EngineThread, body: TitleBody, announce: AnnounceChanged) -> None:
    await engine.rename_thread(thread_id, body.title)
    announce(thread_id)


RELEASE_REFUSED = ((SessionsAtWork, WorkspaceEnded), 409, None)


@http_router.post("/{thread_id}/archive", status_code=204)
async def post_archive(
    thread_id: OwnedThread, body: ArchiveBody, imports: Imports, pool: Pool, announce: AnnounceChanged
) -> None:
    """Archive or unarchive the thread; 409 while the workspace it was opened for cannot be released."""
    with http_errors(RELEASE_REFUSED):
        is_to_announce = await factory_result(user_threads.set_archived(pool, imports, thread_id, body.archived))
    if is_to_announce:
        announce(thread_id)


@http_router.delete("/{thread_id}", status_code=204)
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


@http_router.post("/{thread_id}/command", status_code=204)
async def post_command(thread_id: EngineThread, body: CommandBody, pool: Pool, logs: Logs) -> None:
    """Run the harness command, which can start a turn; 409 once the thread's workspace was released."""
    with http_errors((WorkspaceEnded, 409, None)):
        turn = await factory_result(thread_sends.run_command(pool, thread_id, body.name, body.args))
    # A skill or template sends its arguments as the user's message, an extension's command does not
    if turn is not None:
        await _note_answers(logs, thread_id, body.args)


@http_router.post("/{thread_id}/dialogs/{dialog_id}", status_code=204)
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


@http_router.post("/{thread_id}/pending/{message_id}/take-back")
async def post_take_back_pending(thread_id: EngineThread, message_id: str, pool: Pool, logs: Logs) -> engine.TakenBackMessage:
    """Take a waiting message off the queue; 409 once the agent is taking it, 404 once it is gone."""
    with http_errors((WorkspaceEnded, 409, None)):
        message = await thread_sends.take_back(pool, thread_id, message_id)
    try:
        await asyncio.to_thread(logs.withdraw_message, thread_id, message.text)
    except psycopg.Error:
        # The message is off the queue: its text must still reach the user
        log.exception("message %s of thread %s was taken back, its decisions stay settled", message_id, thread_id)
    return message


@http_router.post("/{thread_id}/pending/{message_id}/steer", status_code=204)
async def post_steer_pending(thread_id: EngineThread, message_id: str) -> None:
    """Give a waiting message to the running turn; 409 once the agent is taking it, 404 once it is gone."""
    await engine.steer_pending(thread_id, message_id)


@http_router.post("/{thread_id}/remove-turn")
async def post_remove_turn(
    thread_id: EngineThread, body: RemoveTurnBody, pool: Pool, logs: Logs, announce: AnnounceChanged
) -> RemoveTurnAnswer:
    """Remove the turn and every later one; answers which."""
    dropped_turns = await engine.remove_turn(thread_id, body.turn, body.restore_files)
    await thread_workspaces.forget_told_notes(pool, thread_id)
    await asyncio.to_thread(logs.forget_told_rejections, thread_id)
    announce(thread_id)
    return RemoveTurnAnswer(dropped_turns=dropped_turns)


@http_router.get("/{thread_id}/tool-status")
async def get_tool_status(thread_id: OwnedThread, tool_status: ToolStatus) -> ToolStatusAnswer:
    return ToolStatusAnswer(lines=await asyncio.to_thread(tool_status.lines, thread_id))


@http_router.get("/{thread_id}/secrets")
async def get_secrets(thread_id: OwnedThread, secrets: Secrets) -> SecretRequestsAnswer:
    """The thread's open secret requests, oldest first."""
    return SecretRequestsAnswer(requests=await asyncio.to_thread(secrets.open_requests, thread_id))


@http_router.post("/{thread_id}/secrets/{request_id}", status_code=204)
async def post_secret_answer(
    thread_id: ThreadOpenToPreviews, request_id: str, body: SecretAnswerBody, secrets: Secrets, pool: Pool
) -> None:
    """Answer an open request or decline it; a reference that does not resolve now answers 422 with the reason."""
    with http_errors((SecretRequestNotFound, 404, SECRET_REQUEST_NOT_FOUND), (SecretReferenceRefused, 422, None)):
        if body.reference is not None:
            await asyncio.to_thread(secrets.answer, thread_id, request_id, body.reference)
        elif body.approval is not None:
            await asyncio.to_thread(_approve_passkey, pool, secrets, thread_id, request_id, body.approval)
        elif body.value is not None:
            await asyncio.to_thread(secrets.require_open, thread_id, request_id, "secret")
            # The value goes to genai-host alone, never into the database
            await genai_host.put_secret_value(request_id, thread_id, body.value.get_secret_value())
            await asyncio.to_thread(secrets.answer_by_value, thread_id, request_id)
        else:
            await asyncio.to_thread(secrets.decline, thread_id, request_id)


def _approve_passkey(
    pool: ConnectionPool, secrets: ThreadSecrets, thread_id: str, request_id: str, approval: PasskeyApproval
) -> None:
    secrets.require_open(thread_id, request_id)
    request = secrets.approval(thread_id, request_id)
    if request.kind == "secret":
        raise SecretReferenceRefused("This request needs a secret, not an approval")
    if request.kind == "create_passkey":
        if approval.vault is None:
            raise SecretReferenceRefused("Choose the vault the new passkey goes to")
        passkeys.require_usable(approval.vault)
        secrets.approve(thread_id, request_id, approval.vault, is_always_allowed=approval.is_always_allowed)
        return
    entry = vault_access.passkey_for_host(pool, request.name)
    if entry is None:
        raise SecretReferenceRefused(f"Agents have no passkey for {request.name} any more")
    passkeys.fetch(entry.reference)
    secrets.approve(thread_id, request_id, entry.reference, is_always_allowed=approval.is_always_allowed)
    if approval.is_always_allowed:
        vault_access.set_always_allowed(pool, "passkey", entry.name, True)


@http_router.get("/{thread_id}/log")
async def get_session_log(thread_id: OwnedThread, logs: Logs) -> SessionLogAnswer:
    """What the thread's agent reported, newest first, every decision it asked for and the history by topic."""
    entries, decisions, topics = await asyncio.gather(
        asyncio.to_thread(logs.entries, thread_id),
        asyncio.to_thread(logs.decisions, thread_id),
        asyncio.to_thread(logs.topics, thread_id),
    )
    return SessionLogAnswer(entries=entries, decisions=decisions, topics=topics)


@http_router.post("/{thread_id}/log/seen", status_code=status.HTTP_204_NO_CONTENT)
async def mark_reports_seen(thread_id: OwnedThread, body: SeenReportsBody, logs: Logs) -> None:
    """The user closed the news: its reports become history."""
    await asyncio.to_thread(logs.mark_seen, thread_id, body.until)


@http_router.post("/{thread_id}/log/reject", status_code=status.HTTP_204_NO_CONTENT)
async def reject_decision(thread_id: OwnedThread, body: RejectedDecisionBody, logs: Logs) -> None:
    """The user closed a decision without an answer; one already answered stays as it is."""
    await asyncio.to_thread(logs.reject, thread_id, body.code, body.asked_at)


@http_router.get("/{thread_id}/ui-parts")
async def get_ui_parts(thread_id: OwnedThread, ui_parts: UiParts) -> UiPartsAnswer:
    """The thread's UI-only parts, oldest first."""
    return UiPartsAnswer(parts=await asyncio.to_thread(ui_parts.parts, thread_id))


@http_router.get("/{thread_id}/plots/{call_id}")
async def get_plot(thread_id: OwnedThread, call_id: str, ui_parts: UiParts) -> dict[str, JsonValue]:
    """The Plotly figure of a plot the agent showed."""
    figure = await asyncio.to_thread(ui_parts.figure, thread_id, call_id)
    if not isinstance(figure, dict):
        raise HTTPException(status_code=404, detail="Plot not found")
    return figure


@http_router.get("/{thread_id}/widgets/{widget_id}/page", response_class=HTMLResponse)
async def get_widget_page(thread_id: OwnedThread, widget_id: str, ui_parts: UiParts) -> HTMLResponse:
    """A widget's newest version as a page of its own."""
    part = await asyncio.to_thread(ui_parts.widget, thread_id, widget_id)
    if part is None or not isinstance(part.content, dict):
        raise HTTPException(status_code=404, detail="Widget not found")
    return HTMLResponse(str(part.content.get("html", "")), headers=WIDGET_PAGE_HEADERS)


@http_router.post("/{thread_id}/widgets/{widget_id}/errors", status_code=204)
async def post_widget_error(
    thread_id: ThreadOpenToPreviews, widget_id: str, body: WidgetErrorBody, ui_parts: UiParts
) -> None:
    """Note a script error of the shown widget; the agent gets it with the thread's next send, once per version."""
    await asyncio.to_thread(ui_parts.add_widget_error, thread_id, widget_id, body.message)


@http_router.get("/{thread_id}/checkpoints")
async def get_checkpoints(thread_id: OwnedThread) -> list[engine.Checkpoint]:
    """The checkpoints the thread can return to, oldest first."""
    return await engine.checkpoints(thread_id)


@http_router.get("/{thread_id}/usage")
async def get_thread_usage(thread_id: OwnedThread) -> engine.TokenUsage:
    """Tokens and cost of the thread's ended turns."""
    return await engine.thread_usage(thread_id)


@http_router.post("/{thread_id}/fork")
async def post_fork(
    thread_id: OwnedThread, body: ForkBody, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary:
    """A new thread from the checkpoint, in its parent's workspace, if any."""
    return await user_threads.fork(pool, owners, configs, thread_id, body.checkpoint_id)


@http_router.post("/{thread_id}/side-questions")
async def post_side_question(
    thread_id: EngineThread, owners: Owners, configs: Configs, pool: Pool
) -> engine.ThreadSummary:
    """Fork the thread for a /btw question; no list shows the fork."""
    return await user_threads.start_side_question(pool, owners, configs, thread_id)


@http_router.get("/{thread_id}/side-questions")
async def get_side_questions(
    thread_id: OwnedThread, owners: Owners, configs: Configs, secrets: Secrets
) -> list[engine.ThreadSummary]:
    """The thread's side questions, oldest first."""
    return await user_threads.with_records(configs, await user_threads.side_questions(owners, secrets, thread_id))


@router.websocket(f"{PREFIX}/ws")
async def thread_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None:
    # Accepted before any refusal: the browser reads a close before the handshake as 1006, whatever its code.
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
    try:
        await relay_until_first_ends(
            _panel_to_browser_stream(websocket, upstream), _browser_stream_to_panel(websocket, upstream)
        )
    finally:
        await upstream.close()
    if websocket.client_state == WebSocketState.CONNECTED:
        code = _sendable_close_code(upstream.close_code, status.WS_1011_INTERNAL_ERROR)
        with suppress(RuntimeError, ConnectionClosed):
            await websocket.close(code, upstream.close_reason or "")


@router.websocket(f"{PREFIX}/{{thread_id}}/browser")
async def thread_browser_socket(
    websocket: WebSocket, thread_id: str, identity: Annotated[RequestIdentity, Depends(get_request_identity)]
) -> None:
    # Accepted before any refusal: the browser reads a close before the handshake as 1006, whatever its code.
    await websocket.accept()
    if not is_allowed_websocket(websocket, identity):
        await websocket.close(code=POLICY_VIOLATION)
        return
    try:
        await asyncio.to_thread(get_thread_owners(identity).require, thread_id)
    except ThreadNotOwned:
        await websocket.close(code=THREAD_NOT_OWNED_CLOSE_CODE, reason=THREAD_NOT_FOUND)
        return
    # Browser sessions are machine-wide and named by thread id: a preview would steer the real thread's browser
    if await asyncio.to_thread(is_foreign_thread, thread_id):
        await websocket.close(code=POLICY_VIOLATION, reason=FOREIGN_THREAD)
        return
    try:
        upstream = await genai_host.open_browser_stream(thread_id)
    except genai_host.GenaiHostUnavailable as exc:
        reason = str(exc).encode()[:MAX_CLOSE_REASON_BYTES].decode(errors="ignore")
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR, reason=reason)
        return
    await _relay_browser_stream(websocket, upstream)


router.include_router(http_router, prefix=PREFIX)
