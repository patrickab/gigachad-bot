"""`/api/internal/tools`: what genai-host's MCP tool server asks the backend for (contract gigachad-tool-server).

- Authenticated only by genai-host's full bearer token (`lib.model_access.genai_host.token()`), checked before anything else; never by
  Tailnet identity, so these routes carry no identity dependency and answer 401 to anything else
- Secret requests of a thread (`lib.threads.thread_secrets`): open one and wait until it is answered, declined or timed out
- Secrets by name come from the owner's allow list (`lib.threads.secret_allow_list`), by handle from an answered request
- UI-only parts of a thread (`lib.threads.thread_ui_parts`): stored as genai-host sends them, already masked
- Thread items of tool servers (`lib.threads.thread_tool_status`): a `status` item sets or clears its line, a `notice` is
  relayed live to the thread's sockets under a fresh id and never stored
- A thread's config record (`lib.threads.thread_configs`, contract thread-config): genai-host reads it before every turn and
  creates it only to adopt a thread that has none; a create never overwrites (409)
- The plugins of the project a thread works in (`lib.host_programs.plugins`), found by the thread's workspace: genai-host asks for them
  before every turn, since only threads of a project with plugins get the plugin tools
- The review and merge of the workspace a thread works in (`lib.threads.thread_workspaces`), asked for by its agent; every refusal
  is a text the agent can act on
- An address of this machine the agent's browser opens: the workspace's preview starts when it is that preview's
- The worktree a reading session's agent asks for (contract reading-session): stored here, carried out by
  `lib.threads.workspace_follow_ups` once the turn ended
- The figure a plot script draws (`lib.assistant.plots`); a script that fails answers 422 with the text to repair it from
- A reserved place on a machine for a job (`lib.machine_sync.machines`); a refusal says for every machine why it cannot take it
- The login of a further Claude subscription genai-host signed in to (`lib.machine_sync.claude_accounts`, contract claude-account)
- The scheduled tasks of the thread's owner (`lib.threads.scheduled_tasks`), all of them, whichever session made them; a thread
  nobody owns has none (404)
- `POST /secrets/resolve` is the one answer that carries a value: nothing here logs a body or puts a value into an
  error message. `POST /claude-accounts` takes its body unchecked, since FastAPI's validation errors quote what they refuse
"""

import asyncio
import base64
from datetime import datetime
import hmac
from pathlib import Path
from typing import Annotated, Any, Literal
import uuid

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from backend.http_plumbing import http_errors
from backend.routes.deps import Configs, Secrets, ToolStatus, UiParts, get_sandbox_runner
from backend.routes.scheduled_tasks import REFUSALS as TASK_REFUSALS
from config import is_production
from lib.assistant import plot_image, plots
from lib.assistant.agent_sandbox_adapter import SandboxRunner
from lib.assistant.plot_image import FigureNotDrawable, PlotImageFailed
from lib.assistant.plots import PlotFailed
from lib.content.project_store import project_states
from lib.factory_client.factory_cli import FactoryCallError, FactoryPluginMissing
from lib.factory_client.generated_models import FindingAnswer, FindingRuling
from lib.foundation.git import main_checkout, repository_top
from lib.foundation.upstream import ContractModel
from lib.host_programs import plugin_service, plugins
from lib.host_programs.plugins import Plugin, PluginFailed, PluginNotFound
from lib.machine_sync import claude_accounts, claude_api_keys
from lib.machine_sync.claude_accounts import AccountRefused, ProfileUnavailable
from lib.machine_sync.login_sync import LoginsUnreadable
from lib.machine_sync.machines import MachinesFileInvalid, NoRunner, Runner, RunnerRequest, request_runner
from lib.model_access import genai_host
from lib.previews import workspace_preview
from lib.storage.postgres_pool import get_postgres_pool
from lib.threads import engine, secret_allow_list, thread_owners, thread_workspaces
from lib.threads.scheduled_tasks import (
    PROMPT_MAX_LENGTH,
    TITLE_MAX_LENGTH,
    Schedule,
    ScheduledTask,
    ScheduledTasks,
    TaskDefinition,
)
from lib.threads.secret_allow_list import AllowListRefused, SecretNameUnknown
from lib.threads.thread_configs import ThreadConfig
from lib.threads.thread_owners import ThreadNotOwned
from lib.threads.thread_secrets import (
    MAX_REQUEST_TIMEOUT_SECONDS,
    OutcomeState,
    SecretHandleUnusable,
    SecretReferenceRefused,
    SecretRequestNotFound,
)
from lib.threads.thread_tool_status import NoticeLevel, ToolNotice
from lib.threads.thread_ui_parts import UiPart
from lib.threads.thread_workspaces import (
    NoHeldMerge,
    NoMergePending,
    NoThreadWorkspace,
    NotReading,
    ReviewLimitReached,
    WorkspaceBusy,
    WorkspaceEnded,
)
from lib.threads.workspace_follow_up_store import FollowUpPending
from lib.threads.workspace_reviews import DisputeUndecided, FixReport, NoReviewToAnswer

DEFAULT_REQUEST_TIMEOUT_SECONDS = 600
UNAUTHORIZED = "genai-host's bearer token is required"
WORKSPACE_REFUSALS = (
    (NoThreadWorkspace, 409, "This session works in no workspace of its own: there is nothing to review or merge."),
    ((FollowUpPending, NoHeldMerge, NoMergePending, ReviewLimitReached, WorkspaceBusy, WorkspaceEnded, FactoryCallError), 409, None),
    (DisputeUndecided, 409, None),
    (FactoryPluginMissing, 503, None),
)
NO_WORKTREE_NEEDED = "This session has no worktree of its own: make the change in the folder it works in, no other one opens."


def require_genai_host_token(authorization: Annotated[str | None, Header()] = None) -> None:
    """401 unless the request carries genai-host's full bearer token; without a token file nobody is let in."""
    try:
        expected = f"Bearer {genai_host.token()}"
    except genai_host.GenaiHostUnavailable:
        raise HTTPException(status_code=401, detail=UNAUTHORIZED) from None
    if authorization is None or not hmac.compare_digest(authorization.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail=UNAUTHORIZED)


router = APIRouter(prefix="/api/internal/tools", tags=["tool-server"], dependencies=[Depends(require_genai_host_token)])


class SecretRequestBody(ContractModel):
    name: str
    purpose: str
    timeout_seconds: float = Field(default=DEFAULT_REQUEST_TIMEOUT_SECONDS, gt=0, le=MAX_REQUEST_TIMEOUT_SECONDS)


class SecretRequestAnswer(ContractModel):
    state: OutcomeState
    handle: str | None = None


class SecretNames(ContractModel):
    names: list[str]


class ResolveByName(ContractModel):
    model_config = ConfigDict(extra="forbid")

    name: str


class ResolveByHandle(ContractModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str
    handle: str


class ResolvedSecret(ContractModel):
    value: str


class UiOnlyPartBody(ContractModel):
    """harness-bridge's `UiOnlyPart`; its `session` and `role` are not stored (the path names the thread)."""

    call_id: str
    tool: str
    at: datetime
    content: JsonValue


class ToolServerOrigin(ContractModel):
    kind: Literal["toolServer"]
    server: str


class StatusItem(ContractModel):
    type: Literal["status"]
    origin: ToolServerOrigin
    key: str
    text: str | None


class CommandAction(ContractModel):
    label: str
    kind: Literal["command"]
    name: str
    args: str | None = None


class UrlAction(ContractModel):
    label: str
    kind: Literal["url"]
    url: str


class NoticeItem(ContractModel):
    type: Literal["notice"]
    origin: ToolServerOrigin
    level: NoticeLevel
    text: str
    action: Annotated[CommandAction | UrlAction, Field(discriminator="kind")] | None = None


class ThreadItemBody(ContractModel):
    """harness-bridge's `ThreadItemPart` but its `session` (the path names the thread)."""

    at: datetime
    item: Annotated[StatusItem | NoticeItem, Field(discriminator="type")]


@router.post("/threads/{thread_id}/secret-requests", response_model_exclude_none=True)
async def post_secret_request(thread_id: str, body: SecretRequestBody, secrets: Secrets) -> SecretRequestAnswer:
    """Open a request in the thread's secrets card and answer once it settles or times out (then declined)."""
    with http_errors((ThreadNotOwned, 404, "Thread not found")):
        outcome = await secrets.request(thread_id, body.name, body.purpose, body.timeout_seconds)
    handle = outcome.request_id if outcome.state == "answered" else None
    return SecretRequestAnswer(state=outcome.state, handle=handle)


@router.post("/threads/{thread_id}/ui-parts", status_code=204)
async def post_ui_part(thread_id: str, body: UiOnlyPartBody, ui_parts: UiParts) -> None:
    """Store a tool call's output for people in the thread; its subscribed sockets hear `ui_parts_changed`."""
    part = UiPart(call_id=body.call_id, tool=body.tool, at=body.at, content=body.content)
    with http_errors((ThreadNotOwned, 404, "Thread not found")):
        await asyncio.to_thread(ui_parts.add, thread_id, part)


class WidgetView(ContractModel):
    """One version of a page `show_widget` shows."""

    widget: str
    title: str
    html: str


@router.get("/threads/{thread_id}/widgets/{widget_id}")
async def get_widget(thread_id: str, widget_id: str, ui_parts: UiParts) -> WidgetView:
    """The widget's newest version, which an edit changes; 404 when the thread has no such widget."""
    part = await asyncio.to_thread(ui_parts.widget, thread_id, widget_id)
    if part is None:
        raise HTTPException(status_code=404, detail="The thread has no such widget")
    return WidgetView.model_validate(part.content)


@router.post("/threads/{thread_id}/items", status_code=204)
async def post_thread_item(thread_id: str, body: ThreadItemBody, tool_status: ToolStatus) -> None:
    """Set or clear a tool server's status line, or relay its notice; subscribed sockets hear of either."""
    item = body.item
    with http_errors((ThreadNotOwned, 404, "Thread not found")):
        if isinstance(item, StatusItem):
            await asyncio.to_thread(tool_status.set_line, thread_id, item.origin.server, item.key, item.text, body.at)
            return
        action = item.action.model_dump(by_alias=True, exclude_none=True) if item.action is not None else None
        notice = ToolNotice(thread_id, uuid.uuid4().hex, item.level, item.text, action, body.at)
        await asyncio.to_thread(tool_status.announce_notice, notice)


class WorkspaceMergeBody(ContractModel):
    """The agent's changelog entry of the work, empty when it wrote none."""

    changelog: str = ""


class WorkspaceReviewBody(WorkspaceMergeBody):
    brief: str = Field(min_length=1)
    after_merge: str = ""
    new_worktree: bool = False


class AnsweredFinding(FindingAnswer):
    """What the agent made of the finding of this id, and what holds now or why not."""

    reason: str = Field(min_length=1)


class UserRuling(ContractModel):
    """What the user decided on the finding of this id: whether it has to be fixed, and why."""

    finding: str
    must_fix: bool
    reason: str = Field(min_length=1)


class StartedReview(ContractModel):
    """The review's number since the user last had a say, and how many the agent may start."""

    number: int
    limit: int


@router.post("/threads/{thread_id}/workspace/review")
async def post_workspace_review(thread_id: str, body: WorkspaceReviewBody) -> StartedReview:
    """Start the review; its result reaches the agent and the merge follows by themselves (`lib.threads.workspace_follow_ups`)."""
    with http_errors(*WORKSPACE_REFUSALS):
        number = await thread_workspaces.start_review(
            get_postgres_pool(), thread_id, body.brief, body.after_merge, new_worktree=body.new_worktree
        )
        await thread_workspaces.store_changelog(get_postgres_pool(), thread_id, body.changelog)
    return StartedReview(number=number, limit=thread_workspaces.MAX_REVIEWS)


class FixReportBody(ContractModel):
    """What the agent made of its latest review's findings, and what the user decided on them."""

    summary: str = Field(min_length=1)
    findings: list[AnsweredFinding]
    user_rulings: list[UserRuling] = Field(default=[])


@router.post("/threads/{thread_id}/workspace/fixes", status_code=204)
async def post_workspace_fixes(thread_id: str, body: FixReportBody) -> None:
    """Store the answers and rulings, for the user's view of the review and for the next reviewer."""
    rulings = [FindingRuling(finding=each.finding, must_fix=each.must_fix, reason=each.reason) for each in body.user_rulings]
    report = FixReport(summary=body.summary, findings=list(body.findings), user_rulings=rulings)
    with http_errors(*WORKSPACE_REFUSALS, (NoReviewToAnswer, 409, None)):
        await thread_workspaces.report_fixes(get_postgres_pool(), thread_id, report)


@router.post("/threads/{thread_id}/workspace/merge", status_code=204)
async def post_workspace_merge(thread_id: str, body: WorkspaceMergeBody | None = None) -> None:
    """Merge the workspace without review and gates once the agent's running turn ended and every session bound to it is idle."""
    with http_errors(*WORKSPACE_REFUSALS):
        await thread_workspaces.merge_now(get_postgres_pool(), thread_id)
        await thread_workspaces.store_changelog(get_postgres_pool(), thread_id, body.changelog if body else "")


@router.post("/threads/{thread_id}/workspace/hold", status_code=204)
async def post_workspace_hold(thread_id: str) -> None:
    """Hold the merge that is to follow by itself, since the user objects to it."""
    with http_errors(*WORKSPACE_REFUSALS):
        await thread_workspaces.hold_merge(get_postgres_pool(), thread_id)


@router.post("/threads/{thread_id}/workspace/resume", status_code=204)
async def post_workspace_resume(thread_id: str) -> None:
    """Let the held merge follow the running review again, since the user wants it after all."""
    with http_errors(*WORKSPACE_REFUSALS):
        await thread_workspaces.lift_hold(get_postgres_pool(), thread_id)


class PreviewOpenBody(ContractModel):
    """The address the agent's browser is about to open."""

    url: str


class PreviewOpened(ContractModel):
    """Why the preview at the address does not answer; None when it does or the address is none of a preview."""

    error: str | None


@router.post("/threads/{thread_id}/workspace/preview/open")
async def post_open_preview(thread_id: str, body: PreviewOpenBody) -> PreviewOpened:
    """Start the thread's app preview when the address is its own, and answer once it is reachable."""
    workspace = await thread_workspaces.workspace_of(get_postgres_pool(), thread_id)
    if workspace is None or workspace.is_ended or workspace.path is None:
        return PreviewOpened(error=None)
    error = await asyncio.to_thread(
        workspace_preview.open_for_agent, workspace.id, Path(workspace.repo), Path(workspace.path), body.url,
    )
    return PreviewOpened(error=error)


class WorktreeRequestBody(ContractModel):
    """What the user wants changed, as the plan the agent goes on with."""

    task: str = Field(min_length=1)


@router.post("/threads/{thread_id}/workspace/worktree", status_code=204)
async def post_worktree_request(thread_id: str, body: WorktreeRequestBody) -> None:
    """Have the reading agent woken in a worktree with its task once its turn ended; 409 when it can already change files."""
    with http_errors((NoThreadWorkspace, 409, NO_WORKTREE_NEEDED), (NotReading, 409, None)):
        await thread_workspaces.request_worktree(get_postgres_pool(), thread_id, body.task)


@router.get("/threads/{thread_id}/config", response_model_exclude_unset=True)
async def get_thread_config(thread_id: str, configs: Configs) -> ThreadConfig:
    """The thread's role, deviations and agent, null without one; 404 when it has no record."""
    config = await asyncio.to_thread(configs.get, thread_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Thread has no configuration record")
    return config


@router.post("/threads/{thread_id}/config", status_code=201, response_model_exclude_unset=True)
async def post_thread_config(thread_id: str, body: ThreadConfig, configs: Configs) -> ThreadConfig:
    """Create the record of a thread that has none (adoption); 409 when it has one, which stays unchanged."""
    with http_errors((ThreadNotOwned, 404, "Thread not found")):
        is_created = await asyncio.to_thread(configs.create, thread_id, body)
    if not is_created:
        raise HTTPException(status_code=409, detail="Thread already has a configuration record")
    return body


@router.get("/secrets/names")
async def get_secret_names() -> SecretNames:
    with http_errors((AllowListRefused, 422, None)):
        return SecretNames(names=await asyncio.to_thread(secret_allow_list.allowed_names))


@router.post("/secrets/resolve")
async def post_resolve(body: ResolveByName | ResolveByHandle, secrets: Secrets) -> ResolvedSecret:
    """The value of an allow-listed name, or of an answered request's handle of that thread."""
    with http_errors(
        (SecretNameUnknown, 404, None),
        (SecretHandleUnusable, 409, None),
        (SecretRequestNotFound, 404, None),
        (SecretReferenceRefused, 422, None),
        (AllowListRefused, 422, None),
    ):
        if isinstance(body, ResolveByName):
            value = await asyncio.to_thread(secret_allow_list.resolve, body.name)
        else:
            value = await asyncio.to_thread(secrets.resolve, body.thread_id, body.handle)
    return ResolvedSecret(value=value)


class PluginAction(ContractModel):
    name: str
    signature: str
    description: str


class WorkspacePlugin(ContractModel):
    plugin: str
    title: str
    description: str
    actions: list[PluginAction] = Field(default_factory=list)
    # Why its actions cannot be listed.
    error: str | None = None


class WorkspacePlugins(ContractModel):
    plugins: list[WorkspacePlugin]


class PluginCall(ContractModel):
    workspace: str
    plugin: str
    action: str
    input: dict[str, JsonValue] = Field(default_factory=dict)


class PluginCallResult(ContractModel):
    result: JsonValue


def _workspace_plugins(workspace: str) -> tuple[Path, list[Plugin]]:
    """The main checkout of *workspace* and the plugins of the projects it belongs to."""
    folder = main_checkout(Path(workspace)) or Path(workspace)
    if not (available := plugins.all_plugins()):
        return folder, []
    states = project_states(get_postgres_pool(), list(available))
    return folder, [plugin for slug in plugins.projects_of_folder(states, folder) for plugin in available[slug]]


@router.get("/plugins")
def get_plugins(workspace: str) -> WorkspacePlugins:
    """The plugins a thread in *workspace* can use; runs none of their code."""
    _, found = _workspace_plugins(workspace)
    entries = [WorkspacePlugin(plugin=p.name, title=p.title, description=p.description, error=p.error) for p in found]
    return WorkspacePlugins(plugins=entries)


@router.get("/plugins/actions")
async def get_plugin_actions(workspace: str) -> WorkspacePlugins:
    """The same with each plugin's actions, which starts their servers."""
    folder, found = await asyncio.to_thread(_workspace_plugins, workspace)

    async def described(plugin: Plugin) -> WorkspacePlugin:
        actions, error = [], plugin.error
        try:
            actions = [PluginAction.model_validate(action) for action in await plugin_service.host().actions(plugin, folder)]
        except PluginFailed as failure:
            error = str(failure)
        return WorkspacePlugin(plugin=plugin.name, title=plugin.title, description=plugin.description, actions=actions, error=error)

    return WorkspacePlugins(plugins=await asyncio.gather(*map(described, found)))


@router.post("/plugins/call")
async def post_plugin_call(body: PluginCall) -> PluginCallResult:
    folder, found = await asyncio.to_thread(_workspace_plugins, body.workspace)
    plugin = next((plugin for plugin in found if plugin.name == body.plugin), None)
    if plugin is None:
        names = ", ".join(plugin.name for plugin in found) or "none"
        raise HTTPException(status_code=404, detail=f"This project has no plugin {body.plugin}. Plugins: {names}")
    with http_errors((PluginNotFound, 404, None), (PluginFailed, 422, None)):
        return PluginCallResult(result=await plugin_service.host().call(plugin, folder, body.action, body.input))


class PlotScript(ContractModel):
    script: str


@router.post("/plots")
async def post_plot(body: PlotScript, runner: Annotated[SandboxRunner, Depends(get_sandbox_runner)]) -> dict[str, JsonValue]:
    """The Plotly figure the script draws."""
    with http_errors((PlotFailed, 422, None)):
        return await plots.draw(runner, body.script)


class PlotImageRequest(ContractModel):
    figure: dict[str, JsonValue]


class PlotImage(ContractModel):
    # Base64 PNG.
    data: str
    # What a reader could not read in it, a sentence each.
    notes: list[str]


@router.post("/plots/image")
async def post_plot_image(body: PlotImageRequest) -> PlotImage:
    """The figure as the image its agent checks it by. 422: Plotly fails on it, 503: no image can be drawn here."""
    with http_errors((FigureNotDrawable, 422, None), (PlotImageFailed, 503, None)):
        image, notes = await plot_image.draft(body.figure)
    return PlotImage(data=base64.b64encode(image).decode(), notes=notes)


@router.post("/runners")
async def post_runner(body: RunnerRequest) -> Runner:
    with http_errors(((NoRunner, MachinesFileInvalid), 409, None)):
        return await request_runner(body)


class RequestedSchedule(ContractModel):
    """A `Schedule` whose timezone, left out, is the one the task has."""

    cron: str | None = None
    biweekly: bool = False
    every_minutes: int | None = None
    run_at: datetime | None = None
    timezone: str | None = None

    def in_timezone(self, default: str) -> Schedule:
        return Schedule(**dict(self) | {"timezone": self.timezone or default})


class TaskRequest(ContractModel):
    """What an agent wants of a task; a field left out stays as it is, or is the default of a new task.

    `target` is where runs go: the calling session, or new ones in `cwd`, by default the task's folder, for a new task
    the session's repository.
    """

    title: str | None = Field(None, max_length=TITLE_MAX_LENGTH)
    prompt: str | None = Field(None, max_length=PROMPT_MAX_LENGTH)
    schedule: RequestedSchedule | None = None
    target: Literal["this_session", "new_sessions"] | None = None
    cwd: str | None = None
    enabled: bool | None = None


async def _tasks_of(thread_id: str) -> ScheduledTasks:
    """The scheduled tasks of the thread's owner."""
    with http_errors((ThreadNotOwned, 404, "This session is no gigachad thread: it has no scheduled tasks.")):
        owner = await asyncio.to_thread(thread_owners.owner_of, get_postgres_pool(), thread_id)
    return ScheduledTasks(get_postgres_pool(), owner)


def _lasting_folder(cwd: str) -> str:
    """*cwd*, or for a folder in a linked worktree the same one in the repository's main checkout."""
    folder = Path(cwd)
    if not folder.is_absolute() or not folder.is_dir():
        return cwd  # refused with its reason when the task is stored
    top, main = repository_top(folder), main_checkout(folder)
    return cwd if top is None or main is None or top == main else str(main / folder.resolve().relative_to(top))


async def _run_place(thread_id: str, body: TaskRequest) -> dict[str, Any]:
    """The `cwd` and `thread_id` of the task. A worktree ends with its session, so its main checkout takes its place."""
    if body.target == "this_session":
        return {"cwd": None, "thread_id": thread_id}
    if body.cwd is not None:
        return {"cwd": await asyncio.to_thread(_lasting_folder, body.cwd), "thread_id": None}
    folder = Path((await engine.get_thread(thread_id)).cwd)
    return {"cwd": str(await asyncio.to_thread(main_checkout, folder) or folder), "thread_id": None}


@router.get("/threads/{thread_id}/scheduled-tasks")
async def get_scheduled_tasks(thread_id: str) -> list[ScheduledTask]:
    return await asyncio.to_thread((await _tasks_of(thread_id)).listed)


@router.post("/threads/{thread_id}/scheduled-tasks")
async def post_scheduled_task(thread_id: str, body: TaskRequest) -> ScheduledTask:
    tasks = await _tasks_of(thread_id)
    if body.title is None or body.prompt is None or body.schedule is None or body.schedule.timezone is None:
        raise HTTPException(status_code=422, detail="A new task needs a title, a prompt and a schedule with its timezone")
    place = await _run_place(thread_id, body)
    schedule = body.schedule.in_timezone(body.schedule.timezone)
    definition = TaskDefinition(title=body.title, prompt=body.prompt, schedule=schedule, **place)
    with http_errors(*TASK_REFUSALS):
        return await asyncio.to_thread(tasks.create, definition, enabled=body.enabled is not False)


@router.post("/threads/{thread_id}/scheduled-tasks/{task_id}")
async def post_task_change(thread_id: str, task_id: uuid.UUID, body: TaskRequest) -> ScheduledTask:
    tasks = await _tasks_of(thread_id)
    with http_errors(*TASK_REFUSALS):
        task = await asyncio.to_thread(tasks.get, task_id)
        changes = {name: value for name in ("title", "prompt") if (value := getattr(body, name)) is not None}
        if body.schedule is not None:
            changes["schedule"] = body.schedule.in_timezone(task.schedule.timezone)
        # A task that starts new sessions already keeps its folder: the calling session may be of another repository.
        is_same_place = body.target == "new_sessions" and body.cwd is None and task.cwd is not None
        if (body.target is not None or body.cwd is not None) and not is_same_place:
            changes |= await _run_place(thread_id, body)
        if changes:
            definition = TaskDefinition(**{name: getattr(task, name) for name in TaskDefinition.model_fields} | changes)
            task = await asyncio.to_thread(tasks.replace, task_id, definition)
        if body.enabled is not None:
            task = await asyncio.to_thread(tasks.set_enabled, task_id, enabled=body.enabled)
        return task


@router.post("/threads/{thread_id}/scheduled-tasks/{task_id}/delete", status_code=204)
async def post_task_deletion(thread_id: str, task_id: uuid.UUID) -> None:
    tasks = await _tasks_of(thread_id)
    with http_errors(*TASK_REFUSALS):
        await asyncio.to_thread(tasks.delete, task_id)


@router.post("/claude-accounts", status_code=204)
def post_claude_account(body: Annotated[object, Body()] = None) -> None:
    """Add the subscription of `{login}`, a credential as in `auth.json`; Pi keeps the one it uses."""
    login = body.get("login") if isinstance(body, dict) else None
    refusals = ((AccountRefused, 409, None), (LoginsUnreadable, 503, None), (ProfileUnavailable, 502, None))
    with http_errors(*refusals):
        claude_accounts.add_login(get_postgres_pool(), login)


@router.post("/claude-relief")
async def post_claude_relief(response: Response) -> claude_accounts.Relief:
    """How a call goes on that reached the limit of Pi's Claude login. May hold an API key."""
    response.headers["Cache-Control"] = "no-store"
    if not is_production():  # no limit watch runs here (`start_background_jobs`), so waiting for its answer is in vain
        return claude_accounts.Relief()
    return await claude_accounts.relieve(get_postgres_pool())


class ClaudeCredit(BaseModel):
    is_available: bool


@router.get("/claude-relief")
def get_claude_credit() -> ClaudeCredit:
    """Whether a call that reached the limit would get an API key now."""
    return ClaudeCredit(is_available=claude_accounts.can_lend(get_postgres_pool()))


class ClaudeSpend(BaseModel):
    account: str
    key_saved_at: AwareDatetime
    usd: float = Field(ge=0)
    is_refused: bool = False
    """Anthropic refused the key: no credit left, or not a valid key."""


@router.post("/claude-spend", status_code=204)
def post_claude_spend(body: ClaudeSpend) -> None:
    """Record what a call on an API key cost."""
    pool = get_postgres_pool()
    if body.usd:
        claude_api_keys.record_spend(pool, body.account, body.usd)
    if body.is_refused:
        claude_api_keys.mark_exhausted(pool, body.account, body.key_saved_at)
