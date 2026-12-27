"""Client of the factory's `workspaces.*` actions (contract factory-workspaces): one typed function per action the backend uses.

- A workspace is a worktree on a branch of its own that the factory keeps up to its target branch, reviews and lands
- Consumes `lib.factory_client.factory_cli.factory_call`; provides the answers as models in the backend's snake_case. An answer of an
  unknown shape is an `UpstreamContractError`
- Errors: a refusal is a `FactoryCallError`, as `UnknownToFactory` or `FactoryBusy` where callers act on its code; no
  startable CLI is `FactoryPluginMissing`
- `get_workspace` starts a factory process only when its answer can have changed: the answer comes from the record file
  and two branch tips, so it holds while those stay as they were just before it was asked for
  - Of the record only its content counts, without `UNANSWERED_FIELDS`: the agent process that starts right behind a
    new thread rewrites it to announce its turns
  - The answer of `open_workspace` is remembered too. Its sources exist only afterwards, so it is kept only when the record
    and the tips read then still agree with it: a fresh workspace, not one gone on with that holds earlier work
  - A job under way is asked for every `JOB_CHECK_SECONDS` all the same: the call restarts one whose runner died silently
  - The answers are remembered per process
- After a landing the factory runs the full gates on the landed commit (`full_run`, contract workspace-full-run); a factory
  release without them answers no `fullRun`, read as None
- `gate_progress` reads how far the gates of a landing or full run are from the file the factory rewrites every second
  (contract gate-progress), without a factory process
- Knows no threads and no database: `lib.threads.thread_workspaces` ties a thread to its workspace
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lib.factory_client import factory_changes, factory_cli
from lib.factory_client.factory_cli import FactoryCallError
from lib.foundation.git import GitError, git_text
from lib.foundation.upstream import UpstreamContractError

WorkspaceState = Literal["open", "conflict", "landing", "reviewing", "landed", "released"]
ENDED_STATES: frozenset[WorkspaceState] = frozenset({"landed", "released"})
# The factory's job already runs: the state says so, whatever follow-up led to it.
WORKING_STATES: frozenset[WorkspaceState] = frozenset({"landing", "reviewing"})
# The factory refuses a sync while landing and after the end.
SYNCABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict", "reviewing"})
LANDABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict"})
# The landing failures an agent can fix in the worktree.
FIXABLE_REASONS = frozenset({"gates", "conflict"})
JOB_CHECK_SECONDS = 30.0
# Far above the worktrees a machine holds at once: only answers nobody asks for any more are dropped.
MAX_REMEMBERED_WORKSPACES = 256
# What a `WorkspaceView` takes over from the record file as it is; the rest it derives from git and locks.
RECORDED_FIELDS = ("id", "title", "repo", "branch", "target", "path", "state", "conflict", "lastLand", "review")
# What the factory records but leaves out of a `WorkspaceView`: a change of it alone changes no answer.
UNANSWERED_FIELDS = ("announcesTurns",)


class UnknownToFactory(FactoryCallError):
    """The factory knows no such repository, target branch or workspace: it answers `not_found` for all three."""


class NoWorktreeHere(FactoryCallError):
    """The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`."""


class FactoryBusy(FactoryCallError):
    """No free slot, or a session's turn still holds the workspace: not yet."""


class WorkspaceConflict(BaseModel):
    """The files that conflict with the workspace's target branch."""

    files: list[str]
    target: str


class RecordedConflict(WorkspaceConflict):
    """A conflict as the factory records it."""

    # The target commit it was found with: another one is another conflict, whatever its files.
    since: str | None = None
    # Those the factory told a running agent itself.
    told_files: list[str] = Field(default=[], validation_alias="toldFiles")


class WorkspaceLanding(BaseModel):
    """The outcome of the workspace's last landing: `reason` and `detail` say why one failed, `detail` of a successful one
    what stayed on the branch."""

    ok: bool
    commit: str | None
    reason: str | None
    detail: str | None

    @property
    def is_fixable(self) -> bool:
        """The landing failed on something the agent can fix in the worktree."""
        return self.reason in FIXABLE_REASONS


class WorkspaceReview(BaseModel):
    """The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it.

    """

    state: Literal["running", "done"]
    verdict: Literal["approve", "changes"] | None
    findings: list[str]
    has_brief: bool


class WorkspaceFixTask(BaseModel):
    """The factory task that repairs the target after a failed full run."""

    id: str
    title: str


class WorkspaceFullRun(BaseModel):
    """The full gates on the landed commit.

    - `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
    - `failing`: the failed gate's command or what broke
    - `proof`: the id of the factory's gate proof
    """

    state: Literal["running", "passed", "failed", "error"]
    failing: str | None
    fix_task: WorkspaceFixTask | None
    proof: str | None = None


class GateTests(BaseModel):
    """What the running gate did of its tests; `unit` is what it counts, `%` when it tells only a share."""

    done: int
    total: int
    unit: str


class GateProgress(BaseModel):
    """How far the gates of a landing or full run are.

    - `gates`: all of them as command lines, in the order they run; the first `finished` ones are done
    - `started_at`: when the next one started, None while it waits
    - `usual_ms`: how long each usually takes, None when unknown
    - `took_ms`: how long each finished one took, None when unknown
    - `status`: what the landing does while no gate runs
    """

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True, serialize_by_alias=False)

    gates: list[str]
    finished: int
    started_at: str | None = Field(validation_alias="startedAt")
    usual_ms: list[float | None] = Field(validation_alias="usualMs")
    took_ms: list[float | None] = Field(validation_alias="tookMs")
    tests: GateTests | None
    status: str | None


class WorkspaceBase(BaseModel):
    """A workspace's branch, folder (None once released) and state; its conflict is left to the models built on it."""

    id: str
    title: str
    repo: str
    branch: str
    target: str
    path: str | None
    state: WorkspaceState
    behind: int
    # None for a workspace an older factory release opened.
    start_commit: str | None = None
    last_land: WorkspaceLanding | None
    review: WorkspaceReview | None
    full_run: WorkspaceFullRun | None = None


class Workspace(WorkspaceBase):
    """A workspace as the factory reports it."""

    conflict: RecordedConflict | None


class WorkspaceTargets(BaseModel):
    """The branches a workspace can fork from and land on; `current` is the checkout's own, preselected.

    `no_worktree` says why a session gets none: no committed `factory.yaml`, or one with `worktree: false`.
    """

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True, serialize_by_alias=False)

    current: str | None
    branches: list[str]
    no_worktree: Literal["unconfigured", "off"] | None = Field(default=None, validation_alias="noWorktree")


async def list_targets(repo: Path) -> WorkspaceTargets:
    """The branches a workspace of the repository *repo* lies in can start from."""
    targets = await _call("workspaces.targets", {"repo": str(repo)})
    try:
        return WorkspaceTargets.model_validate(targets)
    except ValidationError as exc:
        raise UpstreamContractError(f"The factory answered targets of an unknown shape: {exc}") from exc


async def open_workspace(
    repo: Path, title: str, owner: str, target: str | None = None, earlier_id: str | None = None
) -> Workspace:
    """Open a workspace on the branch *target*, else the default branch; it goes on with the ended one *earlier_id*."""
    params = {"repo": str(repo), "title": title, "owner": owner}
    params |= {"target": target} if target else {}
    params |= {"from": earlier_id} if earlier_id else {}
    asked_at = time.monotonic()
    view = await _call("workspaces.open", params)
    workspace = _workspace(view)
    sources = await asyncio.to_thread(_answer_sources, workspace.id)
    if sources is not None and _is_still_answered_by(sources, view):
        _remember(_RememberedWorkspace(workspace, sources, asked_at))
    return workspace


async def list_workspaces() -> list[Workspace]:
    """Every workspace that holds a worktree; landed and released ones are left out."""
    answer = await _call("workspaces.list", {})
    try:
        return [_workspace(view) for view in answer["workspaces"]]
    except (KeyError, TypeError) as exc:
        raise UpstreamContractError(f"The factory answered a workspace list of an unknown shape: {exc!r}") from exc


async def sync_workspace(workspace_id: str) -> RecordedConflict | None:
    """Merge the target into the worktree; the conflict that left."""
    sync = await _call("workspaces.sync", {"id": workspace_id})
    try:
        return _recorded_conflict(sync.get("conflict"))
    except (AttributeError, ValidationError) as exc:
        raise UpstreamContractError(f"The factory answered a sync of an unknown shape: {exc}") from exc


async def start_review(workspace_id: str, brief: str) -> Workspace:
    """Have the factory's reviewer judge the workspace, told the agent's *brief*.

    The answer is not `reviewing` when no review started because the last approval still holds.
    """
    return _workspace(await _call("workspaces.review", {"id": workspace_id, "brief": brief}))


async def store_changelog(workspace_id: str, *, text: str | None = None, author_thread_id: str | None = None) -> None:
    """Store the coming landing's changelog entry, or the engine thread the factory asks for the wording still missing."""
    wording = {"text": text, "thread": author_thread_id}
    given_wording = {name: value for name, value in wording.items() if value is not None}
    await _call("workspaces.changelog", {"id": workspace_id} | given_wording)


async def land_workspace(workspace_id: str, *, skips_gates: bool) -> Workspace:
    """Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree."""
    params = {"id": workspace_id} | ({"skipGates": True} if skips_gates else {})
    return _workspace(await _call("workspaces.land", params))


async def rename_workspace(workspace_id: str, branch: str) -> Workspace:
    """Rename the workspace's branch."""
    return _workspace(await _call("workspaces.rename", {"id": workspace_id, "branch": branch}))


async def release_workspace(workspace_id: str) -> Workspace:
    """End the workspace and give its folder back; its work stays on its branch."""
    return _workspace(await _call("workspaces.release", {"id": workspace_id}))


async def report_moved_target(repo: str, target: str) -> None:
    """Have every worktree of *repo* that lands on *target* brought up to it: the factory sees only its own landings."""
    await _call("workspaces.targetMoved", {"repo": repo, "target": target})


def commit_message_command(workspace_id: str) -> str:
    """The shell command with which an agent stores the message its landing commits."""
    return f'factory workspaces.commitMessage \'{{"id": "{workspace_id}", "message": "<title>\\n\\n<body>"}}\''


@dataclass(frozen=True)
class _AnswerSources:
    """What the factory answers a workspace from: its record, without `UNANSWERED_FIELDS`, and its two branch tips."""

    record: dict[str, Any]
    branch_tips: str


@dataclass(frozen=True)
class _RememberedWorkspace:
    workspace: Workspace
    sources: _AnswerSources
    asked_at: float  # on the monotonic clock

    def holds(self, sources: _AnswerSources) -> bool:
        """Whether the factory would answer the same from *sources* and has no job to look after."""
        full_run = self.workspace.full_run
        is_full_run_underway = full_run is not None and full_run.state == "running"
        is_job_underway = self.workspace.state in WORKING_STATES or is_full_run_underway
        is_check_due = is_job_underway and time.monotonic() - self.asked_at >= JOB_CHECK_SECONDS
        return self.sources == sources and not is_check_due


_remembered_workspaces: dict[str, _RememberedWorkspace] = {}  # by id, the last used one at the end


async def get_workspace(workspace_id: str) -> Workspace:
    """The workspace as it is now, from the last answer while that holds; not to be changed."""
    # Read before the call: a change during it makes the next read ask again.
    sources = await asyncio.to_thread(_answer_sources, workspace_id)
    remembered = _remembered_workspaces.pop(workspace_id, None)
    if sources is None or remembered is None or not remembered.holds(sources):
        asked_at = time.monotonic()
        workspace = _workspace(await _call("workspaces.get", {"id": workspace_id}))
        if sources is None:
            return workspace
        remembered = _RememberedWorkspace(workspace, sources, asked_at)
    _remember(remembered)
    return remembered.workspace


def gate_progress(workspace: WorkspaceBase) -> GateProgress | None:
    """How far the gates of *workspace*'s landing or full run are; None while neither runs or nothing is known."""
    full_run = workspace.full_run
    if workspace.state == "landing":
        run_id: str | None = workspace.id
    elif full_run is not None and full_run.state == "running":
        run_id = full_run.proof
    else:
        run_id = None
    if run_id is None:
        return None
    file = factory_changes.factory_home() / "gate-progress" / f"{run_id}.json"
    try:
        return GateProgress.model_validate_json(file.read_bytes())
    except (OSError, ValidationError):  # not written yet, or by a factory of another release
        return None


def _remember(remembered: _RememberedWorkspace) -> None:
    """Keep the answer as the last used one and drop the longest unused one above the limit."""
    workspace_id = remembered.workspace.id
    _remembered_workspaces.pop(workspace_id, None)  # stored by a call at the same time
    _remembered_workspaces[workspace_id] = remembered
    if len(_remembered_workspaces) > MAX_REMEMBERED_WORKSPACES:
        del _remembered_workspaces[next(iter(_remembered_workspaces))]


def _answer_sources(workspace_id: str) -> _AnswerSources | None:
    """None when they cannot be read, e.g. without a record file: the factory is asked then."""
    record_file = factory_changes.factory_home() / "workspaces" / f"{workspace_id}.json"
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
        refs = [f"refs/heads/{record[name]}" for name in ("branch", "target")]
        # A deleted branch is left out of the output, which is a change too.
        branch_tips = git_text(Path(record["repo"]), "for-each-ref", "--format=%(refname) %(objectname)", *refs)
    except (OSError, ValueError, KeyError, GitError):
        return None
    answered_record = {name: value for name, value in record.items() if name not in UNANSWERED_FIELDS}
    return _AnswerSources(answered_record, branch_tips)


def _is_still_answered_by(sources: _AnswerSources, view: dict[str, Any]) -> bool:
    """Whether *sources*, read after the factory answered *view*, would still give that answer."""
    is_record_unchanged = all(sources.record.get(field) == view[field] for field in RECORDED_FIELDS)
    # Where the answer is not behind and both tips are its base, git still says what it said.
    tips_at_base = {f"refs/heads/{view[name]} {view['base']}" for name in ("branch", "target")}
    is_position_unchanged = view["behind"] == 0 and set(sources.branch_tips.splitlines()) == tips_at_base
    return is_record_unchanged and is_position_unchanged


async def _call(action: str, params: dict[str, Any]) -> Any:  # noqa: ANN401 - the core's JSON
    try:
        return await factory_cli.factory_call(action, params)
    except FactoryCallError as exc:
        match exc.code:
            case "not_found":
                raise UnknownToFactory(exc.code, exc.message, exc.detail) from exc
            case "busy":
                raise FactoryBusy(exc.code, exc.message, exc.detail) from exc
            case "refused" if exc.detail and "noWorktree" in exc.detail:
                raise NoWorktreeHere(exc.code, exc.message, exc.detail) from exc
        raise


def _workspace(view: dict[str, Any]) -> Workspace:
    """The factory's camelCase `WorkspaceView` as the backend's model."""
    try:
        last_land = view["lastLand"]
        review = view["review"]
        full_run = view.get("fullRun")
        return Workspace(
            id=view["id"],
            title=view["title"],
            repo=view["repo"],
            branch=view["branch"],
            target=view["target"],
            path=view["path"],
            state=view["state"],
            behind=view["behind"],
            start_commit=view.get("startCommit"),
            conflict=_recorded_conflict(view["conflict"]),
            last_land=None if last_land is None else WorkspaceLanding(
                ok=last_land["ok"],
                commit=last_land.get("commit"),
                reason=last_land.get("reason"),
                detail=last_land.get("detail"),
            ),
            review=None if review is None else WorkspaceReview(
                state=review["state"],
                verdict=review.get("verdict"),
                findings=review.get("findings", []),
                has_brief=review.get("brief") is not None,
            ),
            full_run=None if full_run is None else WorkspaceFullRun(
                state=full_run["state"],
                failing=full_run["failing"],
                fix_task=full_run["fixTask"],
                proof=full_run.get("proof"),
            ),
        )
    except (KeyError, TypeError, ValidationError) as exc:
        raise UpstreamContractError(f"The factory answered a workspace of an unknown shape: {exc}") from exc


def _recorded_conflict(conflict: dict[str, Any] | None) -> RecordedConflict | None:
    return None if conflict is None else RecordedConflict.model_validate(conflict)
