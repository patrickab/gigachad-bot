"""Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.

- A thread's workspace is the factory's `WorkspaceView` (contract factory-workspaces) in the backend's snake_case,
  reduced to what the UI shows; the factory is reached only through `lib.factory_cli.factory_call`, the preview only
  through `lib.workspace_preview`
- The only writer of `thread_workspaces`: one row per bound thread. Forks and side questions get a row naming the
  same workspace; only the opener's row (`is_opener`) releases it
- Once-only across the production workers, both settled in the database, which picks one winner:
  - the end notice: setting `ended_state` from NULL wins the thread's transcript notice and the preview's `forget`;
    a failure in either resets the claim, so a later read retries. It also ends the workspace's follow-up, or turns
    it into the one that wakes the agent after the landing
  - the conflict message: adding a file to `told_conflict` under the row's lock wins telling it, fewer files tell
    nothing; a sync without conflict, or a workspace that needs no sync, clears it, so a resolved conflict that recurs is
    told again; a send the engine refuses untells it
- A follow-up (contract workspace-follow-ups) is what the backend still does by itself after a review or merge was asked
  for: at most one per workspace (a unique index), on the row of the thread that asked. This module stores it and moves
  its step by a conditional UPDATE that one caller wins; `lib.workspace_follow_ups` decides and runs the steps
  - `follow_up_lock` tells a step at work from one whose worker died: whoever is in a claimed step holds it. In step
    `answering` that is the thread's continuation lock instead. All locks a process holds share one pooled connection,
    taken off the event loop, however many steps are at work
  - `start_review` stores one to hand the review's result to the agent. Once a review approved, the merge follows by
    itself (`merge_after_review`), with the gates
  - `merge_now` (the agent's tool) and `land` (a click) merge without review and gates
  - No landing starts while any session bound to the worktree works (contract central-worktree-rule: opener, forks and side
    questions; a session waiting for an answer works too), for it deletes their folder. It stays pending in `waiting` instead.
    A reading session does not work there
  - `try_landing` checks the sessions, claims the step and calls the factory under one hold of the folder's lock. Whatever
    starts a turn in the folder for the user takes that lock too (`folder_for_turn`) and starts none there once a merge is
    under way: either the turn comes first and the merge waits, or the merge does. The factory's own check answers `busy`,
    which means not yet
  - The agent's notes for after the merge (`start_review`'s *after_merge*) go along. `_claim_end` turns the landed merge's
    follow-up into a `continue` one, which wakes the agent: to go on in a fresh worktree if it asked for one, else to report.
    It outlives the move to the fresh workspace, a message of the user takes its place (`drop_planned_turn`)
- A session is in its worktree or reading (contract reading-session): in the repository's main checkout, which it cannot
  change. The engine holds that fact (`ThreadSummary.is_read_only`), nothing here stores it
  - `place_for_turn` decides where the turn of a message, a command or a wake runs and moves the idle session there. It
    holds the thread's continuation lock until the turn started, so no other send or read moves the session meanwhile.
    Taking a queued message back holds it too (`kept_in_place`). The lock is not re-entrant: a read of the ended
    workspace under it (`_return_to_repository`) skips its own move
  - Reading: while the merge starts or runs and after the landing. A reading turn neither pauses nor delays the merge
  - `worktree_for_agent` is the same for work the backend gives the agent by itself: never waits, never reads
  - Locks are taken in the order continuation, folder; whoever holds the folder's first only tries the other
- A worktree request (`request_worktree`) is the change a reading agent asked a worktree for. It has a column of its own, so
  that it can wait beside the merge's follow-up. `lib.workspace_follow_ups` wakes the agent with it, or the next message
  that goes into a worktree takes it along
- The agent may start `MAX_REVIEWS` reviews (`review_rounds`) before the user has a say again: a click, a held merge or a
  message after the last one counts from zero
- A message only pauses a merge that did not start yet (`pause_merge`, step `answering`): it waits for the turn the message
  starts (`resume_merge`). The agent, told so with each message, holds it when the user objects (`hold_merge`). Whoever
  pauses a merge holds the continuation lock until it is resumed: a merge in `answering` without the lock is one whose
  worker died, which `lib.workspace_follow_ups` ends with a notice
- `MergeUnderway` refuses only what would run in the folder of a starting or running merge, which the landing deletes: a
  message to a turn still at work there, or a Review click
- Deleting or archiving the opener releases the worktree (`release_opened`): refused while another bound session works
  (`SessionsAtWork`), the opener's own turn is interrupted first
- The context file (deviation `contextFiles`) lives under `$XDG_STATE_HOME/gigachad-bot/thread-workspaces/`, outside
  the worktree, one per workspace; forks share it through their copied config record. It is removed only once the
  workspace ended (or never got a thread): the engine reads it at every turn of an open workspace's threads
- A thread whose workspace ended goes on in a fresh one: after a release with its next message, after a landing once its
  agent asked for it. That moves the engine's session into the new folder and makes the thread its opener. A target branch
  deleted since is replaced by the repository's default branch, which the user is told. A fork of a landed thread gets one
  of its own. The binding changes last, so a failure in between leaves the ended one and the next try starts over
  - The agent must learn that its old worktree is gone, for its history is full of paths into it: `continuation_untold`
    is set with the new binding and cleared once a message saying so was sent, so a refused send does not lose the note
  - After a release the fresh one works on the released one's branch, which holds all its work. One the factory no longer
    knows refuses: nothing tells what its branch held
- `park` releases a workspace nobody uses, so that its slot serves other work; `lib.workspace_follow_ups` decides when
- After a landing the factory runs the full gates on the landed commit (`full_run`, contract workspace-full-run); a factory
  release without them answers no `fullRun`, read as None
- Reading a workspace starts a factory process only when its answer can have changed (`factory_view`): the answer comes from
  the record file and two branch tips, so it holds while those stay as they were just before it was asked for
  - A job under way is asked for every `JOB_CHECK_SECONDS` all the same: the call restarts one whose runner died silently
- A bound workspace the factory no longer knows (`workspaces.get` answers `not_found`) counts as released, described
  by what the row kept from its opening
- A factory refusal escapes as `lib.factory_cli.FactoryCallError`, except `not_found` on open (no registered
  repository), which answers None; callers check thread ownership themselves
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
import json
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from psycopg import OperationalError
from psycopg.errors import UniqueViolation
from psycopg.sql import SQL, Identifier
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ValidationError

from config import state_dir
from lib import engine, factory_changes, factory_cli, thread_owners, workspace_preview
from lib.git import GitError, git_text
from lib.thread_configs import ThreadConfigs
from lib.thread_ui_parts import ThreadUiParts, UiPart
from lib.upstream import UpstreamContractError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from psycopg import Connection
    from psycopg_pool import ConnectionPool
    from pydantic import JsonValue

    from lib.thread_configs import Deviations
    from lib.workspace_preview import WorkspacePreview

log = logging.getLogger(__name__)

WorkspaceState = Literal["open", "conflict", "landing", "reviewing", "landed", "released"]
ENDED_STATES: frozenset[WorkspaceState] = frozenset({"landed", "released"})
# The factory's job already runs: the state says so, whatever follow-up led to it.
WORKING_STATES: frozenset[WorkspaceState] = frozenset({"landing", "reviewing"})
# The factory refuses a sync while landing and after the end.
SYNCABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict", "reviewing"})
LANDABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict"})
UNREGISTERED_REPOSITORY = "not_found"
UNKNOWN_WORKSPACE = "not_found"
NOTICE_TOOL = "workspace"
JOB_CHECK_SECONDS = 30.0
# Far above the worktrees a machine holds at once: only answers nobody asks for any more are dropped.
MAX_REMEMBERED_VIEWS = 256

# The landing failures the thread's agent is asked to fix.
FIXABLE_REASONS = frozenset({"gates", "conflict"})
MAX_FIX_ATTEMPTS = 2
# Review, fix, review, fix, review: then the user decides.
MAX_REVIEWS = 3
REVIEW_REQUEST = (
    "The user clicked Review, fix & merge. Commit open work, then call the `review_fix_merge` tool with a brief of what the "
    "user wanted and which choices were deliberate."
)

# review: `starting` -> `reviewing` (until it ends) -> `telling` (its result is being handed to the agent)
# fix: `waiting` (for the asking thread's turn, if any, and until every session of the worktree is idle) -> `starting` (the
#   landing; back to `waiting` when the factory is busy) -> `landing` (until it ends) -> `asking` -> `waiting` again
# continue: `landed` (opening the fresh workspace, may be repeated) -> `telling` (the agent is being woken)
FollowUpStep = Literal["starting", "reviewing", "telling", "landing", "asking", "waiting", "answering", "landed"]
_LOCK_PREFIX = "workspace_follow_ups."
# Told apart from the thread's follow-up, whose lock takes the bare thread id.
_CONTINUATION_LOCK_SUFFIX = ".continuation"
_FOLDER_LOCK_PREFIX = "folder."
# What starts the turn a place is asked for: the user's message or harness command, or the backend waking the agent
# for work in a worktree or for its report after a landing.
TurnStarter = Literal["message", "command", "work", "report"]
# Where a turn the backend wakes the agent for is stored: planned after a landing, or asked for by a reading agent.
WakeColumn = Literal["follow_up", "worktree_request"]
# How long a message waits while the thread moves back to the repository or into a fresh workspace.
CONTINUATION_WAIT_SECONDS = 10.0
_CONTINUATION_RETRY_SECONDS = 0.1
# How long a delete or archive waits for the interrupted turn's end and for the factory to see it.
TURN_END_WAIT_SECONDS = 10.0
_TURN_END_RETRY_SECONDS = 0.3
# No free slot, or a session's turn still holds the workspace: not yet.
FACTORY_BUSY = "busy"


class NoThreadWorkspace(Exception):
    """The thread works in no workspace."""


class WorkspaceEnded(Exception):
    """The thread's workspace ended and no turn or `!` command can start now; the message says why."""


class MergeUnderway(WorkspaceEnded):
    """The workspace's merge starts or runs: a turn started now would lose its folder."""

    def __init__(self) -> None:
        super().__init__("The merge is under way. Send your message again once it has ended.")


class SessionBusy(WorkspaceEnded):
    """The session moves or its running turn is in the way: the same works in a moment."""


class NotReading(Exception):
    """The agent asked for a worktree though it can change files where it is."""

    def __init__(self) -> None:
        super().__init__(
            "This session is not read-only: it already works in its worktree. Make the change there now, no other worktree opens."
        )


class WorkspaceParked(WorkspaceEnded):
    """The workspace was given back since the caller read it."""

    def __init__(self) -> None:
        super().__init__("This session's workspace was just parked. Send a message to go on with its work.")


class WorkspaceBusy(Exception):
    """The workspace's state allows no review or merge now; the message names the state."""

    def __init__(self, workspace: ThreadWorkspace) -> None:
        super().__init__(f"The workspace is in state `{workspace.state}`, so this cannot start now.")


class SessionsAtWork(Exception):
    """Sessions work in the worktree that was to be released; the message names them."""

    def __init__(self, sessions: list[WorkingSession]) -> None:
        names = ", ".join(session.display_name for session in sessions)
        super().__init__(f"This session's worktree is still in use by {names}. Stop that work or wait for its end, then try again.")


class ReviewLimitReached(Exception):
    """The agent had its `MAX_REVIEWS` reviews since the user last had a say."""

    def __init__(self) -> None:
        super().__init__(
            f"This was reviewed {MAX_REVIEWS} times since the user last had a say. Report the open findings and let the user decide."
        )


class NoMergePending(Exception):
    """No merge is to follow by itself, or it started already."""

    def __init__(self) -> None:
        super().__init__("No merge is pending that could be held.")


class NoHeldMerge(Exception):
    """No review runs whose merge is on hold."""

    def __init__(self) -> None:
        super().__init__(
            "No review is running with its merge on hold. Call `review_fix_merge`: while neither the work nor its target "
            "changed since an approval, it merges without another review."
        )


class FollowUpPending(Exception):
    """The workspace has a pending follow-up: no review or landing starts until it is done."""

    def __init__(self) -> None:
        super().__init__("This workspace is still busy with the last review or merge. Wait until that has finished.")


class WorkspaceConflict(BaseModel):
    """The files that conflict with the workspace's target branch."""

    files: list[str]
    target: str


class _RecordedConflict(WorkspaceConflict):
    """A conflict as the factory records it and `told_conflict` keeps it."""

    # The target commit it was found with: another one is another conflict, whatever its files.
    since: str | None = None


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
    """The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it."""

    state: Literal["running", "done"]
    verdict: Literal["approve", "changes"] | None
    findings: list[str]
    has_brief: bool


class WorkingSession(BaseModel):
    """A session bound to the workspace that runs a turn, or waits in one for an answer."""

    thread_id: str
    title: str | None
    is_side_question: bool

    @property
    def display_name(self) -> str:
        kind = "side question" if self.is_side_question else "session"
        return f"the {kind} \"{self.title}\"" if self.title else f"an untitled {kind}"


class FollowUp(BaseModel):
    """What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing.

    - `attempt`: 1 or 2 for a fix
    - `waits_for`: the bound sessions that work now, the asking and the reading one included. Filled by
      `with_working_sessions` for the UI only
    """

    kind: Literal["merge", "fix"]
    attempt: int | None
    waits_for: list[WorkingSession]


class PendingFollowUp(BaseModel):
    """A follow-up as stored: how far it got and the engine turn of the asking thread it waits for.

    - `turn`: None when it waits for no turn of that thread, as after a click on an idle one
    - `review`: `attempt` is its number since the user last had a say
    - `fix`: stored from the start of the merge on; `attempt` is None until a landing failed
    - `skips_gates`: its landings run no gates, the ones after a fix included
    - `is_merge_called_off`: the agent held the merge during the review, so none follows it by itself
    - `continue`: `attempt` counts the failed tries to wake the agent
    - `after_merge`: the agent's notes for the turn after the landing, empty when it left none; None: it is not woken
    - `new_worktree`: that turn goes on with the notes in a fresh worktree, instead of reporting from the main checkout
    """

    kind: Literal["review", "fix", "continue"]
    attempt: int | None
    step: FollowUpStep
    turn: str | None = None
    skips_gates: bool = False
    is_merge_called_off: bool = False
    after_merge: str | None = None
    new_worktree: bool = False

    @property
    def is_scheduled_merge(self) -> bool:
        """The first landing was not started yet; `starting` counts too, as a busy factory puts it back to `waiting`."""
        return self.kind == "fix" and self.step in ("waiting", "answering", "starting") and self.attempt is None

    @property
    def next_attempt(self) -> int | None:
        """The attempt a failed landing leads to; None once all are used up."""
        attempt = (self.attempt or 0) + 1
        return attempt if attempt <= MAX_FIX_ATTEMPTS else None


class WorktreeRequest(BaseModel):
    """The change a reading agent asked a worktree for; `attempt` counts the failed tries to wake it there."""

    task: str
    step: Literal["waiting", "telling"] = "waiting"
    attempt: int | None = None


class WorkspaceFixTask(BaseModel):
    """The factory task that repairs the target after a failed full run."""

    id: str
    title: str


class WorkspaceFullRun(BaseModel):
    """The full gates on the landed commit.

    - `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
    - `failing`: the failed gate's command or what broke
    """

    state: Literal["running", "passed", "failed", "error"]
    failing: str | None
    fix_task: WorkspaceFixTask | None


class ThreadWorkspace(BaseModel):
    """A thread's factory workspace: its branch, its folder (None once released) and its state."""

    id: str
    title: str
    repo: str
    branch: str
    target: str
    path: str | None
    state: WorkspaceState
    behind: int
    conflict: WorkspaceConflict | None
    last_land: WorkspaceLanding | None
    review: WorkspaceReview | None
    follow_up: FollowUp | None
    full_run: WorkspaceFullRun | None = None

    @property
    def is_ended(self) -> bool:
        """The workspace landed or was released: no turn starts in it and it has no preview."""
        return self.state in ENDED_STATES


@dataclass(frozen=True)
class TurnPlace:
    """Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout.

    - `is_running`: the thread already runs a turn there, which takes in what is sent
    - `is_merging`: the merge starts or runs
    - `is_moved_back`: the session was reading until now
    - `request`: the agent's worktree request this turn carries out
    """

    workspace: ThreadWorkspace
    is_reading: bool = False
    is_running: bool = False
    is_merging: bool = False
    is_moved_back: bool = False
    request: WorktreeRequest | None = None


@dataclass(frozen=True)
class ShellPlace:
    """The folder a `!` command runs in."""

    folder: Path
    is_read_only: bool


class WorkspaceTargets(BaseModel):
    """The branches a workspace can fork from and land on; `current` is the checkout's own, preselected."""

    current: str | None
    branches: list[str]


@dataclass(frozen=True)
class OpenedWorkspace:
    """A workspace opened for a thread about to start, with the context file that tells its agent so."""

    workspace: ThreadWorkspace
    folder: Path
    context_file: Path

    def with_context_file(self, deviations: Deviations) -> Deviations:
        """*deviations* plus the context file, after the context files they already add."""
        context_files = [*(deviations.context_files or []), str(self.context_file)]
        return deviations.model_copy(update={"context_files": context_files})


@dataclass(frozen=True)
class _Binding:
    workspace_id: str
    is_opener: bool
    title: str
    repo: str
    branch: str
    target: str

    def as_released(self) -> ThreadWorkspace:
        """The workspace as a released one, for a workspace the factory no longer knows."""
        return ThreadWorkspace(
            id=self.workspace_id,
            title=self.title,
            repo=self.repo,
            branch=self.branch,
            target=self.target,
            path=None,
            state="released",
            behind=0,
            conflict=None,
            last_land=None,
            review=None,
            follow_up=None,
        )


async def workspace_targets(cwd: Path) -> WorkspaceTargets | None:
    """The branches a new thread in *cwd* can start from; None when it lies in no repository registered with the factory."""
    try:
        return WorkspaceTargets.model_validate(await factory_cli.factory_call("workspaces.targets", {"repo": str(cwd)}))
    except factory_cli.FactoryCallError as exc:
        if exc.code == UNREGISTERED_REPOSITORY:
            return None
        raise


async def open_workspace(
    cwd: Path, title: str, owner: str, target: str | None = None, released_id: str | None = None
) -> OpenedWorkspace | None:
    """Open a workspace for a new thread in *cwd*, prepare its preview (it runs nothing yet) and write its context file.

    It forks from and lands on the branch *target*, the repository's default branch without one. With *released_id* it goes
    on with that released workspace, on its branch.

    None when *cwd* lies in no repository registered with the factory. A failure after the open releases the workspace.
    """
    params = {"repo": str(cwd), "title": title, "owner": owner}
    params |= {"target": target} if target else {}
    params |= {"from": released_id} if released_id else {}
    try:
        view = await factory_cli.factory_call("workspaces.open", params)
    except factory_cli.FactoryCallError as exc:
        if exc.code == UNREGISTERED_REPOSITORY and target is None and released_id is None:
            return None
        raise
    workspace = _thread_workspace(view)
    try:
        if workspace.path is None:
            raise UpstreamContractError(f"The factory opened workspace {workspace.id} without a folder")
        folder = Path(workspace.path)
        preview = await asyncio.to_thread(workspace_preview.prepare, workspace.id, Path(workspace.repo), folder)
        context_file = await asyncio.to_thread(_write_context_file, workspace, preview)
    except BaseException:
        await release_unbound(workspace.id)
        raise
    return OpenedWorkspace(workspace=workspace, folder=folder, context_file=context_file)


async def release_unbound(workspace_id: str) -> None:
    """Release a workspace no thread is bound to, forget its preview and drop its context file.

    A failure is logged: the caller's error, which made the thread not start, is the one that escapes.
    """
    try:
        await factory_cli.factory_call("workspaces.release", {"id": workspace_id})
        await asyncio.to_thread(workspace_preview.forget, workspace_id)
        _context_file_of(workspace_id).unlink(missing_ok=True)
    except Exception:
        log.exception("Releasing workspace %s of a thread that did not start failed", workspace_id)


async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None:
    """Bind the thread the workspace was opened for; it alone releases it."""
    await asyncio.to_thread(_insert_binding, pool, thread_id, opened.workspace)


async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None:
    """Bind a fork or side question to its parent's workspace; nothing when the parent has none."""
    await asyncio.to_thread(_copy_binding, pool, thread_id, parent_thread_id)


@dataclass(frozen=True)
class _ViewSources:
    """What the factory answers a workspace from: the identity of its record file and the tips of its branch and target."""

    record_inode: int
    record_mtime_ns: int
    record_size: int
    branch_tips: str


@dataclass(frozen=True)
class _RememberedView:
    view: dict[str, Any]
    sources: _ViewSources
    asked_at: float  # on the monotonic clock

    def holds(self, sources: _ViewSources) -> bool:
        """Whether the factory would answer the same from *sources* and has no job to look after."""
        full_run = self.view.get("fullRun")
        is_full_run_underway = full_run is not None and full_run["state"] == "running"
        is_job_underway = self.view["state"] in WORKING_STATES or is_full_run_underway
        is_check_due = is_job_underway and time.monotonic() - self.asked_at >= JOB_CHECK_SECONDS
        return self.sources == sources and not is_check_due


_remembered_views: dict[str, _RememberedView] = {}  # by workspace, the last used one at the end


async def factory_view(workspace_id: str) -> dict[str, Any]:
    """The factory's `WorkspaceView` as it is now, from the last answer while that holds; not to be changed."""
    # Read before the call: a change during it makes the next read ask again.
    sources = await asyncio.to_thread(_view_sources, workspace_id)
    remembered = _remembered_views.pop(workspace_id, None)
    if sources is None or remembered is None or not remembered.holds(sources):
        asked_at = time.monotonic()
        view = await factory_cli.factory_call("workspaces.get", {"id": workspace_id})
        if sources is None:
            return view
        remembered = _RememberedView(view, sources, asked_at)
        _remembered_views.pop(workspace_id, None)  # stored by a call at the same time
    _remembered_views[workspace_id] = remembered
    if len(_remembered_views) > MAX_REMEMBERED_VIEWS:
        del _remembered_views[next(iter(_remembered_views))]
    return remembered.view


def _view_sources(workspace_id: str) -> _ViewSources | None:
    """None when they cannot be read, e.g. without a record file: the factory is asked then."""
    record_file = factory_changes.factory_home() / "workspaces" / f"{workspace_id}.json"
    try:
        identity = record_file.stat()
        record = json.loads(record_file.read_text(encoding="utf-8"))
        refs = [f"refs/heads/{record[name]}" for name in ("branch", "target")]
        # A deleted branch is left out of the output, which is a change too.
        branch_tips = git_text(Path(record["repo"]), "for-each-ref", "--format=%(refname) %(objectname)", *refs)
    except (OSError, ValueError, KeyError, GitError):
        return None
    return _ViewSources(identity.st_ino, identity.st_mtime_ns, identity.st_size, branch_tips)


async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """The thread's workspace as the factory reports it now, reconciled; None when the thread has none."""
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None:
        return None
    try:
        view = await factory_view(binding.workspace_id)
    except factory_cli.FactoryCallError as exc:
        if exc.code != UNKNOWN_WORKSPACE:
            raise
        return await _reconciled(pool, thread_id, binding.as_released())
    return await _reconciled(pool, thread_id, _thread_workspace(view))


async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released."""
    workspace = await workspace_of(pool, thread_id)
    if workspace is None or not workspace.is_ended:
        return workspace
    raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")


@asynccontextmanager
async def place_for_turn(pool: ConnectionPool, thread_id: str, starter: TurnStarter) -> AsyncIterator[TurnPlace | None]:
    """Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace.

    - A message takes the place of the turn planned after a landing, also when it is refused: the user may object to that work
    - Work wants a worktree, so a landed workspace is replaced by a fresh one, as a released one always is
    - `WorkspaceEnded` when the turn cannot start now; the message says why
    """
    if await asyncio.to_thread(_binding_of, pool, thread_id) is None:
        yield None
        return
    if starter == "message":
        await drop_planned_turn(pool, thread_id)
    async with _awaited_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}") as is_locked, AsyncExitStack() as held_folder:
        if not is_locked:
            raise SessionBusy("This session is being moved to another folder. Send again in a moment.")
        while not (place := await _place_now(pool, thread_id, starter)).is_reading:
            try:
                await held_folder.enter_async_context(folder_for_turn(pool, thread_id, place.workspace.id))
            except (WorkspaceParked, MergeUnderway):  # since the read: look again where the turn belongs now
                continue
            thread = await engine.get_thread(thread_id)
            place = replace(place, is_moved_back=await _return_to_worktree(pool, thread, place.workspace))
            break
        yield place


async def _place_now(pool: ConnectionPool, thread_id: str, starter: TurnStarter) -> TurnPlace:
    """Where the turn belongs as things are now; an idle session is moved to read or into a fresh workspace."""
    workspace = await workspace_of(pool, thread_id)
    if workspace is None:
        raise WorkspaceEnded("This session was removed.")
    if starter == "message":  # again: this read may have been the first to notice the landing
        await drop_planned_turn(pool, thread_id)
    if starter == "command" and workspace.state == "released":
        raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")
    thread = await engine.get_thread(thread_id)
    is_merging = await _is_merging(pool, workspace)
    if thread.status not in engine.TURN_STARTING_STATUSES:
        return _place_of_running_turn(thread, workspace, is_merging=is_merging)
    request = await asyncio.to_thread(_worktree_request_of, pool, thread_id) if starter == "message" else None
    needs_worktree = starter == "work" or request is not None
    if is_merging or (workspace.state == "landed" and not needs_worktree):
        await _read_main_checkout(pool, thread, workspace)
        return TurnPlace(workspace, is_reading=True, is_merging=is_merging)
    if workspace.is_ended:
        workspace = await _continue_in_fresh_workspace(pool, thread_id, workspace)
    return TurnPlace(workspace, request=request)


def _place_of_running_turn(thread: engine.ThreadSummary, workspace: ThreadWorkspace, *, is_merging: bool) -> TurnPlace:
    """The running turn takes in what is sent, unless it works in a folder that is gone or about to be."""
    if not thread.is_read_only and workspace.is_ended:
        raise SessionBusy(f"{_end_reason(workspace)} Send again once the running turn has ended.")
    if not thread.is_read_only and is_merging:
        raise MergeUnderway
    return TurnPlace(workspace, is_reading=thread.is_read_only, is_running=True, is_merging=is_merging)


@asynccontextmanager
async def worktree_for_agent(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> AsyncIterator[TurnPlace | None]:
    """Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading.

    None while that has to wait: for a running reading turn, or as the session is being moved.
    """
    async with continuation_lock(pool, thread_id) as is_locked:
        yield await _place_for_agent(pool, thread_id, workspace) if is_locked else None


async def _place_for_agent(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> TurnPlace | None:
    try:
        thread = await engine.get_thread(thread_id)
    except engine.ThreadNotFound:  # giving its agent the work fails with that reason
        return TurnPlace(workspace)
    is_running = thread.status not in engine.TURN_STARTING_STATUSES
    if is_running and thread.is_read_only:
        return None
    return TurnPlace(workspace, is_running=is_running, is_moved_back=await _return_to_worktree(pool, thread, workspace))


async def shell_place(pool: ConnectionPool, thread_id: str) -> ShellPlace:
    """Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release."""
    workspace = await workspace_of(pool, thread_id)
    if workspace is not None and workspace.state == "released":
        raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")
    if workspace is not None and (workspace.state == "landed" or await _is_merging(pool, workspace)):
        return ShellPlace(Path(workspace.repo), is_read_only=True)
    thread = await engine.get_thread(thread_id)
    return ShellPlace(Path(thread.cwd), is_read_only=thread.is_read_only)


async def _is_merging(pool: ConnectionPool, workspace: ThreadWorkspace) -> bool:
    """Whether the workspace's merge starts or runs; not one that still waits."""
    return workspace.state == "landing" or (not workspace.is_ended and await _is_merge_claimed(pool, workspace.id))


async def _is_merge_claimed(pool: ConnectionPool, workspace_id: str) -> bool:
    follow_up = await asyncio.to_thread(_follow_up_of, pool, workspace_id)
    return follow_up is not None and follow_up.kind == "fix" and follow_up.step in ("starting", "landing")


async def _read_main_checkout(pool: ConnectionPool, thread: engine.ThreadSummary, workspace: ThreadWorkspace) -> None:
    """Have the idle *thread* read the repository's main checkout, without the workspace's context file.

    The engine refuses a turn that names a deleted context file, and what it says holds for the worktree only.
    """
    if thread.cwd != workspace.repo or not thread.is_read_only:
        await engine.move_thread(thread.thread_id, Path(workspace.repo), read_only=True)
    await _replace_context_file(pool, thread.thread_id, None)


async def _return_to_worktree(pool: ConnectionPool, thread: engine.ThreadSummary, workspace: ThreadWorkspace) -> bool:
    """Move an idle *thread* that was reading back into its open worktree; whether it was."""
    is_in_worktree = not thread.is_read_only and thread.cwd != workspace.repo
    if is_in_worktree or thread.status not in engine.TURN_STARTING_STATUSES or workspace.path is None:
        return False
    # The move last: a thread it did not reach is still found reading.
    await _replace_context_file(pool, thread.thread_id, _context_file_of(workspace.id))
    await engine.move_thread(thread.thread_id, Path(workspace.path))
    return True


async def _replace_context_file(pool: ConnectionPool, thread_id: str, context_file: Path | None) -> None:
    """Make *context_file* the thread's only one of a workspace."""
    path = None if context_file is None else str(context_file)
    await asyncio.to_thread(ThreadConfigs(pool).replace_context_file, thread_id, str(_context_folder()), path)


@asynccontextmanager
async def folder_for_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> AsyncIterator[None]:
    """Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder.

    `WorkspaceEnded` when the folder stays in use, `WorkspaceParked` when the thread no longer works there, `MergeUnderway`
    when a merge came first.
    """
    async with awaited_folder_lock(pool, workspace_id) as is_locked:
        if not is_locked:
            raise SessionBusy("This session's folder is in use. Send again in a moment.")
        if not await is_bound_to_open(pool, thread_id, workspace_id):
            raise WorkspaceParked
        if await _is_merge_claimed(pool, workspace_id):
            raise MergeUnderway
        yield


def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]:
    """Hold the workspace's folder for starting a turn in it or releasing it; waits as `_awaited_lock`."""
    return _awaited_lock(pool, f"{_FOLDER_LOCK_PREFIX}{workspace_id}")


async def is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool:
    """Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory."""
    return await asyncio.to_thread(_is_bound_to_open, pool, thread_id, workspace_id)


def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """Keep the thread from being moved to another folder; never waits: False while it is being moved."""
    return follow_up_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}")


@asynccontextmanager
async def kept_in_place(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]:
    """Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace.

    `SessionBusy` when another still holds it after `CONTINUATION_WAIT_SECONDS`.
    """
    if await asyncio.to_thread(_binding_of, pool, thread_id) is None:
        yield
        return
    async with _awaited_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}") as is_locked:
        if not is_locked:
            raise SessionBusy("This session is busy, so the message was not taken back. Try again in a moment.")
        yield


def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]:
    """The same lock for what the backend starts by itself (a landing, a conflict, parking): never waits, False when held."""
    return follow_up_lock(pool, f"{_FOLDER_LOCK_PREFIX}{workspace_id}")


@asynccontextmanager
async def _awaited_lock(pool: ConnectionPool, key: str) -> AsyncIterator[bool]:
    """Hold the lock *key*; False when another still holds it after `CONTINUATION_WAIT_SECONDS`."""
    deadline = asyncio.get_running_loop().time() + CONTINUATION_WAIT_SECONDS
    while True:
        async with follow_up_lock(pool, key) as is_locked:
            if is_locked or asyncio.get_running_loop().time() >= deadline:
                yield is_locked
                return
        await asyncio.sleep(_CONTINUATION_RETRY_SECONDS)


async def _continue_in_fresh_workspace(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> ThreadWorkspace:
    """Open the idle thread a workspace that follows its *ended* one and move it there."""
    await engine.require_move(thread_id)  # an outdated engine is asked again and again: no worktree per attempt
    owner = await asyncio.to_thread(thread_owners.owner_of, pool, thread_id)
    opened = await _open_next_workspace(ended, str(owner))
    if opened is None:
        raise WorkspaceEnded(
            f"{_end_reason(ended)} The factory no longer knows it or `{ended.repo}`: start a new session to continue."
        )
    try:
        await engine.move_thread(thread_id, opened.folder)
        await _replace_context_file(pool, thread_id, opened.context_file)
        await asyncio.to_thread(_rebind, pool, thread_id, ended.id, opened.workspace)
    except BaseException:
        await release_unbound(opened.workspace.id)
        raise
    target = opened.workspace.target
    replacement = "" if target == ended.target else f" `{ended.target}` no longer exists, so merges now go into `{target}`."
    origin = f"fresh from `{target}`" if ended.state == "landed" else "with its earlier work"
    notice = f"This session continues on branch `{opened.workspace.branch}`, {origin}.{replacement}"
    await tell(pool, thread_id, notice)
    return opened.workspace


async def _open_next_workspace(ended: ThreadWorkspace, owner: str) -> OpenedWorkspace | None:
    """A workspace on the target of the *ended* one, on the default branch when that target was deleted since.

    None when the factory no longer knows the repository or the released workspace: it answers `not_found` for all three.
    """
    released_id = ended.id if ended.state == "released" else None
    for target in (ended.target, None):
        try:
            return await open_workspace(Path(ended.repo), ended.title, owner, target, released_id)
        except factory_cli.FactoryCallError as exc:
            if exc.code != UNREGISTERED_REPOSITORY:
                raise
    return None


async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None:
    """Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

    A workspace the factory cannot sync now (landing, ended) is left as it is. One that is not behind and has no
    conflict needs no sync, which would cost a factory process: only what was told of an earlier conflict is forgotten.
    """
    if workspace.state not in SYNCABLE_STATES:
        return None
    is_up_to_date = workspace.behind == 0 and workspace.conflict is None
    if is_up_to_date:
        await untell_conflict(pool, thread_id)
        return None
    sync = await factory_cli.factory_call("workspaces.sync", {"id": workspace.id})
    return await untold_conflict(pool, thread_id, sync.get("conflict"))


async def untold_conflict(pool: ConnectionPool, thread_id: str, recorded: JsonValue) -> WorkspaceConflict | None:
    """The conflict the factory *recorded* when it holds a file the thread's agent was not told yet, now marked told.

    `toldFiles` of the record are those the factory told a running agent itself.
    """
    conflict = _sorted_conflict(recorded)
    told_by_factory = recorded.get("toldFiles", []) if isinstance(recorded, dict) else []
    if conflict is None:
        await untell_conflict(pool, thread_id)
        return None
    since = recorded.get("since") if isinstance(recorded, dict) else None
    found = _RecordedConflict(files=conflict.files, target=conflict.target, since=since)
    is_new = await asyncio.to_thread(_mark_told, pool, thread_id, found, told_by_factory)
    return conflict if is_new else None


async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None:
    """Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent."""
    await asyncio.to_thread(_clear_told, pool, thread_id)


async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool:
    """Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone."""
    return await asyncio.to_thread(_is_continuation_untold, pool, thread_id, workspace.id)


async def mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None:
    """Record that a message with `continuation_message` of *workspace* reached the thread's agent."""
    await asyncio.to_thread(_mark_continuation_told, pool, thread_id, workspace.id)


async def folder_note(pool: ConnectionPool, thread_id: str, place: TurnPlace | None) -> str | None:
    """What the agent must be told of the folder its turn runs in: that it reads, or that its worktree is new or back.

    Once a text with it reached the agent in its worktree, `mark_continuation_told`.
    """
    if place is None:
        return None
    if place.is_reading:
        return reading_message(place)
    if await is_continuation_untold(pool, thread_id, place.workspace):
        return continuation_message(place.workspace)
    return returned_message(place.workspace) if place.is_moved_back else None


def continuation_message(workspace: ThreadWorkspace) -> str:
    """The note that tells the agent it works in a fresh worktree now, put before the user's message.

    It holds after a landing and after a release: the branch has the earlier work in both cases.
    """
    return (
        "This session's old worktree is gone. "
        f"You now work in `{workspace.path}` on branch `{workspace.branch}`, which lands on `{workspace.target}` and holds the "
        "session's earlier work: what landed, and what was open as its last commit. Files git ignores and processes were not kept. "
        "Never read or write under the old worktree's path: another session may use it. Read files again before you edit them."
    )


def returned_message(workspace: ThreadWorkspace) -> str:
    """The note that tells an agent that was reading that it can change its worktree again."""
    return (
        f"You are back in this session's worktree `{workspace.path}` on branch `{workspace.branch}`, which lands on "
        f"`{workspace.target}`, and can change files there again. Read files again before you edit them."
    )


def reading_message(place: TurnPlace) -> str:
    """The note that tells the agent what it reads and how it gets to change something, put before the user's message."""
    workspace = place.workspace
    if place.is_merging:
        work = "The merge of this session's work still runs, without you: the checkout does not hold that work yet."
    elif workspace.state == "landed":
        work = f"This session's work landed on `{workspace.target}`."
    else:
        work = f"This session's work is not merged: it is on branch `{workspace.branch}`."
    return (
        f"You are in the repository's main checkout `{workspace.repo}`, which you can read but not change. {work} "
        "Answer the message from what you read. When it asks for a change, call `request_worktree` with the task."
    )


def conflict_message(conflict: WorkspaceConflict) -> str:
    """The note that tells the agent to resolve the conflict, put before the user's message."""
    files = ", ".join(f"`{file}`" for file in conflict.files)
    return (
        f"This worktree conflicts with `{conflict.target}` in {files}. "
        "Resolve the conflict markers in these files and commit before you continue. If there are none, commit your work, run "
        f"`git merge {conflict.target}` in this worktree and resolve what it reports."
    )


async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Have the thread's agent start the review of its open workspace with a brief of its own, for a click.

    `SessionBusy` during a reading turn, which cannot commit open work, or while the session is being moved or sent to.
    """
    binding = await _require_binding(pool, thread_id)
    await _refuse_while_following_up(pool, binding)
    workspace = await workspace_of(pool, thread_id)
    if workspace is None:
        raise NoThreadWorkspace(thread_id)
    if workspace.state != "open":
        raise WorkspaceBusy(workspace)
    in_folder = folder_for_turn(pool, thread_id, workspace.id)
    async with in_folder, worktree_for_agent(pool, thread_id, workspace) as place:
        if place is None:
            raise SessionBusy("This session is busy. Try again in a moment, or once its running turn has ended.")
        await asyncio.to_thread(_store_review_rounds, pool, thread_id, 0)
        text = f"{returned_message(workspace)}\n\n{REVIEW_REQUEST}" if place.is_moved_back else REVIEW_REQUEST
        await engine.inject(thread_id, text, "Review requested")
    return workspace


async def request_worktree(pool: ConnectionPool, thread_id: str, task: str) -> None:
    """Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request.

    `NoThreadWorkspace` or `NotReading` when it can change files where it is.
    """
    await _require_binding(pool, thread_id)
    if not (await engine.get_thread(thread_id)).is_read_only:
        raise NotReading
    await asyncio.to_thread(_store_worktree_request, pool, thread_id, WorktreeRequest(task=task))


async def drop_worktree_request(pool: ConnectionPool, thread_id: str) -> bool:
    """The request is carried out or given up; whether there was one."""
    return await asyncio.to_thread(_delete_worktree_request, pool, thread_id)


async def start_review(
    pool: ConnectionPool, thread_id: str, brief: str, after_merge: str = "", *, new_worktree: bool = False
) -> int:
    """Start the review of the thread's workspace with the agent's *brief*, its result handed to the agent; its number.

    Once the merge that follows landed, the agent is woken with its notes *after_merge*: to go on in a fresh worktree with
    *new_worktree*, else to report from the repository's main checkout, which takes no slot.

    `ReviewLimitReached` once the agent used up its reviews, `FollowUpPending` while a review or merge is under way.
    """
    binding = await _require_binding(pool, thread_id)
    number = await asyncio.to_thread(_review_rounds, pool, thread_id) + 1
    if number > MAX_REVIEWS:
        raise ReviewLimitReached
    follow_up = PendingFollowUp(kind="review", attempt=number, step="starting", after_merge=after_merge, new_worktree=new_worktree)
    async with _starting_follow_up(pool, thread_id, follow_up):
        await factory_cli.factory_call("workspaces.review", {"id": binding.workspace_id, "brief": brief})
        await asyncio.to_thread(_store_review_rounds, pool, thread_id, number)
        await move_follow_up(pool, thread_id, "starting", "reviewing")
    return number


async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None:
    """Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way."""
    if not text.strip():
        return
    binding = await _require_binding(pool, thread_id)
    await _store_wording(binding.workspace_id, {"text": text})


async def _store_wording(workspace_id: str, wording: dict[str, str]) -> None:
    try:
        await factory_cli.factory_call("workspaces.changelog", {"id": workspace_id} | wording)
    except (factory_cli.FactoryCallError, factory_cli.FactoryPluginMissing):
        log.exception("Storing the wording of workspace %s's landing failed", workspace_id)


async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingFollowUp) -> bool:
    """Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle.

    False when the merge was held.
    """
    merge = PendingFollowUp(
        kind="fix",
        attempt=None,
        step="waiting",
        turn=turn,
        after_merge=review.after_merge,
        new_worktree=review.new_worktree,
    )
    return await asyncio.to_thread(_replace_told_review, pool, thread_id, merge)


async def merge_now(pool: ConnectionPool, thread_id: str) -> None:
    """Land without review and gates once the agent's running turn completed and every bound session is idle.

    `FollowUpPending` while something is pending.
    """
    await _require_landable(pool, thread_id)
    turn = await engine.latest_turn(thread_id)
    follow_up = PendingFollowUp(kind="fix", attempt=None, step="waiting", turn=turn, skips_gates=True)
    await asyncio.to_thread(_insert_follow_up, pool, thread_id, follow_up)


async def _require_landable(pool: ConnectionPool, thread_id: str) -> None:
    workspace = await running_workspace_of(pool, thread_id)
    if workspace is None:
        raise NoThreadWorkspace(thread_id)
    if workspace.state not in LANDABLE_STATES:
        raise WorkspaceBusy(workspace)


async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself.

    `resume_merge` must follow, both under the thread's continuation lock. `MergeUnderway` when the merge started meanwhile.
    """
    follow_up = await asyncio.to_thread(_pause_merge, pool, thread_id)
    if follow_up is None:
        return False
    if follow_up.kind == "fix" and follow_up.step in ("starting", "landing"):
        raise MergeUnderway
    return not follow_up.is_merge_called_off


async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool:
    """The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be."""
    return await asyncio.to_thread(_delete_planned_turn, pool, thread_id)


async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None:
    """Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None."""
    await move_follow_up(pool, thread_id, "answering", "waiting", turn=turn)


async def hold_merge(pool: ConnectionPool, thread_id: str) -> None:
    """The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold."""
    if not await asyncio.to_thread(_hold_merge, pool, thread_id):
        raise NoMergePending
    await tell(pool, thread_id, "The merge is on hold. Ask for it again once it should go on.")


async def lift_hold(pool: ConnectionPool, thread_id: str) -> None:
    """The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold."""
    if not await asyncio.to_thread(_lift_hold, pool, thread_id):
        raise NoHeldMerge
    await tell(pool, thread_id, "The merge is no longer on hold: it follows once the review approved.")


async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """Land the thread's workspace without review and gates for a click and have the landing watched.

    The answer is the workspace in state `landing`, or with the merge pending while a bound session works or the engine does
    not say. `FollowUpPending` while a review or merge is under way.
    """
    binding = await _require_binding(pool, thread_id)
    await _refuse_while_following_up(pool, binding)
    if _works_in_folder(await engine.get_thread(thread_id)):
        await merge_now(pool, thread_id)
        return await running_workspace_of(pool, thread_id)
    await _require_landable(pool, thread_id)
    follow_up = PendingFollowUp(kind="fix", attempt=None, step="waiting", skips_gates=True)
    async with _starting_follow_up(pool, thread_id, follow_up):
        landing = await try_landing(pool, thread_id, follow_up)
    return landing or await running_workspace_of(pool, thread_id)


@asynccontextmanager
async def _starting_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> AsyncIterator[None]:
    """Store *follow_up* and hold its lock while the body starts its job; a body that fails leaves nothing pending."""
    async with follow_up_lock(pool, thread_id) as is_locked:
        if not is_locked:
            raise FollowUpPending
        await asyncio.to_thread(_insert_follow_up, pool, thread_id, follow_up)
        try:
            yield
        except Exception:
            await end_follow_up(pool, thread_id)
            raise


async def try_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> ThreadWorkspace | None:
    """Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile.

    It stays pending while the folder is in use, a bound session works or the factory answers `busy`.
    """
    binding = await _require_binding(pool, thread_id)
    async with folder_lock(pool, binding.workspace_id) as is_locked:
        if not is_locked or not await are_sessions_idle(pool, thread_id):
            return None
        if not await asyncio.to_thread(_claim_landing, pool, thread_id, follow_up.turn):
            return None
        # The landing asks this thread for the commit message and entry nobody wrote yet.
        await _store_wording(binding.workspace_id, {"thread": thread_id})
        params = {"id": binding.workspace_id} | ({"skipGates": True} if follow_up.skips_gates else {})
        try:
            view = await factory_cli.factory_call("workspaces.land", params)
        except factory_cli.FactoryCallError as exc:
            if exc.code != FACTORY_BUSY:
                raise
            await move_follow_up(pool, thread_id, "starting", "waiting")
            return None
        await move_follow_up(pool, thread_id, "starting", "landing")
        return await _reconciled(pool, thread_id, _thread_workspace(view))


async def are_sessions_idle(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether no session bound to the thread's workspace works; also False while the engine does not answer."""
    binding = await _require_binding(pool, thread_id)
    try:
        return not await working_sessions(pool, binding.workspace_id)
    except engine.EngineUnavailable:
        return False


async def working_sessions(pool: ConnectionPool, workspace_id: str) -> list[WorkingSession]:
    """The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not."""
    thread_ids = await asyncio.to_thread(_bound_thread_ids, pool, workspace_id)
    summaries = await asyncio.gather(*(_working_summary(thread_id) for thread_id in thread_ids))
    working = [summary for summary in summaries if summary is not None]
    if not working:
        return []
    working_ids = [summary.thread_id for summary in working]
    side_question_ids = await asyncio.to_thread(thread_owners.side_questions_among, pool, working_ids)
    return [
        WorkingSession(thread_id=summary.thread_id, title=summary.title, is_side_question=summary.thread_id in side_question_ids)
        for summary in working
    ]


async def _working_summary(thread_id: str) -> engine.ThreadSummary | None:
    try:
        summary = await engine.get_thread(thread_id)
    except engine.ThreadNotFound:
        return None
    return summary if _works_in_folder(summary) else None


def _works_in_folder(thread: engine.ThreadSummary) -> bool:
    return thread.status not in engine.TURN_STARTING_STATUSES and not thread.is_read_only


async def with_working_sessions(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace:
    """*workspace* for the UI: its shown follow-up names the sessions that work now, none while the engine does not answer."""
    if workspace.follow_up is None:
        return workspace
    try:
        waits_for = await working_sessions(pool, workspace.id)
    except engine.EngineUnavailable as exc:  # the workspace itself is known, and a pending merge just waits
        log.warning("The sessions at work in workspace %s are not shown: %s", workspace.id, exc)
        return workspace
    return workspace.model_copy(update={"follow_up": workspace.follow_up.model_copy(update={"waits_for": waits_for})})


async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace:
    """Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one."""
    binding = await _require_binding(pool, thread_id)
    view = await factory_cli.factory_call("workspaces.rename", {"id": binding.workspace_id, "branch": branch})
    workspace = _thread_workspace(view)
    await asyncio.to_thread(_store_branch, pool, workspace.id, workspace.branch)
    if not workspace.is_ended:
        preview = await asyncio.to_thread(workspace_preview.status, workspace.id)
        await asyncio.to_thread(_write_context_file, workspace, preview)
    return await _reconciled(pool, thread_id, workspace)


async def release_opened(pool: ConnectionPool, thread_id: str) -> None:
    """Release the workspace the thread was opened for, forget its preview and drop its context file.

    A running turn of the thread is interrupted first. `SessionsAtWork`, with nothing changed, while another bound session
    works, or when the interrupted turn does not end. Nothing for any other thread.
    """
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None or not binding.is_opener:
        return
    workspace = await workspace_of(pool, thread_id)
    if workspace is None or workspace.path is None:  # reading its end forgot its preview and context file
        return
    async with awaited_folder_lock(pool, workspace.id) as is_locked:
        if not is_locked:
            raise WorkspaceEnded("This session's folder is in use. Try again in a moment.")
        await _end_only_own_turn(pool, thread_id, workspace.id)
        released = _thread_workspace(await _release_once_free(workspace.id))
        await _reconciled(pool, thread_id, released)
    _context_file_of(workspace.id).unlink(missing_ok=True)


async def _end_only_own_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> None:
    """Interrupt the thread's turn, if any, and wait for its end; `SessionsAtWork` while another session works."""
    working = await working_sessions(pool, workspace_id)
    others = [session for session in working if session.thread_id != thread_id]
    if others:
        raise SessionsAtWork(others)
    if not working:
        return
    await engine.interrupt(thread_id)
    deadline = time.monotonic() + TURN_END_WAIT_SECONDS
    while still_working := await working_sessions(pool, workspace_id):
        if time.monotonic() >= deadline:
            raise SessionsAtWork(still_working)
        await asyncio.sleep(_TURN_END_RETRY_SECONDS)


async def _release_once_free(workspace_id: str) -> dict[str, Any]:
    """Release the workspace; the factory can still see a turn a moment after the engine is idle, so `busy` is tried again."""
    deadline = time.monotonic() + TURN_END_WAIT_SECONDS
    while True:
        try:
            return await factory_cli.factory_call("workspaces.release", {"id": workspace_id})
        except factory_cli.FactoryCallError as exc:
            if exc.code != FACTORY_BUSY or time.monotonic() >= deadline:
                raise
        await asyncio.sleep(_TURN_END_RETRY_SECONDS)


async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None:
    """Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`)."""
    view = await factory_cli.factory_call("workspaces.release", {"id": resting.workspace_id})
    for thread_id in resting.thread_ids:
        await _reconciled(pool, thread_id, _thread_workspace(view))


async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None:
    """Show *text* to the user as a workspace notice in the thread's transcript."""
    notice = UiPart(call_id=str(uuid4()), tool=NOTICE_TOOL, tool_call_id=None, at=datetime.now(UTC), content=text)
    await asyncio.to_thread(ThreadUiParts(pool).add, thread_id, notice)


def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]:
    """Every pending follow-up by the thread that clicked."""
    with pool.connection() as connection:
        rows = connection.execute("SELECT thread_id, follow_up FROM thread_workspaces WHERE follow_up IS NOT NULL").fetchall()
    return {thread_id: PendingFollowUp.model_validate(follow_up) for thread_id, follow_up in rows}


def due_worktree_requests(pool: ConnectionPool) -> dict[str, WorktreeRequest]:
    """By thread, every request with no follow-up of the thread and no starting or running merge of its workspace before it."""
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id, worktree_request FROM thread_workspaces asking"
            " WHERE worktree_request IS NOT NULL AND follow_up IS NULL AND NOT EXISTS ("
            "SELECT 1 FROM thread_workspaces merging WHERE merging.workspace_id = asking.workspace_id"
            " AND merging.follow_up->>'kind' = 'fix' AND merging.follow_up->>'step' IN ('starting', 'landing'))"
        ).fetchall()
    return {thread_id: WorktreeRequest.model_validate(request) for thread_id, request in rows}


@dataclass(frozen=True)
class RestingWorkspace:
    """An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them."""

    workspace_id: str
    opener: str
    thread_ids: list[str]
    repo: str
    target: str


def resting_workspaces(pool: ConnectionPool) -> list[RestingWorkspace]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT opener.workspace_id, opener.thread_id, array_agg(member.thread_id), opener.repo, opener.target"
            " FROM thread_workspaces opener JOIN thread_workspaces member USING (workspace_id)"
            " WHERE opener.is_opener AND opener.ended_state IS NULL"
            " GROUP BY opener.thread_id HAVING count(member.follow_up) = 0"
        ).fetchall()
    return [RestingWorkspace(*row) for row in rows]


def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """Hold the thread's follow-up against every other caller, gone with this process; False when another holds it."""
    return _follow_up_locks(pool).hold(thread_id)


class _FollowUpLocks:
    """The follow-up locks this process holds: Postgres session locks on one pooled connection, returned once none is held.

    - A session may take a lock it already has again, so `_holders` keeps the callers within this process apart
    - One thread runs every acquire and release in order: a release also undoes an acquire whose caller was cancelled
    - A broken connection frees every lock: its replacement takes those of the `_holders` again
    """

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self._connection: Connection | None = None
        self._holders: dict[str, object] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="follow-up-locks")

    @asynccontextmanager
    async def hold(self, thread_id: str) -> AsyncIterator[bool]:
        holder = object()
        try:
            yield await asyncio.wrap_future(self._executor.submit(self._acquire, thread_id, holder))
        finally:
            await asyncio.shield(asyncio.wrap_future(self._executor.submit(self._release, thread_id, holder)))

    def _acquire(self, thread_id: str, holder: object) -> bool:
        if thread_id in self._holders:
            return False
        try:
            is_locked = self._call_lock_function("pg_try_advisory_lock", thread_id)
            if is_locked:
                self._holders[thread_id] = holder
            return is_locked
        finally:
            self._return_unused_connection()

    def _release(self, thread_id: str, holder: object) -> None:
        if self._holders.get(thread_id) is not holder:
            return
        del self._holders[thread_id]
        try:
            self._call_lock_function("pg_advisory_unlock", thread_id)
        except OperationalError:
            log.warning("The connection of the follow-up locks broke, which freed them", exc_info=True)
        finally:
            self._return_unused_connection()

    def _call_lock_function(self, name: Literal["pg_try_advisory_lock", "pg_advisory_unlock"], thread_id: str) -> bool:
        connection = self._usable_connection()
        # Committed at once: the locks outlive the transaction, and the connection does not idle in one.
        with connection.transaction():
            query = f"SELECT {name}(hashtext(%s))"
            (is_done,) = connection.execute(query, (f"{_LOCK_PREFIX}{thread_id}",)).fetchone()
        return is_done

    def _usable_connection(self) -> Connection:
        if self._connection is not None and self._connection.closed:
            self._return_connection(self._connection)
        if self._connection is None:
            self._connection = self._pool.getconn()
            for thread_id in self._holders:
                self._call_lock_function("pg_try_advisory_lock", thread_id)
        return self._connection

    def _return_unused_connection(self) -> None:
        if self._connection is not None and not self._holders:
            self._return_connection(self._connection)

    def _return_connection(self, connection: Connection) -> None:
        self._connection = None
        self._pool.putconn(connection)


@cache
def _follow_up_locks(pool: ConnectionPool) -> _FollowUpLocks:
    return _FollowUpLocks(pool)


async def move_follow_up(
    pool: ConnectionPool,
    thread_id: str,
    from_step: FollowUpStep,
    to_step: FollowUpStep,
    *,
    turn: str | None = None,
    attempt: int | None = None,
) -> bool:
    """Move the thread's follow-up on; only the one caller that gets True goes on.

    *turn* (the one it now waits for) and *attempt* stay as stored when None.
    """
    changes: dict[str, str | int] = {"step": to_step}
    if turn is not None:
        changes["turn"] = turn
    if attempt is not None:
        changes["attempt"] = attempt
    return await asyncio.to_thread(_update_step, pool, "follow_up", thread_id, from_step, changes)


async def move_wake(
    pool: ConnectionPool, thread_id: str, column: WakeColumn, from_step: FollowUpStep, to_step: FollowUpStep, attempt: int
) -> bool:
    """`move_follow_up` for a wake of the agent, stored in *column*."""
    return await asyncio.to_thread(_update_step, pool, column, thread_id, from_step, {"step": to_step, "attempt": attempt})


async def drop_wake(pool: ConnectionPool, thread_id: str, column: WakeColumn) -> bool:
    """The agent is not woken any more; False when a message of the user took the wake's place."""
    drop = drop_planned_turn if column == "follow_up" else drop_worktree_request
    return await drop(pool, thread_id)


async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    """Nothing is pending on the thread's workspace any more."""
    await asyncio.to_thread(_delete_follow_up, pool, thread_id)


async def _refuse_while_following_up(pool: ConnectionPool, binding: _Binding) -> None:
    if await asyncio.to_thread(_follow_up_of, pool, binding.workspace_id) is not None:
        raise FollowUpPending


async def _require_binding(pool: ConnectionPool, thread_id: str) -> _Binding:
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None:
        raise NoThreadWorkspace(thread_id)
    return binding


async def _reconciled(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> ThreadWorkspace:
    """*workspace* with its follow-up; the one reader that first sees it ended tells the thread and forgets its preview
    and context."""
    if workspace.state in WORKING_STATES:
        return workspace
    if not workspace.is_ended:
        follow_up = await asyncio.to_thread(_follow_up_of, pool, workspace.id)
        return workspace.model_copy(update={"follow_up": _shown_follow_up(workspace, follow_up)})
    await _return_to_repository(pool, thread_id, workspace)
    is_first_to_see_end = await asyncio.to_thread(_claim_end, pool, thread_id, workspace)
    if not is_first_to_see_end:
        return workspace
    try:
        await asyncio.to_thread(workspace_preview.forget, workspace.id)
        _context_file_of(workspace.id).unlink(missing_ok=True)
        await tell(pool, thread_id, f"{_end_reason(workspace)} {_way_on(workspace)}")
    except BaseException:
        await asyncio.to_thread(_unclaim_end, pool, thread_id, workspace.id)
        raise
    return workspace


async def _return_to_repository(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> None:
    """Give the idle thread of an *ended* workspace the repository as its folder: the slot may be another session's by now.

    Every read of the ended workspace tries again until it reads there, so a failure is only logged. The continuation's lock
    and the binding keep a late read from taking the thread out of its fresh workspace, or from under a starting turn.
    """

    def is_to_be_moved(thread: engine.ThreadSummary) -> bool:
        is_reading = thread.is_read_only and thread.cwd == ended.repo
        return not is_reading and thread.status in engine.TURN_STARTING_STATUSES

    try:
        if not is_to_be_moved(await engine.get_thread(thread_id)):
            return
        async with continuation_lock(pool, thread_id) as is_locked:
            if not is_locked or (await _require_binding(pool, thread_id)).workspace_id != ended.id:
                return
            thread = await engine.get_thread(thread_id)
            if is_to_be_moved(thread):
                await _read_main_checkout(pool, thread, ended)
    except Exception as exc:  # noqa: BLE001 - the read of the workspace answers either way
        log.warning("Thread %s stays in the folder of its ended workspace for now: %s", thread_id, exc)


def _shown_follow_up(workspace: ThreadWorkspace, stored: PendingFollowUp | None) -> FollowUp | None:
    """What the UI shows of the *stored* follow-up of a workspace that neither lands nor is reviewed."""
    if stored is None or stored.kind != "fix":  # a review that ended shows its result, a planned turn itself
        return None
    if stored.is_scheduled_merge:
        return FollowUp(kind="merge", attempt=None, waits_for=[])
    attempt = stored.attempt
    if stored.step == "landing":  # the landing ended, its outcome is not acted on yet
        has_fixable_failure = workspace.last_land is not None and workspace.last_land.is_fixable
        attempt = stored.next_attempt if has_fixable_failure else None
    return None if attempt is None else FollowUp(kind="fix", attempt=attempt, waits_for=[])


def _end_reason(workspace: ThreadWorkspace) -> str:
    if workspace.state == "landed":
        landing = workspace.last_land
        landed_as = f" as commit {landing.commit}" if landing is not None and landing.commit else ""
        left_behind = f" However, {landing.detail}." if landing is not None and landing.detail else ""
        return f"The work of this session landed on `{workspace.target}`{landed_as}; its workspace has ended.{left_behind}"
    return f"This session's workspace was released; its work stays on branch `{workspace.branch}`."


def _way_on(workspace: ThreadWorkspace) -> str:
    if workspace.state == "landed":
        return "The agent answers from the repository's main checkout now and gets a fresh worktree when you ask for a change."
    return "Your next message continues there."


def _thread_workspace(view: dict[str, Any]) -> ThreadWorkspace:
    """The factory's `WorkspaceView` (camelCase, contract factory-workspaces) as the backend's model, without follow-up."""
    try:
        last_land = view["lastLand"]
        review_view = view["review"]
        full_run = view.get("fullRun")
        return ThreadWorkspace(
            id=view["id"],
            title=view["title"],
            repo=view["repo"],
            branch=view["branch"],
            target=view["target"],
            path=view["path"],
            state=view["state"],
            behind=view["behind"],
            conflict=view["conflict"],
            last_land=None if last_land is None else WorkspaceLanding(
                ok=last_land["ok"],
                commit=last_land.get("commit"),
                reason=last_land.get("reason"),
                detail=last_land.get("detail"),
            ),
            review=None if review_view is None else WorkspaceReview(
                state=review_view["state"],
                verdict=review_view.get("verdict"),
                findings=review_view.get("findings", []),
                has_brief=review_view.get("brief") is not None,
            ),
            follow_up=None,
            full_run=None if full_run is None else WorkspaceFullRun(
                state=full_run["state"],
                failing=full_run["failing"],
                fix_task=full_run["fixTask"],
            ),
        )
    except (KeyError, TypeError, ValidationError) as exc:
        raise UpstreamContractError(f"The factory answered a workspace of an unknown shape: {exc}") from exc


def _sorted_conflict(conflict: dict[str, Any] | None) -> WorkspaceConflict | None:
    """The sync's conflict with its files sorted, so the same conflict compares equal however the factory lists it."""
    if conflict is None:
        return None
    parsed = WorkspaceConflict.model_validate(conflict)
    return parsed.model_copy(update={"files": sorted(parsed.files)})


def _context_file_of(workspace_id: str) -> Path:
    return _context_folder() / f"{workspace_id}.md"


def _context_folder() -> Path:
    return (state_dir() / "thread-workspaces").absolute()


def _write_context_file(workspace: ThreadWorkspace, preview: WorkspacePreview | None) -> Path:
    """Write the context file of the workspace's threads; its absolute path."""
    text = (
        f"This session works in its own git worktree on branch `{workspace.branch}`, "
        f"which lands on `{workspace.target}`; commit your work to that branch."
    )
    if preview is not None:
        text += f" The worktree's app answers at {preview.agent_url}: opening that address with the `browser` tool starts it."
    text += (
        "\nStore a commit message the user agrees on in the chat with"
        f" `factory workspaces.commitMessage '{{\"id\": \"{workspace.id}\", \"message\": \"<title>\\n\\n<body>\"}}'`"
        " (title at most 72 characters, blank line before the optional body, no tabs);"
        " without one it is written automatically."
    )
    context_file = _context_file_of(workspace.id)
    context_file.parent.mkdir(parents=True, exist_ok=True)
    context_file.write_text(text + "\n", encoding="utf-8")
    return context_file


def _insert_binding(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target)"
            " VALUES (%s, %s, true, %s, %s, %s, %s)",
            (thread_id, workspace.id, workspace.title, workspace.repo, workspace.branch, workspace.target),
        )


def _rebind(pool: ConnectionPool, thread_id: str, ended_id: str, workspace: ThreadWorkspace) -> None:
    """Make the thread the opener of *workspace*, with nothing told, in place of the ended one; a planned turn stays pending.

    `WorkspaceEnded` when its row is gone: nothing would ever release a workspace no thread is bound to.
    """
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET workspace_id = %s, is_opener = true, ended_state = NULL, told_conflict = NULL,"
            " review_rounds = 0, continuation_untold = true,"
            " title = %s, repo = %s, branch = %s, target = %s"
            " WHERE thread_id = %s AND workspace_id = %s",
            (workspace.id, workspace.title, workspace.repo, workspace.branch, workspace.target, thread_id, ended_id),
        )
    if cursor.rowcount != 1:
        raise WorkspaceEnded("This session was removed while its fresh workspace was being opened.")


def _is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT continuation_untold FROM thread_workspaces WHERE thread_id = %s AND workspace_id = %s",
            (thread_id, workspace_id),
        ).fetchone()
    return row is not None and row[0]


def _mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET continuation_untold = false WHERE thread_id = %s AND workspace_id = %s",
            (thread_id, workspace_id),
        )


def _copy_binding(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces"
            " (thread_id, workspace_id, is_opener, ended_state, continuation_untold, title, repo, branch, target)"
            " SELECT %s, workspace_id, false, ended_state, continuation_untold, title, repo, branch, target"
            " FROM thread_workspaces WHERE thread_id = %s",
            (thread_id, parent_thread_id),
        )


def _store_branch(pool: ConnectionPool, workspace_id: str, branch: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET branch = %s WHERE workspace_id = %s", (branch, workspace_id))


def _binding_of(pool: ConnectionPool, thread_id: str) -> _Binding | None:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT workspace_id, is_opener, title, repo, branch, target FROM thread_workspaces WHERE thread_id = %s",
            (thread_id,),
        ).fetchone()
    return None if row is None else _Binding(*row)


def _is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT 1 FROM thread_workspaces WHERE thread_id = %s AND workspace_id = %s AND ended_state IS NULL",
            (thread_id, workspace_id),
        ).fetchone()
    return row is not None


def _bound_thread_ids(pool: ConnectionPool, workspace_id: str) -> list[str]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id FROM thread_workspaces WHERE workspace_id = %s ORDER BY created_at, thread_id", (workspace_id,)
        ).fetchall()
    return [row[0] for row in rows]


def _insert_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one."""
    try:
        with pool.connection() as connection:
            cursor = connection.execute(
                "UPDATE thread_workspaces SET follow_up = %s"
                " WHERE thread_id = %s AND follow_up IS NULL",
                (Jsonb(follow_up.model_dump(mode="json")), thread_id),
            )
    except UniqueViolation as exc:
        raise FollowUpPending from exc
    if cursor.rowcount != 1:
        raise FollowUpPending


def _review_rounds(pool: ConnectionPool, thread_id: str) -> int:
    with pool.connection() as connection:
        row = connection.execute("SELECT review_rounds FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return 0 if row is None else row[0]


def _store_review_rounds(pool: ConnectionPool, thread_id: str, rounds: int) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET review_rounds = %s WHERE thread_id = %s", (rounds, thread_id))


def _pause_merge(pool: ConnectionPool, thread_id: str) -> PendingFollowUp | None:
    """The thread's follow-up, a scheduled merge or next try paused; reviews that were used up count from zero."""
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET review_rounds = 0 WHERE thread_id = %s AND follow_up IS NULL AND review_rounds >= %s",
            (thread_id, MAX_REVIEWS),
        )
        # A landing that starts right now is no longer in `waiting`.
        connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE thread_id = %s AND follow_up->>'step' = 'waiting'",
            (Jsonb({"step": "answering"}), thread_id),
        )
        row = connection.execute("SELECT follow_up FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None or row[0] is None else PendingFollowUp.model_validate(row[0])


def _hold_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether a merge that did not start yet was dropped, or the one after a review under way."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL, review_rounds = 0 WHERE thread_id = %s"
            " AND follow_up->>'kind' = 'fix' AND follow_up->>'step' IN ('asking', 'waiting', 'answering')",
            (thread_id,),
        )
        review_cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s, review_rounds = 0 WHERE thread_id = %s"
            " AND follow_up->>'kind' = 'review' AND follow_up->>'is_merge_called_off' IS DISTINCT FROM 'true'",
            (Jsonb({"is_merge_called_off": True}), thread_id),
        )
    return cursor.rowcount + review_cursor.rowcount > 0


def _lift_hold(pool: ConnectionPool, thread_id: str) -> bool:
    """Not once the review's result is being told: that text already says whether the merge follows."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s, review_rounds = (follow_up->>'attempt')::int"
            " WHERE thread_id = %s AND follow_up->>'kind' = 'review' AND follow_up->>'step' IN ('starting', 'reviewing')"
            " AND follow_up->>'is_merge_called_off' = 'true'",
            (Jsonb({"is_merge_called_off": False}), thread_id),
        )
    return cursor.rowcount == 1


def _replace_told_review(pool: ConnectionPool, thread_id: str, merge: PendingFollowUp) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = %s WHERE thread_id = %s AND follow_up->>'kind' = 'review'"
            " AND follow_up->>'step' = 'telling' AND follow_up->>'is_merge_called_off' IS DISTINCT FROM 'true'",
            (Jsonb(merge.model_dump(mode="json")), thread_id),
        )
    return cursor.rowcount == 1


def _follow_up_of(pool: ConnectionPool, workspace_id: str) -> PendingFollowUp | None:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT follow_up FROM thread_workspaces WHERE workspace_id = %s AND follow_up IS NOT NULL", (workspace_id,)
        ).fetchone()
    return None if row is None else PendingFollowUp.model_validate(row[0])


def _worktree_request_of(pool: ConnectionPool, thread_id: str) -> WorktreeRequest | None:
    with pool.connection() as connection:
        row = connection.execute("SELECT worktree_request FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None or row[0] is None else WorktreeRequest.model_validate(row[0])


def _store_worktree_request(pool: ConnectionPool, thread_id: str, request: WorktreeRequest) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET worktree_request = %s WHERE thread_id = %s", (Jsonb(request.model_dump()), thread_id)
        )


def _delete_worktree_request(pool: ConnectionPool, thread_id: str) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET worktree_request = NULL WHERE thread_id = %s AND worktree_request IS NOT NULL",
            (thread_id,),
        )
    return cursor.rowcount == 1


def _update_step(
    pool: ConnectionPool,
    column: WakeColumn,
    thread_id: str,
    from_step: FollowUpStep,
    changes: dict[str, str | int],
) -> bool:
    with pool.connection() as connection:
        query = SQL("UPDATE thread_workspaces SET {0} = {0} || %s WHERE thread_id = %s AND {0}->>'step' = %s")
        cursor = connection.execute(query.format(Identifier(column)), (Jsonb(changes), thread_id, from_step))
    return cursor.rowcount == 1


def _claim_landing(pool: ConnectionPool, thread_id: str, turn: str | None) -> bool:
    """Move a merge in `waiting` to `starting` if it still waits for *turn*, or still for none: a message may have changed that."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE thread_id = %s AND follow_up->>'step' = 'waiting'"
            " AND follow_up->>'turn' IS NOT DISTINCT FROM %s::text",
            (Jsonb({"step": "starting"}), thread_id, turn),
        )
    return cursor.rowcount == 1


def _delete_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET follow_up = NULL WHERE thread_id = %s", (thread_id,))


def _delete_planned_turn(pool: ConnectionPool, thread_id: str) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL WHERE thread_id = %s AND follow_up->>'kind' = 'continue'", (thread_id,)
        )
    return cursor.rowcount == 1


def _claim_end(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> bool:
    """Record that the thread learns its workspace ended; whether this call was the first to.

    Its follow-up ends too, but one whose agent is to be woken after the landing becomes that turn.

    Not for a thread that was moved to another workspace since *ended* was read.
    """
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET ended_state = %s"
            " WHERE thread_id = %s AND workspace_id = %s AND ended_state IS NULL",
            (ended.state, thread_id, ended.id),
        )
        if ended.state == "landed":
            planned_turn = PendingFollowUp(kind="continue", attempt=None, step="landed").model_dump(
                mode="json", exclude={"after_merge", "new_worktree"}
            )
            connection.execute(
                "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE workspace_id = %s"
                " AND follow_up->>'kind' = 'fix' AND follow_up->>'after_merge' IS NOT NULL",
                (Jsonb(planned_turn), ended.id),
            )
        connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL WHERE workspace_id = %s AND follow_up IS NOT NULL"
            " AND (%s OR follow_up->>'kind' <> 'continue')",
            (ended.id, ended.state != "landed"),
        )
    return cursor.rowcount == 1


def _unclaim_end(pool: ConnectionPool, thread_id: str, workspace_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET ended_state = NULL WHERE thread_id = %s AND workspace_id = %s",
            (thread_id, workspace_id),
        )


def _clear_told(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET told_conflict = NULL WHERE thread_id = %s AND told_conflict IS NOT NULL",
            (thread_id,),
        )


def _mark_told(pool: ConnectionPool, thread_id: str, conflict: _RecordedConflict, told_by_factory: list[str]) -> bool:
    """Add *conflict*'s files to the ones told of it; whether one was not told yet."""
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT told_conflict FROM thread_workspaces WHERE thread_id = %s FOR UPDATE", (thread_id,)
        ).fetchone()
        if row is None:
            return False
        before = None if row[0] is None else _RecordedConflict.model_validate(row[0])
        known = set(told_by_factory)
        if before is not None and (before.target, before.since) == (conflict.target, conflict.since):
            known.update(before.files)
        told = conflict.model_copy(update={"files": sorted(known.union(conflict.files))})
        connection.execute(
            "UPDATE thread_workspaces SET told_conflict = %s WHERE thread_id = %s", (Jsonb(told.model_dump()), thread_id)
        )
    return not known.issuperset(conflict.files)
