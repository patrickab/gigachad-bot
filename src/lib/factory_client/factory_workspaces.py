"""Typed client of the factory's workspaces: worktrees on a branch of their own, which it keeps current, reviews and lands."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Literal, Self, get_args
from urllib.parse import quote

from pydantic import BaseModel, Field, ValidationError

from lib.factory_client import factory_changes, factory_cli
from lib.factory_client.factory_cli import FactoryCallError
from lib.factory_client.generated_models import (
    EarlierFinding,
    Finding,
    FindingToSettle,
    GateProgress,
    RecordedConflict,
    Severity,
    Workspace,
    WorkspaceBase,
    WorkspaceLanded,
    WorkspaceLandFailure,
    WorkspaceReviewDone,
    WorkspaceReviewRunning,
    WorkspacesListAnswer,
    WorkspaceState,
    WorkspaceSync,
    WorkspaceTargets,
)
from lib.foundation.git import GitError, git_text, remembered_main_checkout, run_git

ENDED_STATES: frozenset[WorkspaceState] = frozenset({"landed", "released"})
WORKING_STATES: frozenset[WorkspaceState] = frozenset({"landing", "reviewing"})
# The factory refuses a sync while landing and after the end.
SYNCABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict", "reviewing"})
LANDABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict"})
# The landing failures the workspace's agent can fix.
FIXABLE_REASONS = frozenset({"gates", "conflict", "message"})
# Asking the factory restarts a job whose runner died silently.
JOB_CHECK_SECONDS = 30.0
# Far above the worktrees a machine holds at once.
MAX_REMEMBERED_WORKSPACES = 256
# What the factory answers from the record file as it is; the rest it derives from git and locks.
RECORDED_FIELDS = ("id", "title", "repo", "branch", "target", "path", "state", "conflict", "lastLand", "review")
# What the factory records but never answers.
UNANSWERED_FIELDS = ("announcesTurns",)
SEVERITIES: tuple[Severity, ...] = get_args(Severity)  # most severe first
# The names in the lines of an older factory release and of older stored rounds.
_OLDER_SEVERITIES: dict[str, Severity] = {"blocker": "critical", "major": "high", "minor": "medium"}
_FINDING_LINE = re.compile(r"(?P<file>\S+?)(?::(?P<line>\d+))? (?P<severity>\w+): (?P<claim>.+)", re.DOTALL)
_FINDING_ID_LENGTH = 12
# The worktree folder of a pi-slot, whose branch is no target.
_SLOT_FOLDER = re.compile(r"/slot-\d+$")
# The factory's default branch is the one `origin/HEAD` names, else the first of these that exists.
_FALLBACK_DEFAULT_BRANCHES = ("main", "master")
_LOCAL_REFS = "refs/heads/"
_ORIGIN_REFS = "refs/remotes/origin/"


def read_severity(name: str) -> Severity:
    """The severity of a stored or received *name*, an older one included; `ValueError` for one that never was a severity."""
    for severity in SEVERITIES:
        if severity == name:
            return severity
    if name not in _OLDER_SEVERITIES:
        raise ValueError(f"Unknown severity {name!r}, expected one of {', '.join(SEVERITIES)}")
    return _OLDER_SEVERITIES[name]


def is_rejecting(severity: Severity) -> bool:
    """Whether a finding of *severity* rejects the work; only the lowest does not."""
    return severity != SEVERITIES[-1]


class UnknownToFactory(FactoryCallError):
    """The factory knows no such repository, target branch or workspace."""


class NoWorktreeHere(FactoryCallError):
    """The repository's sessions work in its main checkout: no committed `factory.yaml`, or one with `worktree: false`."""


class UnrelatedHistory(FactoryCallError):
    """The workspace's branch shares no commit with its target, whose history was rewritten; the message says how to move it."""


class FactoryBusy(FactoryCallError):
    """No free slot, or a session's turn still holds the workspace."""


class WorkspaceConflict(BaseModel):
    """The files that conflict with the workspace's target branch, as the browser gets them."""

    files: list[str]
    target: str


class WorkspaceLanding(BaseModel):
    """The outcome of the workspace's last landing as one flat object; `detail` of a successful one says what stayed
    on the branch."""

    ok: bool
    commit: str | None
    reason: str | None
    detail: str | None

    @classmethod
    def of(cls, last_land: WorkspaceLanded | WorkspaceLandFailure) -> Self:
        """The factory's *last_land* with None for what its outcome lacks."""
        return cls.model_validate({"commit": None, "reason": None} | last_land.model_dump())

    @property
    def is_fixable(self) -> bool:
        return self.reason in FIXABLE_REASONS


class WorkspaceFinding(Finding):
    """A finding of a workspace's review; `file` is empty when an older factory's line named none."""

    @classmethod
    def of_line(cls, line: str, position: int, review_key: str) -> Self:
        """Read `<file>:<line> <severity>: <text>`; any other *line* is the claim, with the lowest severity.

        *position* and *review_key*, which tells the workspace's reviews apart, make its id unique and stable.
        """
        digest = hashlib.sha256(json.dumps([review_key, position, line]).encode()).hexdigest()
        unknown_to_lines = {"id": digest[:_FINDING_ID_LENGTH], "failing_scenario": None, "fix": None}
        return cls.model_validate(unknown_to_lines | _finding_line_parts(line))

    @property
    def text(self) -> str:
        """The whole finding for an agent, without its id; one read from a line is that line with today's name of its severity."""
        if not self.file:
            return self.claim
        place = self.file if self.line is None else f"{self.file}:{self.line}"
        scenario = f"\nFailing scenario: {self.failing_scenario}" if self.failing_scenario else ""
        fix = f"\nFix: {self.fix}" if self.fix else ""
        return f"{place} {self.severity}: {self.claim}{scenario}{fix}"


class WorkspaceReview(BaseModel):
    """The workspace's review: running, or done with its verdict and findings.

    - `failure`: why a done review failed; nothing was judged then, so it has no verdict and no findings
    - `has_brief`: the agent's brief went with it
    """

    state: Literal["running", "done"]
    verdict: Literal["approve", "changes"] | None
    findings: list[WorkspaceFinding]
    failure: str | None = None
    has_brief: bool
    # The git tree a done review judged, None from an older factory. Not in the docstring: the browser gets that, not the field
    reviewed_tree: str | None = Field(default=None, exclude=True)
    # What the reviewer said of the earlier findings. The browser gets it with the rounds
    earlier: list[EarlierFinding] = Field(default=[], exclude=True)

    @classmethod
    def of(cls, review: WorkspaceReviewRunning | WorkspaceReviewDone) -> Self:
        """The factory's *review*; the lines of an older release are read into findings."""
        has_brief = review.brief is not None
        if review.state == "running":
            return cls(state="running", verdict=None, findings=[], has_brief=has_brief)
        done = {"state": "done", "has_brief": has_brief, "reviewed_tree": review.reviewed_tree}
        if review.failure is not None:
            return cls.model_validate(done | {"verdict": None, "findings": [], "failure": review.failure})
        if review.typed_findings is None:
            # The agent writes a brief per review, so it tells them apart where the round's number is unknown.
            review_key = review.brief or ""
            findings = [WorkspaceFinding.of_line(line, position, review_key) for position, line in enumerate(review.findings, 1)]
        else:
            findings = [WorkspaceFinding.model_validate(finding.model_dump()) for finding in review.typed_findings]
        return cls.model_validate(done | {"verdict": review.verdict, "findings": findings, "earlier": review.earlier or []})


def _finding_line_parts(line: str) -> dict[str, str | None]:
    """The fields a finding's *line* holds; one of another form is the claim as a whole."""
    unfit = {"file": "", "line": None, "severity": SEVERITIES[-1], "claim": line}
    match = _FINDING_LINE.fullmatch(line)
    if match is None:
        return unfit
    try:
        return match.groupdict() | {"severity": read_severity(match["severity"])}
    except ValueError:
        return unfit


@dataclass(frozen=True)
class _TargetSources:
    """What the factory answers a repository's targets from: while it stays the same, so does the answer."""

    checkout: Path  # the primary one
    origin_head: str
    refs: tuple[str, ...]


_remembered_targets: dict[Path, tuple[_TargetSources, WorkspaceTargets]] = {}  # by primary checkout


async def list_targets(repo: Path) -> WorkspaceTargets:
    """The targets of *repo*'s repository as they are now; callers must not change the answer, which others share."""
    # Read before the call: a change during it makes the next read ask again.
    sources = await asyncio.to_thread(_target_sources, repo)
    if sources is not None:
        remembered = _remembered_targets.get(sources.checkout)
        if remembered is not None and remembered[0] == sources:
            return remembered[1]
    targets = factory_cli.validated(WorkspaceTargets, await _call("workspaces.targets", {"repo": str(repo)}))
    if sources is not None:
        _remembered_targets[sources.checkout] = (sources, targets)
    return targets


async def open_workspace(
    repo: Path, title: str, owner: str, target: str | None = None, earlier_id: str | None = None
) -> Workspace:
    """Open a workspace on *target*, else the default branch, going on with the ended workspace *earlier_id* if given."""
    params = {"repo": str(repo), "title": title, "owner": owner}
    params |= {"target": target} if target else {}
    params |= {"from": earlier_id} if earlier_id else {}
    asked_at = time.monotonic()
    view = await _call("workspaces.open", params)
    workspace = factory_cli.validated(Workspace, view)
    sources = await asyncio.to_thread(_answer_sources, workspace.id)
    if sources is not None and _is_still_answered_by(sources, view):
        _remember(_RememberedWorkspace(workspace, sources, asked_at))
    return workspace


async def list_workspaces() -> list[Workspace]:
    """Every workspace that has not ended."""
    return factory_cli.validated(WorkspacesListAnswer, await _call("workspaces.list", {})).workspaces


async def sync_workspace(workspace_id: str) -> RecordedConflict | None:
    """Merge the target into the worktree and return the conflict that is left."""
    return factory_cli.validated(WorkspaceSync, await _call("workspaces.sync", {"id": workspace_id})).conflict


async def start_review(workspace_id: str, brief: str, earlier: list[FindingToSettle]) -> Workspace:
    """Start a review with the agent's *brief* and the *earlier* findings.

    The answer is not `reviewing` when the last approval still holds.
    """
    params: dict[str, Any] = {"id": workspace_id, "brief": brief}
    if earlier:  # an older release refuses the parameter
        params["earlier"] = [_finding_to_settle_param(each) for each in earlier]
    return factory_cli.validated(Workspace, await _call("workspaces.review", params))


def _finding_to_settle_param(to_settle: FindingToSettle) -> dict[str, Any]:
    """*to_settle* in the factory's shape, where `unchanged` is the one field that is left out instead of null."""
    param = to_settle.model_dump(mode="json")
    if to_settle.finding.unchanged is None:
        del param["finding"]["unchanged"]
    return param


async def store_changelog(workspace_id: str, *, text: str | None = None, author_thread_id: str | None = None) -> None:
    """Store the next landing's changelog entry, or the thread the factory asks for a missing one."""
    wording = {"text": text, "thread": author_thread_id}
    given_wording = {name: value for name, value in wording.items() if value is not None}
    await _call("workspaces.changelog", {"id": workspace_id} | given_wording)


async def land_workspace(workspace_id: str, *, skips_gates: bool) -> Workspace:
    """Start the landing; `FactoryBusy`, with nothing changed, while a session's turn runs in the worktree."""
    params = {"id": workspace_id} | ({"skipGates": True} if skips_gates else {})
    return factory_cli.validated(Workspace, await _call("workspaces.land", params))


async def rename_workspace(workspace_id: str, branch: str) -> Workspace:
    return factory_cli.validated(Workspace, await _call("workspaces.rename", {"id": workspace_id, "branch": branch}))


async def release_workspace(workspace_id: str) -> Workspace:
    """End the workspace; its work stays on its branch."""
    return factory_cli.validated(Workspace, await _call("workspaces.release", {"id": workspace_id}))


async def report_moved_target(repo: str, target: str) -> None:
    """Have every workspace that lands on *target* brought up to it, after the branch moved without the factory."""
    await _call("workspaces.targetMoved", {"repo": repo, "target": target})


def commit_message_command(workspace_id: str) -> str:
    """The shell command with which an agent stores the message its landing commits."""
    return f'factory workspaces.commitMessage \'{{"id": "{workspace_id}", "message": "<title>\\n\\n<sentences>\\n\\n<bullets>"}}\''


@dataclass(frozen=True)
class _AnswerSources:
    """What the factory answers a workspace from: while it stays the same, so does the answer."""

    record: dict[str, Any]
    branch_tips: str


@dataclass(frozen=True)
class _RememberedWorkspace:
    workspace: Workspace
    sources: _AnswerSources
    asked_at: float  # on the monotonic clock

    def holds(self, sources: _AnswerSources) -> bool:
        """Whether the answer still holds for *sources* and no job is due for a check."""
        full_run = self.workspace.full_run
        is_full_run_underway = full_run is not None and full_run.state == "running"
        is_job_underway = self.workspace.state in WORKING_STATES or is_full_run_underway
        is_check_due = is_job_underway and time.monotonic() - self.asked_at >= JOB_CHECK_SECONDS
        return self.sources == sources and not is_check_due


_remembered_workspaces: dict[str, _RememberedWorkspace] = {}  # by id, the last used one at the end


async def get_workspace(workspace_id: str) -> Workspace:
    """The workspace as it is now; callers must not change the answer, which others share."""
    # Read before the call: a change during it makes the next read ask again.
    sources = await asyncio.to_thread(_answer_sources, workspace_id)
    remembered = _remembered_workspaces.pop(workspace_id, None)
    if sources is None or remembered is None or not remembered.holds(sources):
        asked_at = time.monotonic()
        workspace = factory_cli.validated(Workspace, await _call("workspaces.get", {"id": workspace_id}))
        if sources is None:
            return workspace
        remembered = _RememberedWorkspace(workspace, sources, asked_at)
    _remember(remembered)
    return remembered.workspace


def gate_progress(workspace: Workspace | WorkspaceBase) -> GateProgress | None:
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
    workspace_id = remembered.workspace.id
    _remembered_workspaces.pop(workspace_id, None)  # stored by a call at the same time
    _remembered_workspaces[workspace_id] = remembered
    if len(_remembered_workspaces) > MAX_REMEMBERED_WORKSPACES:
        del _remembered_workspaces[next(iter(_remembered_workspaces))]


def _answer_sources(workspace_id: str) -> _AnswerSources | None:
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


def _target_sources(folder: Path) -> _TargetSources | None:
    """The sources for *folder*'s repository; None when they cannot be read or it is not registered."""
    try:
        checkout = remembered_main_checkout(folder)
        if checkout is None or not _is_registered(checkout):
            return None
        origin_head = _origin_head(checkout)
        return _TargetSources(checkout, origin_head, _target_refs(checkout, origin_head))
    except (OSError, ValueError, subprocess.SubprocessError, GitError):
        return None


def _is_registered(checkout: Path) -> bool:
    encoded = quote(str(checkout), safe="!'()*")  # as JavaScript's `encodeURIComponent`
    return (factory_changes.factory_home() / "repos" / f"{encoded}.yaml").is_file()


def _origin_head(checkout: Path) -> str:
    """The ref `origin/HEAD` names, also a missing one; '' when unset."""
    asked = run_git(checkout, "symbolic-ref", "-q", f"{_ORIGIN_REFS}HEAD", check=False)
    is_unreadable = asked.returncode > 1  # 1 says it is unset
    if is_unreadable:
        raise GitError(asked.stderr.strip())
    return asked.stdout.strip()


def _target_refs(checkout: Path, origin_head: str) -> tuple[str, ...]:
    """The listed branches with their tips and the checked out one marked, and which default branch candidates exist.

    Tips of slot branches and of `origin` are left out, as the answer does not depend on them.
    """
    default_names = list(_FALLBACK_DEFAULT_BRANCHES)
    if origin_head.startswith(_ORIGIN_REFS):
        default_names.append(origin_head.removeprefix(_ORIGIN_REFS))
    remote_candidates = [_ORIGIN_REFS + name for name in default_names]
    default_candidates = {_LOCAL_REFS + name for name in default_names} | set(remote_candidates)

    line_format = "--format=%(HEAD)%09%(refname)%09%(objectname)%09%(worktreepath)"
    listed = git_text(checkout, "for-each-ref", line_format, "refs/heads", *remote_candidates, errors="surrogateescape")
    refs = []
    for line in listed.split("\n")[:-1]:
        head_mark, ref, tip, worktree = line.split("\t", 3)
        if ref.startswith(_LOCAL_REFS) and not _SLOT_FOLDER.search(worktree):
            refs.append(f"{head_mark}{ref} {tip}")
        elif ref in default_candidates:
            refs.append(ref)
    return tuple(refs)


def _is_still_answered_by(sources: _AnswerSources, view: dict[str, Any]) -> bool:
    """Whether the factory would still answer *view* from *sources*, which were read after it."""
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
            case "refused" if exc.detail and "unrelatedHistory" in exc.detail:
                raise UnrelatedHistory(exc.code, exc.message, exc.detail) from exc
        raise
