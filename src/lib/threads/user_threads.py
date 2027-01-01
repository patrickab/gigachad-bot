"""The life of a user's agent thread: start, fork, side question, archive, delete and list.

Callers check that the user owns the thread and announce what changed. A step that fails leaves what the steps before it
made, except for the workspace of a thread that did not start.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from lib.factory_client.factory_supervisors import sessions_with_subagents, supervisor_session_ids
from lib.foundation import perf
from lib.threads import engine, thread_imports, thread_workspaces
from lib.threads.thread_configs import Deviations, ThreadConfig

if TYPE_CHECKING:
    from collections.abc import Collection

    from psycopg_pool import ConnectionPool

    from lib.threads.thread_configs import AgentRef, ThreadConfigs, ThreadIdentity
    from lib.threads.thread_imports import ImportedThread, ThreadImports
    from lib.threads.thread_owners import SparePlace, ThreadOwners
    from lib.threads.thread_secrets import ThreadSecrets
    from lib.threads.thread_workspaces import OpenedWorkspace


async def start(
    owners: ThreadOwners, configs: ThreadConfigs, folder: Path, config: ThreadConfig, title: str | None = None,
    spare_place: SparePlace | None = None,
) -> engine.ThreadSummary:
    """Start a thread in *folder* itself, also where its place asks for a worktree; as a hidden spare with a *spare_place*."""
    with perf.measure("session", "session_create", detail=_perf_detail(spare_place)) as detail:
        summary = await engine.create_thread(folder, config.deviations, role=config.role, title=title, agent=config.agent)
        detail["thread"] = summary.thread_id
    if spare_place is None:
        await asyncio.to_thread(owners.register, summary.thread_id)
    else:
        await asyncio.to_thread(owners.register_spare, summary.thread_id, spare_place)
    return await _recorded(configs, summary, config)


def _perf_detail(spare_place: SparePlace | None) -> perf.Detail:
    return {} if spare_place is None else {"for_spare": True}


async def _recorded(configs: ThreadConfigs, summary: engine.ThreadSummary, config: ThreadConfig) -> engine.ThreadSummary:
    """Store the new thread's record; its summary with the record's role and agent. The thread must be registered."""
    await asyncio.to_thread(configs.create, summary.thread_id, config)
    return with_record(summary, config)


def with_record(summary: engine.ThreadSummary, record: ThreadIdentity | None) -> engine.ThreadSummary:
    """The summary with the record's agent and with its role unless that is `coding`."""
    has_other_role = record is not None and record.role != engine.CODING_ROLE
    role = record.role if has_other_role else None
    agent = None if record is None else record.agent
    return summary.model_copy(update={"role": role, "agent": agent})


async def start_in_resolved_place(
    pool: ConnectionPool,
    owners: ThreadOwners,
    configs: ThreadConfigs,
    cwd: Path,
    config: ThreadConfig,
    *,
    agent: AgentRef | None,
    title: str | None,
    workspace_owner: str,
    branch: str | None,
    spare_place: SparePlace | None = None,
) -> engine.ThreadSummary:
    """Start a thread in *cwd*, or in a workspace of its own when its place asks for a worktree and the repository allows one.

    - The workspace forks from and merges into *branch*, None is the repository's default branch
    - The *agent* is recorded in the version the place resolves it to
    - A *spare_place* starts the thread as a hidden spare of that place
    """
    resolution = await engine.resolve(cwd, config.role, config.deviations, agent)
    config = config.model_copy(update={"agent": resolution.agent})
    opened = None
    if resolution.worktree:
        with perf.measure("session", "worktree_open", detail=_perf_detail(spare_place)):
            opened = await thread_workspaces.open_workspace(cwd, title or cwd.name, workspace_owner, branch)
    if opened is None:
        return await start(owners, configs, cwd, config, title, spare_place)
    return await _start_in_workspace(pool, owners, configs, opened, config, title, spare_place)


async def _start_in_workspace(
    pool: ConnectionPool,
    owners: ThreadOwners,
    configs: ThreadConfigs,
    opened: OpenedWorkspace,
    config: ThreadConfig,
    title: str | None,
    spare_place: SparePlace | None,
) -> engine.ThreadSummary:
    """Start a thread in the workspace's folder, or release the workspace."""
    workspace_config = config.model_copy(update={"deviations": opened.with_context_file(config.deviations)})
    try:
        summary = await start(owners, configs, opened.folder, workspace_config, title, spare_place)
        await thread_workspaces.bind_opener(pool, summary.thread_id, opened)
    except BaseException:
        await thread_workspaces.release_unbound(opened.workspace.id)
        raise
    return summary


async def fork(
    pool: ConnectionPool, owners: ThreadOwners, configs: ThreadConfigs, thread_id: str, checkpoint_id: str
) -> engine.ThreadSummary:
    """A new thread from the checkpoint, with a copy of the parent's record and in its workspace, if any."""
    parent_config = await asyncio.to_thread(configs.get, thread_id)
    summary = await engine.fork(thread_id, checkpoint_id)
    await asyncio.to_thread(owners.register, summary.thread_id)
    await thread_workspaces.bind_to_parent(pool, summary.thread_id, thread_id)
    return summary if parent_config is None else await _recorded(configs, summary, parent_config)


async def _latest_checkpoint(thread_id: str) -> engine.Checkpoint | None:
    """The thread's newest checkpoint; None when it has none or its harness keeps none."""
    try:
        checkpoints = await engine.checkpoints(thread_id)
    except engine.CapabilityUnsupported:
        return None
    return checkpoints[-1] if checkpoints else None


async def start_side_question(
    pool: ConnectionPool, owners: ThreadOwners, configs: ThreadConfigs, thread_id: str
) -> engine.ThreadSummary:
    """A hidden fork of the thread at its latest checkpoint for a /btw question, with its record and in its workspace.

    Without a checkpoint it is a new thread that is set up like its parent.
    """
    config = await asyncio.to_thread(configs.get, thread_id)
    checkpoint = await _latest_checkpoint(thread_id)
    if checkpoint is None:
        parent = await engine.get_thread(thread_id)
        # Threads made before configuration records existed have none.
        config = config or ThreadConfig(role=engine.CODING_ROLE, deviations=Deviations.of_model(parent.model))
        summary = await engine.create_thread(Path(parent.cwd), config.deviations, role=config.role, agent=config.agent)
        if parent.is_read_only:  # which a fork takes over by itself
            summary = await engine.move_thread(summary.thread_id, Path(parent.cwd), read_only=True)
    else:
        summary = await engine.fork(thread_id, checkpoint.id)
    await asyncio.to_thread(owners.register_side_question, summary.thread_id, thread_id)
    await thread_workspaces.bind_to_parent(pool, summary.thread_id, thread_id)
    return summary if config is None else await _recorded(configs, summary, config)


async def set_archived(pool: ConnectionPool, imports: ThreadImports, thread_id: str, archived: bool) -> bool:
    """Archive or unarchive the thread; whether the caller has to announce it.

    Archiving the thread a workspace was opened for ends its turn and releases the workspace first. A refused release, as
    while a fork or side question works in it, fails the archive.
    """
    if archived:
        await thread_workspaces.release_opened(pool, thread_id)
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    if imported is not None and imported.is_read_only:
        await asyncio.to_thread(imports.set_archived, thread_id, archived)
        return False
    await engine.set_archived(thread_id, archived)
    return True


async def delete(pool: ConnectionPool, owners: ThreadOwners, imports: ThreadImports, thread_id: str) -> None:
    """Delete the thread and its side questions; when the engine would refuse one of them, nothing changes.

    Deleting the thread a workspace was opened for ends its turn and releases the workspace first. A refused release, as
    while a fork or side question works in it, fails the delete.
    """
    imported = await asyncio.to_thread(imports.by_thread, thread_id)
    has_engine_thread = imported is None or not imported.is_read_only
    engine_thread_ids = await _other_side_questions(owners, thread_id)
    if has_engine_thread:
        engine_thread_ids.append(thread_id)
    for engine_thread_id in engine_thread_ids:
        await _require_deletable(engine_thread_id)
    await thread_workspaces.release_opened(pool, thread_id)
    # Before the thread: a failure on the way leaves the thread to delete again.
    await _delete_side_questions(owners, thread_id)
    if has_engine_thread:
        await engine.delete_thread(thread_id)
    await asyncio.to_thread(owners.forget, thread_id)


async def _require_deletable(thread_id: str) -> None:
    """Raise the refusal the engine would give; a thread it lost passes, so does any thread when it is too old to be asked."""
    with suppress(engine.ThreadNotFound, engine.EngineOutdated):
        await engine.require_deletable(thread_id)


async def _delete_side_questions(owners: ThreadOwners, thread_id: str) -> None:
    """Delete the thread's side questions, running ones too."""
    for side_question_id in await _other_side_questions(owners, thread_id):
        with suppress(engine.ThreadNotFound):
            await engine.delete_thread(side_question_id)
        await asyncio.to_thread(owners.forget, side_question_id)


async def _other_side_questions(owners: ThreadOwners, thread_id: str) -> list[str]:
    # One without a parent, as about a factory task, is registered as its own parent.
    side_question_ids = await asyncio.to_thread(owners.side_questions, thread_id)
    return [side_question_id for side_question_id in side_question_ids if side_question_id != thread_id]


async def list_threads(
    owners: ThreadOwners, imports: ThreadImports, secrets: ThreadSecrets, only: Collection[str] | None = None
) -> list[engine.ThreadSummary]:
    """The user's threads but side questions, newest registered first; those of *only* when given."""
    listed = await _listed_thread_ids(owners, imports)
    if only is not None:
        listed = [thread_id for thread_id in listed if thread_id in only]
    imports_by_thread = await asyncio.to_thread(imports.by_threads, listed)
    summaries = await _summaries(listed, imports_by_thread, secrets)
    read_times = await asyncio.to_thread(owners.read_times, listed)
    return [
        summary.model_copy(update={"read_at": read_times[summary.thread_id].isoformat()})
        if summary.thread_id in read_times
        else summary
        for summary in summaries
    ]


async def search(owners: ThreadOwners, imports: ThreadImports, query: str) -> list[engine.ThreadSearchResult]:
    """The threads `list_threads` shows that match *query*."""
    listed = await _listed_thread_ids(owners, imports)
    return await engine.search_threads(listed, query)


async def side_questions(owners: ThreadOwners, secrets: ThreadSecrets, thread_id: str) -> list[engine.ThreadSummary]:
    """The thread's side questions, oldest first."""
    side_question_ids = await asyncio.to_thread(owners.side_questions, thread_id)
    return await _summaries(side_question_ids, {}, secrets)


async def with_running_subagents(owners: ThreadOwners) -> list[str]:
    """The user's listed threads a subagent still works for, also after their turn ended."""
    session_ids = await asyncio.to_thread(sessions_with_subagents) | await engine.threads_with_subagents()
    if not session_ids:
        return []
    summaries = await engine.list_threads(await asyncio.to_thread(owners.listed))
    return [summary.thread_id for summary in summaries if session_ids & {summary.thread_id, summary.harness_session_id}]


async def with_records(configs: ThreadConfigs, summaries: list[engine.ThreadSummary]) -> list[engine.ThreadSummary]:
    """The summaries with the role and agent of each thread's record, which the engine does not know."""
    records = await asyncio.to_thread(configs.identities_of, [summary.thread_id for summary in summaries])
    return [with_record(summary, records.get(summary.thread_id)) for summary in summaries]


async def _listed_thread_ids(owners: ThreadOwners, imports: ThreadImports) -> list[str]:
    """The ids lists show, newest registered first: without the originals of imports that show them."""
    listed = await asyncio.to_thread(owners.listed)
    hidden_originals = await asyncio.to_thread(thread_imports.hidden_original_ids, imports, listed)
    return [thread_id for thread_id in listed if thread_id not in hidden_originals]


async def _summaries(
    thread_ids: list[str], imports_by_thread: dict[str, ImportedThread], secrets: ThreadSecrets
) -> list[engine.ThreadSummary]:
    """Summaries of the threads in the order of *thread_ids*; threads no longer found are left out."""
    read_only_imports = [
        imports_by_thread[thread_id]
        for thread_id in thread_ids
        if thread_id in imports_by_thread and imports_by_thread[thread_id].is_read_only
    ]
    read_only_ids = {imported.thread_id for imported in read_only_imports}
    engine_summaries = await engine.list_threads([thread_id for thread_id in thread_ids if thread_id not in read_only_ids])
    engine_summaries = await _with_open_secrets(engine_summaries, secrets)
    engine_summaries = await asyncio.to_thread(with_supervisors, engine_summaries)
    read_only_summaries = await asyncio.to_thread(_read_only_summaries, read_only_imports)
    engine_summaries = await asyncio.to_thread(_with_imports, engine_summaries, imports_by_thread)
    summaries_by_id = {summary.thread_id: summary for summary in engine_summaries}
    summaries_by_id |= {summary.thread_id: summary for summary in read_only_summaries}
    return [summaries_by_id[thread_id] for thread_id in thread_ids if thread_id in summaries_by_id]


async def _with_open_secrets(summaries: list[engine.ThreadSummary], secrets: ThreadSecrets) -> list[engine.ThreadSummary]:
    """The summaries, with `waiting` for a running thread that asks the user for a secret."""
    running_ids = [summary.thread_id for summary in summaries if summary.status == "running"]
    if not running_ids:
        return summaries
    waiting_ids = await asyncio.to_thread(secrets.threads_with_open_requests, running_ids)
    return [
        summary.model_copy(update={"status": "waiting"}) if summary.thread_id in waiting_ids else summary
        for summary in summaries
    ]


def with_supervisors(summaries: list[engine.ThreadSummary]) -> list[engine.ThreadSummary]:
    """The summaries, marked where the session started a factory wave. Reads files: call it in a thread."""
    supervisor_ids = supervisor_session_ids()
    return [
        summary.model_copy(update={"is_supervisor": True})
        if summary.harness_session_id in supervisor_ids or summary.thread_id in supervisor_ids
        else summary
        for summary in summaries
    ]


def _read_only_summaries(imports: list[ImportedThread]) -> list[engine.ThreadSummary]:
    summaries = [thread_imports.read_only_summary(imported) for imported in imports]
    return [summary for summary in summaries if summary is not None]


def _with_imports(
    summaries: list[engine.ThreadSummary], imports_by_thread: dict[str, ImportedThread]
) -> list[engine.ThreadSummary]:
    return [thread_imports.with_imported(summary, imports_by_thread.get(summary.thread_id)) for summary in summaries]
