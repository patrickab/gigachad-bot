"""A user's message or command to an agent thread, with what the agent has to know before it.

That is news of its workspace, output of the user's `!` commands and the skill the message names; a message refused by
the engine leaves the output for the next one.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

import psycopg

from lib.factory_client.factory_workspaces import UnrelatedHistory
from lib.threads import engine, spare_threads, thread_shell, thread_workspaces, workspace_follow_up_store
from lib.threads.session_log import SessionLogs
from lib.threads.thread_ui_parts import ThreadUiParts

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

    from lib.threads.thread_ui_parts import UiPart
    from lib.threads.thread_workspaces import TurnPlace, WorkspaceConflict
    from lib.threads.workspace_follow_up_store import WorktreeRequest


log = logging.getLogger(__name__)

# In a tag of its own, which the chat leaves out: only the agent needs it.
MERGE_FOLLOWS = (
    "<agent-notice>A merge of this session's work follows by itself: after your turn, or once the review under way approved. "
    "If this message objects to it or asks to change the work, call `hold_merge` first. "
    "Otherwise only answer: it goes on without you.</agent-notice>"
)

_AGENT_NOTICES = re.compile(r"(?:\n\n<agent-notice>[^<]*</agent-notice>)+\Z")

_REJECTIONS = re.compile(r"<agent-notice>The user rejected ([^<:]*):")

# A skill call and the request after it. `$x^2$` and other formulas are none.
_SKILL_CALL = re.compile(r"(?:/skill:(?=\S)|\$(?=(?=\S*[A-Za-z])\w(?:[\w.-]*\w)?(?:\s|\Z)))(\S+)\s*(.*)", re.DOTALL)

_SKILL_END = re.compile(r"</skill>\n\n")


def _rejection_notice(codes: list[str]) -> str:
    return (
        f"<agent-notice>The user rejected {', '.join(codes)}: closed without an answer. "
        "Do not act on it and do not ask it again.</agent-notice>"
    )


def _told_rejections(message: str) -> list[str]:
    told = _REJECTIONS.search(message)
    return [] if told is None else told[1].split(", ")


async def send(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef] = (),
    mode: engine.SendMode = "prompt",
    message_key: str | None = None,
) -> str:
    """Send *text* where the thread's next turn belongs; the id of its turn.

    `WorkspaceEnded` when the turn cannot start there now: the place is gone or stays in use.
    With a *message_key*, which only mode `prompt` takes, `MessageAlreadySent` when the thread holds that message.
    """
    if message_key is not None:
        if mode != "prompt":
            raise ValueError(f"a message key needs mode 'prompt', got {mode!r}")
        await thread_workspaces.refuse_repeat(thread_id, message_key)
    # First, as it can fail: nothing is changed yet.
    skill_block, text = await _expanded_skill(text)
    async with spare_threads.place_for_turn(pool, thread_id, "message", message_key) as place:
        return await _send_from(place, pool, thread_id, text, images, mode, skill_block=skill_block, message_key=message_key)


async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> str | None:
    """Run a command of the agent program where the thread's next turn belongs; the id of the turn it starts, if any.

    `WorkspaceEnded` when the turn cannot start there now: the place is gone or stays in use.
    """
    async with spare_threads.place_for_turn(pool, thread_id, "command"):
        return await engine.command(thread_id, name, args)


async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage:
    """Take a message that still waits off the queue and answer it as typed, to be changed and sent again.

    The `!` output that went with it goes with the next message. `SessionBusy`, with the message still waiting, while
    another send is at work.
    """
    async with thread_workspaces.kept_in_place(pool, thread_id):
        return await _take_back_in_place(pool, thread_id, message_id)


async def _take_back_in_place(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage:
    turn = message = None
    # Paused before the message is taken: the merge must not read its turn's end as the agent's.
    try:
        is_merge_to_follow = await thread_workspaces.pause_merge(pool, thread_id)
    except thread_workspaces.MergeUnderway:
        is_merge_to_follow = False
    try:
        # Read before too: once the message is off the queue, a failure would lose it.
        # The message's turn ends as interrupted, so the merge waits for the latest one instead.
        is_merge_waiting_for_message = is_merge_to_follow and not (await engine.get_thread(thread_id)).is_read_only
        latest_turn = await engine.latest_turn(thread_id) if is_merge_waiting_for_message else None
        ui_parts = ThreadUiParts(pool)
        told_parts = await asyncio.to_thread(ui_parts.told_context, thread_id)
        message = await engine.take_back_pending(thread_id, message_id)
        turn = latest_turn
        sent_parts, text = _split_sent(told_parts, message.text)
        if sent_parts:
            sent_call_ids = [part.call_id for part in sent_parts]
            try:
                await asyncio.to_thread(ui_parts.restore_pending_context, thread_id, sent_call_ids)
            except psycopg.Error:
                # The message is off the queue: its text must still reach the user.
                log.exception("`!` output %s of thread %s stays told, though its message was taken back", sent_call_ids, thread_id)
        rejections = _told_rejections(message.text)
        if rejections:
            try:
                await asyncio.to_thread(SessionLogs(pool).restore_untold_rejections, thread_id, rejections)
            except psycopg.Error:
                log.exception("rejections %s of thread %s stay told, though their message was taken back", rejections, thread_id)
    finally:
        try:
            await workspace_follow_up_store.resume_merge(pool, thread_id, turn)
        except psycopg.Error:
            if message is None:
                raise
            log.exception("the merge of thread %s was not resumed after message %s was taken back", thread_id, message_id)
    return message.model_copy(update={"text": text})


async def typed_texts(pool: ConnectionPool, thread_id: str, texts: list[str]) -> list[str]:
    """Messages sent to a running turn as the user typed them, without what `send` added."""
    # The told parts are every output the thread ever sent: read only for a message that may hold one.
    is_context_likely = any(thread_shell.may_hold_context(text) for text in texts)
    told_parts = await asyncio.to_thread(ThreadUiParts(pool).told_context, thread_id) if is_context_likely else []
    return [_split_sent(told_parts, text)[1] for text in texts]


def _split_sent(told_parts: list[UiPart], message: str) -> tuple[list[UiPart], str]:
    """The parts that went with a message, and its text without them and the notices to the agent."""
    text = _AGENT_NOTICES.sub("", message)
    # The parts stand first or after the skill block, whose content may hold its own end tag.
    ends = [end.end() for end in _SKILL_END.finditer(text)] if text.startswith("<skill ") else []
    for start in [0, *ends]:
        parts, typed = thread_shell.split_context(told_parts, text[start:])
        if parts:
            return parts, text[:start] + typed
    return [], text


async def _send_from(
    place: TurnPlace | None,
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef],
    mode: engine.SendMode,
    *,
    skill_block: str | None,
    message_key: str | None,
) -> str:
    """Send with all that belongs before the text; *place* is None for a thread without a workspace."""
    worktree = None if place is None or place.is_reading else place
    # Not while the thread runs: a sync would change the folder under the running turn.
    is_to_sync = worktree is not None and not worktree.is_running
    conflict, sync_refusal = None, None
    if is_to_sync:
        try:
            conflict = await thread_workspaces.conflict_to_tell(pool, thread_id, worktree.workspace)
        except UnrelatedHistory as exc:  # the message still goes out: the agent can move the branch
            sync_refusal = exc.message
    if place is not None:
        await _tell_place(pool, thread_id, place, conflict, sync_refusal)
    ui_parts = ThreadUiParts(pool)
    shell_context = await asyncio.to_thread(ui_parts.take_pending_context, thread_id)
    session_logs = SessionLogs(pool)
    rejections: list[str] = []
    try:
        message = thread_shell.with_context(shell_context, text)
        if skill_block is not None:
            # First of all: the transcript folds a skill only at a message's start.
            message = f"{skill_block}\n\n{message}" if message else skill_block
        rejections = await asyncio.to_thread(session_logs.take_untold_rejections, thread_id, text)
        if rejections:
            message = f"{message}\n\n{_rejection_notice(rejections)}"
        if worktree is None:
            turn = await _send_to_engine(thread_id, message, images, mode, message_key)
        else:
            turn = await _send_before_merge(pool, thread_id, message, images, mode, message_key)
    except Exception:
        taken_call_ids = [part.call_id for part in shell_context]
        try:
            await asyncio.to_thread(ui_parts.restore_pending_context, thread_id, taken_call_ids)
        finally:
            if rejections:
                await asyncio.to_thread(session_logs.restore_untold_rejections, thread_id, rejections)
        raise
    return turn


async def _tell_place(
    pool: ConnectionPool, thread_id: str, place: TurnPlace, conflict: WorkspaceConflict | None, sync_refusal: str | None
) -> None:
    """Tell the agent, apart from the user's message, what it does not know yet of the *place* its turn runs in."""
    folder_note = await thread_workspaces.folder_note(pool, thread_id, place)
    texts, summaries = [], []
    if folder_note is not None:
        texts.append(folder_note.text)
        summaries.append(folder_note.summary)
    if place.request is not None:
        texts.append(_request_message(place.request))
        summaries.append("goes on with the task it asked a worktree for")
    if conflict is not None:
        texts.append(thread_workspaces.conflict_message(conflict))
        summaries.append(f"conflict with {conflict.target}")
    if sync_refusal is not None:
        texts.append(f"This worktree cannot be synced, landed or reviewed: {sync_refusal}")
        summaries.append("history of the target branch was rewritten")
    if not texts:
        return
    summary = ", ".join(summaries)
    level = "info" if conflict is None and sync_refusal is None else "warning"
    try:
        await engine.add_context(thread_id, "\n\n".join(texts), summary[0].upper() + summary[1:], level)
    except Exception:
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        raise
    if folder_note is not None:
        await thread_workspaces.mark_folder_told(pool, thread_id, place)
    if place.request is not None:  # done although the send may still fail: the conversation holds the task now
        await workspace_follow_up_store.drop_worktree_request(pool, thread_id)


def _request_message(request: WorktreeRequest) -> str:
    return (
        f"You asked for a worktree for this task, which you can work on now:\n\n{request.task}\n\n"
        "Where the user's next message differs from the task, the message counts."
    )


async def _send_to_engine(
    thread_id: str, message: str, images: Iterable[engine.ImageRef], mode: engine.SendMode, message_key: str | None
) -> str:
    if message_key is None:
        return await engine.send(thread_id, message, images, mode)
    sent = await engine.send_once(thread_id, message, images, message_key)
    if sent.is_repeat:
        raise thread_workspaces.MessageAlreadySent
    return sent.turn


async def _send_before_merge(
    pool: ConnectionPool,
    thread_id: str,
    message: str,
    images: Iterable[engine.ImageRef],
    mode: engine.SendMode,
    message_key: str | None,
) -> str:
    """Send *message*; a merge that follows by itself waits for its turn, and the agent is told how to hold it."""
    turn = None
    try:
        # Paused only now, right before the send: no merge starts in between.
        if await thread_workspaces.pause_merge(pool, thread_id):
            message = f"{message}\n\n{MERGE_FOLLOWS}"
        turn = await _send_to_engine(thread_id, message, images, mode, message_key)
    finally:
        await workspace_follow_up_store.resume_merge(pool, thread_id, turn)
    return turn


async def _expanded_skill(text: str) -> tuple[str | None, str]:
    """The skill *text* calls, as the block Pi writes for its own skills, and the rest of the text; None and *text* for no skill."""
    call = _SKILL_CALL.fullmatch(text.strip())
    skill = None if call is None else await engine.skill(call[1])
    if call is None or skill is None:  # an unknown name goes out as typed: the agent program may know it
        return None, text
    header = f'<skill name="{skill.name}" location="{skill.path}">\nReferences are relative to {skill.directory}.'
    return f"{header}\n\n{skill.content}\n</skill>", call[2]

