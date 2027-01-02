"""A user's message or command to an agent thread, with what the agent has to know before it.

That is news of its workspace, output of the user's `!` commands and the skill the message names; a message refused by
the engine leaves the output for the next one.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import re
from typing import TYPE_CHECKING

import psycopg

from lib.factory_client.factory_workspaces import UnrelatedHistory
from lib.foundation.upstream import ContractModel, UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.threads import engine, spare_threads, thread_shell, thread_workspaces, workspace_follow_up_store
from lib.threads.thread_ui_parts import ThreadUiParts

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from psycopg_pool import ConnectionPool

    from lib.threads.thread_workspaces import TurnPlace, WorkspaceConflict
    from lib.threads.workspace_follow_up_store import WorktreeRequest


log = logging.getLogger(__name__)

# In a tag of its own, which the chat leaves out: only the agent needs it.
MERGE_FOLLOWS = (
    "<agent-notice>A merge of this session's work follows by itself: after your turn, or once the review under way approved. "
    "If this message objects to it or asks to change the work, call `hold_merge` first. "
    "Otherwise only answer: it goes on without you.</agent-notice>"
)

_AGENT_NOTICE = re.compile(r"\n\n<agent-notice>[^<]*</agent-notice>\Z")

# A skill call and the request after it. `$x^2$` and other formulas are none.
_SKILL_CALL = re.compile(r"(?:/skill:(?=\S)|\$(?=(?=\S*[A-Za-z])\w(?:[\w.-]*\w)?(?:\s|\Z)))(\S+)\s*(.*)", re.DOTALL)

_ENGINE_FAILURES = (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed, engine.ThreadNotFound)


class Interruption(ContractModel):
    """The messages a stop kept from being dropped, and why the turn goes on if it could not be stopped."""

    returned: list[engine.TakenBackMessage]
    failure: str | None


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


async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> None:
    """Run a command of the agent program where the thread's next turn belongs.

    `WorkspaceEnded` when the turn cannot start there now: the place is gone or stays in use.
    """
    async with spare_threads.place_for_turn(pool, thread_id, "command"):
        await engine.command(thread_id, name, args)


async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage:
    """Take a message that still waits off the queue and answer it as typed, to be changed and sent again.

    The `!` output that went with it goes with the next message. `SessionBusy`, with the message still waiting, while
    another send is at work.
    """
    async with thread_workspaces.kept_in_place(pool, thread_id), _merge_paused(pool, thread_id):
        return await _take_off_queue(pool, thread_id, message_id)


async def interrupt(pool: ConnectionPool, thread_id: str) -> Interruption:
    """Take back every waiting message, which the engine would drop, then stop the turn.

    One the engine refuses to give back comes as its text alone. A failed stop raises only when nothing was taken back.
    """
    taken, refused = await _take_back_all(pool, thread_id)
    try:
        await engine.interrupt(thread_id)
    except _ENGINE_FAILURES as exc:
        if not taken:
            raise
        return Interruption(returned=taken, failure=str(exc))
    return Interruption(returned=[*taken, *refused], failure=None)


async def _take_back_all(
    pool: ConnectionPool, thread_id: str
) -> tuple[list[engine.TakenBackMessage], list[engine.TakenBackMessage]]:
    """The waiting messages taken off the queue, and the texts of those the engine refused to give back."""
    # Without a waiting message the stop need not wait for the lock.
    if not await _waiting_messages(thread_id):
        return [], []
    try:
        async with thread_workspaces.kept_in_place(pool, thread_id), _merge_paused(pool, thread_id):
            return await _empty_queue(pool, thread_id)
    except thread_workspaces.SessionBusy:
        # The stop must not fail for it: the send at work holds the merge back itself.
        return await _empty_queue(pool, thread_id)


async def _waiting_messages(thread_id: str) -> list[engine.PendingMessage]:
    try:
        return await engine.pending_messages(thread_id)
    except engine.CapabilityUnsupported:
        return []


async def _empty_queue(
    pool: ConnectionPool, thread_id: str
) -> tuple[list[engine.TakenBackMessage], list[engine.TakenBackMessage]]:
    taken, refused = [], []
    for message in await _waiting_messages(thread_id):
        try:
            taken.append(await _take_off_queue(pool, thread_id, message.id))
        except engine.ThreadNotFound:
            continue  # the agent read it
        except _ENGINE_FAILURES:
            log.warning("message %s of thread %s was not taken back before the stop", message.id, thread_id, exc_info=True)
            refused.append(engine.TakenBackMessage(text=typed_text(message.text), images=[]))
    return taken, refused


@asynccontextmanager
async def _merge_paused(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]:
    """Keep a scheduled merge from reading the end of a message's turn as the agent's while the body takes it back."""
    turn, is_taken = None, False
    try:
        is_merge_to_follow = await thread_workspaces.pause_merge(pool, thread_id)
    except thread_workspaces.MergeUnderway:
        is_merge_to_follow = False
    try:
        # Read before too: once the message is off the queue, a failure would lose it.
        # The message's turn ends as interrupted, so the merge waits for the latest one instead.
        is_merge_waiting_for_message = is_merge_to_follow and not (await engine.get_thread(thread_id)).is_read_only
        latest_turn = await engine.latest_turn(thread_id) if is_merge_waiting_for_message else None
        yield
        turn, is_taken = latest_turn, True
    finally:
        try:
            await workspace_follow_up_store.resume_merge(pool, thread_id, turn)
        except psycopg.Error:
            if not is_taken:
                raise
            log.exception("the merge of thread %s was not resumed after a message was taken back", thread_id)


async def _take_off_queue(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage:
    message = await engine.take_back_pending(thread_id, message_id)
    sent_call_ids, text = _split_sent(message.text)
    if sent_call_ids:
        try:
            await asyncio.to_thread(ThreadUiParts(pool).restore_pending_context, thread_id, sent_call_ids)
        except psycopg.Error:
            # The message is off the queue: its text must still reach the user.
            log.exception("`!` output %s of thread %s stays told, though its message was taken back", sent_call_ids, thread_id)
    return message.model_copy(update={"text": text})


def typed_text(message: str) -> str:
    """A message sent to a running turn as the user typed it, a skill block aside: without the notices `send` added."""
    return _split_sent(message)[1]


def _split_sent(message: str) -> tuple[list[str], str]:
    """The ids of the parts that went with a message, and its text without them and the notice to the agent."""
    return thread_shell.split_context(_AGENT_NOTICE.sub("", message))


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
    try:
        message = thread_shell.with_context(shell_context, text)
        if skill_block is not None:
            # First of all: the transcript folds a skill only at a message's start.
            message = f"{skill_block}\n\n{message}" if message else skill_block
        if worktree is None:
            turn = await _send_to_engine(thread_id, message, images, mode, message_key)
        else:
            turn = await _send_before_merge(pool, thread_id, message, images, mode, message_key)
    except Exception:
        taken_call_ids = [part.call_id for part in shell_context]
        await asyncio.to_thread(ui_parts.restore_pending_context, thread_id, taken_call_ids)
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

