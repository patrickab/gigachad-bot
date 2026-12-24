"""A user's message to an agent thread with everything gigachad does before its turn.

- Used by `POST /api/threads/{id}/send` (`backend.routes.threads`). What the backend itself has to say to an agent is no
  user message: `engine.inject`
- A thread in a factory workspace (`lib.thread_workspaces`): a landed one is replaced by a fresh one, and a note of
  that leads the text until one send with it succeeded; a released one goes on in a new one on its branch the same way,
  and only one the factory no longer knows refuses the send (`WorkspaceEnded`); an open one
  is synced with its target when the message starts a turn, and a conflict not told yet leads the text
  - No sync while the thread runs: a merge would change the folder under the running turn
  - A merge that is to follow by itself waits for the message's turn, and a note of how to hold it leads the text
  - The folder's lock keeps the workspace from being parked under the send, which is refused when it does not get the lock
  - While a merge starts or runs the send is refused (`MergeUnderway`)
  - After a landing it takes the place of the turn that would wake the agent for its planned work or report
- The output of every `!` run since the last send (`lib.thread_shell`) goes before the text, once
- A text opening with `/skill:<name>` of the user's skill library gets the skill itself, before everything else: the
  transcript folds a skill only at a message's start. A name the library lacks goes out as typed, the harness may know it
- When the engine refuses the send, conflict and `!` output count as not told and go with the next one
- Failures escape as the engine's and the factory's own exceptions
"""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

from lib import engine, thread_shell, thread_workspaces
from lib.thread_ui_parts import ThreadUiParts

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

    from lib.thread_workspaces import ThreadWorkspace, WorkspaceConflict


MERGE_FOLLOWS = (
    "A merge of this session's work follows by itself: after your turn, or once the review under way approved. If this message "
    "objects to it or asks to change the work, call `hold_merge` first. Otherwise only answer: it goes on without you."
)

# A skill call and the request after it.
_SKILL_CALL = re.compile(r"/skill:(\S+)\s*(.*)", re.DOTALL)


async def send(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef] = (),
    mode: engine.SendMode = "prompt",
) -> str:
    """Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn."""
    # Before anything is changed: a library that cannot be read refuses the send.
    skill_block, text = await _expanded_skill(text)
    while (workspace := await _workspace_for_message(pool, thread_id)) is not None:
        async with thread_workspaces.awaited_folder_lock(pool, workspace.id) as is_locked:
            if not is_locked:
                raise thread_workspaces.WorkspaceEnded("This session's folder is in use. Send again in a moment.")
            # Parked between the read and the lock: the message goes on in the workspace that follows.
            if await thread_workspaces.is_bound_to_open(pool, thread_id, workspace.id):
                return await _send_in_folder(pool, thread_id, text, images, mode, workspace, skill_block=skill_block)
    return await _send_in_folder(pool, thread_id, text, images, mode, None, skill_block=skill_block)


async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage:
    """A message still waiting, taken off the queue, to be changed and sent again: without the merge note `send` adds anew.

    The engine ends the message's turn as interrupted, so a merge that waited for it waits for the thread's latest turn.
    """
    turn = None
    # Paused before the message is taken: the merge must not read its turn's end as the agent's.
    is_merge_to_follow = await thread_workspaces.pause_merge(pool, thread_id)
    try:
        # Read before too: once the message is off the queue, a failure would lose it.
        latest_turn = await engine.latest_turn(thread_id) if is_merge_to_follow else None
        message = await engine.take_back_pending(thread_id, message_id)
        turn = latest_turn
    finally:
        await thread_workspaces.resume_merge(pool, thread_id, turn)
    return message.model_copy(update={"text": without_merge_note(message.text)})


def without_merge_note(text: str) -> str:
    """A sent message as the user knows it, without the note on the merge that follows."""
    return text.removesuffix(f"\n\n{MERGE_FOLLOWS}")


async def _workspace_for_message(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """The workspace the message's turn runs in; the turn planned after a landing is called off."""
    # Dropped also when the send is refused: the user may object to the planned work.
    await thread_workspaces.drop_planned_turn(pool, thread_id)
    try:
        return await thread_workspaces.workspace_for_turn(pool, thread_id)
    finally:  # again: this send may have been the first to notice the landing
        await thread_workspaces.drop_planned_turn(pool, thread_id)


async def _send_in_folder(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef],
    mode: engine.SendMode,
    workspace: ThreadWorkspace | None,
    *,
    skill_block: str | None,
) -> str:
    """Sync the thread's workspace, if any, and send; under the folder's lock no other sync starts before the turn does."""
    is_moved = workspace is not None and await thread_workspaces.is_continuation_untold(pool, thread_id, workspace)
    conflict = None if workspace is None else await _conflict_to_tell(pool, thread_id, workspace)
    ui_parts = ThreadUiParts(pool)
    shell_context = await asyncio.to_thread(ui_parts.take_pending_context, thread_id)
    message = thread_shell.with_context(shell_context, text)
    if conflict is not None:
        message = f"{thread_workspaces.conflict_message(conflict)}\n\n{message}"
    if workspace is not None and is_moved:
        message = f"{thread_workspaces.continuation_message(workspace)}\n\n{message}"
    if skill_block is not None:
        message = f"{skill_block}\n\n{message}" if message else skill_block
    try:
        turn = await _send_before_merge(pool, thread_id, message, images, mode)
    except Exception:
        taken_call_ids = [part.call_id for part in shell_context]
        await asyncio.to_thread(ui_parts.restore_pending_context, thread_id, taken_call_ids)
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        raise
    if workspace is not None and is_moved:
        await thread_workspaces.mark_continuation_told(pool, thread_id, workspace)
    return turn


async def _send_before_merge(
    pool: ConnectionPool, thread_id: str, message: str, images: Iterable[engine.ImageRef], mode: engine.SendMode
) -> str:
    """Send *message*; a merge that is to follow by itself waits for its turn, and the agent is told how to hold it."""
    turn = None
    try:
        # Paused only now, right before the send: no merge starts in between.
        if await thread_workspaces.pause_merge(pool, thread_id):
            message = f"{message}\n\n{MERGE_FOLLOWS}"
        turn = await engine.send(thread_id, message, images, mode)
    finally:
        await thread_workspaces.resume_merge(pool, thread_id, turn)
    return turn


async def _expanded_skill(text: str) -> tuple[str | None, str]:
    """The skill *text* calls as the block Pi writes for its own skills, and the request after the call; else None and *text*."""
    call = _SKILL_CALL.fullmatch(text.strip())
    skill = None if call is None else await engine.skill(call[1])
    if call is None or skill is None:
        return None, text
    header = f'<skill name="{skill.name}" location="{skill.path}">\nReferences are relative to {skill.directory}.'
    return f"{header}\n\n{skill.content}\n</skill>", call[2]


async def _conflict_to_tell(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> WorkspaceConflict | None:
    """Sync the workspace of a thread about to start a turn; the conflict its agent was not told yet."""
    summary = await engine.get_thread(thread_id)
    if summary.status not in engine.TURN_STARTING_STATUSES:
        return None
    return await thread_workspaces.conflict_to_tell(pool, thread_id, workspace)
