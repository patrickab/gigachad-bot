"""A user's message or harness command to an agent thread with everything gigachad does before its turn.

- Used by `POST /api/threads/{id}/send` and `/command` (`backend.routes.threads`). What the backend itself has to say to an agent is no
  user message: `engine.inject`
- Where the turn of a thread in a factory workspace runs is `thread_workspaces.place_for_turn`'s decision, which holds it there
  until the turn started; a place that stays in use refuses the send (`WorkspaceEnded`)
  - Reading the main checkout, while the merge starts or runs and after the landing: a note saying so leads the text, and
    the merge goes on as if nothing was sent
  - In the open worktree: it is synced with its target when the message starts a turn, and a conflict not told yet leads
    the text. No sync while the thread runs: a merge would change the folder under the running turn
  - A merge that is to follow by itself waits for the message's turn there, and a note of how to hold it ends the text
  - In a fresh worktree a note of the move leads the text until one send with it succeeded
  - The agent's worktree request goes along with the message that enters the worktree, and is then done
  - After a landing it takes the place of the turn that would wake the agent for its planned work or report
- A harness command can start a turn, so it runs in the same place; after a release it is refused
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

    from lib.thread_workspaces import TurnPlace, WorktreeRequest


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
    async with thread_workspaces.place_for_turn(pool, thread_id, "message") as place:
        return await _send_from(place, pool, thread_id, text, images, mode, skill_block=skill_block)


<<<<<<< 2100459f94d7917b4b985af05a6b0eafe405d985
async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> None:
    """Run harness command *name* where the thread's next turn belongs; `WorkspaceEnded` after a release."""
    async with thread_workspaces.place_for_turn(pool, thread_id, "command"):
        await engine.command(thread_id, name, args)
=======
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
>>>>>>> 607c723ba7a021a54e66966f5c52fbe8d026466a


async def _send_from(
    place: TurnPlace | None,
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef],
    mode: engine.SendMode,
    *,
    skill_block: str | None,
) -> str:
    """Send with the notes of the *place* the turn runs in, None for a thread without a workspace; its worktree is synced first."""
    worktree = None if place is None or place.is_reading else place
    is_moved = worktree is not None and await thread_workspaces.is_continuation_untold(pool, thread_id, worktree.workspace)
    # Under the folder's lock no other sync starts before the turn does.
    is_to_sync = worktree is not None and not worktree.is_running
    conflict = await thread_workspaces.conflict_to_tell(pool, thread_id, worktree.workspace) if is_to_sync else None
    ui_parts = ThreadUiParts(pool)
    shell_context = await asyncio.to_thread(ui_parts.take_pending_context, thread_id)
    message = thread_shell.with_context(shell_context, text)
    if conflict is not None:
        message = f"{thread_workspaces.conflict_message(conflict)}\n\n{message}"
    if place is not None and place.request is not None:
        message = f"{_request_message(place.request)}\n\n{message}"
    if place is not None and place.is_reading:
        message = f"{thread_workspaces.reading_message(place)}\n\n{message}"
    elif is_moved:
        message = f"{thread_workspaces.continuation_message(worktree.workspace)}\n\n{message}"
    elif worktree is not None and worktree.is_moved_back:
        message = f"{thread_workspaces.returned_message(worktree.workspace)}\n\n{message}"
    if skill_block is not None:
        message = f"{skill_block}\n\n{message}" if message else skill_block
    try:
        if worktree is None:
            turn = await engine.send(thread_id, message, images, mode)
        else:
            turn = await _send_before_merge(pool, thread_id, message, images, mode)
    except Exception:
        taken_call_ids = [part.call_id for part in shell_context]
        await asyncio.to_thread(ui_parts.restore_pending_context, thread_id, taken_call_ids)
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        raise
    if is_moved:
        await thread_workspaces.mark_continuation_told(pool, thread_id, worktree.workspace)
    if place is not None and place.request is not None:
        await thread_workspaces.drop_worktree_request(pool, thread_id)
    return turn


def _request_message(request: WorktreeRequest) -> str:
    return (
        f"You asked for a worktree for this task, which you can work on now:\n\n{request.task}\n\n"
        "The user wrote the following since; where it differs from the task, it counts:"
    )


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

