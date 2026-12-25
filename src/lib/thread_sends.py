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
- When the engine refuses the send, conflict and `!` output count as not told and go with the next one; so does the `!`
  output of a message taken back before the agent read it
- Send and take-back hold the thread's continuation lock while they pause a merge, so that a paused merge without the lock
  is known to have lost its worker (`lib.workspace_follow_ups`)
- Failures escape as the engine's and the factory's own exceptions
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

import psycopg

from lib import engine, thread_shell, thread_workspaces
from lib.thread_ui_parts import ThreadUiParts

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

    from lib.thread_ui_parts import UiPart
    from lib.thread_workspaces import TurnPlace, WorktreeRequest


log = logging.getLogger(__name__)

MERGE_FOLLOWS = (
    "A merge of this session's work follows by itself: after your turn, or once the review under way approved. If this message "
    "objects to it or asks to change the work, call `hold_merge` first. Otherwise only answer: it goes on without you."
)

# A skill call and the request after it.
_SKILL_CALL = re.compile(r"/skill:(\S+)\s*(.*)", re.DOTALL)

_SKILL_END = re.compile(r"</skill>\n\n")

# `thread_workspaces.reading_message` where `_send_from` puts it: first, or after the skill block.
_READING_NOTE = re.compile(
    r"(\A|</skill>\n\n)You are in the repository's main checkout `[^\n]+call `request_worktree` with the task\.(?:\n\n|\Z)"
)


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


async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> None:
    """Run harness command *name* where the thread's next turn belongs; `WorkspaceEnded` after a release."""
    async with thread_workspaces.place_for_turn(pool, thread_id, "command"):
        await engine.command(thread_id, name, args)


async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage:
    """A message still waiting, taken off the queue, to be changed and sent again: without what `send` adds anew.

    The `!` output that went with it goes with the next send, also when the message is dropped.

    The engine ends the message's turn as interrupted, so a merge that waited for it waits for the thread's latest turn.
    A merge never waits for the message of a reading session, and goes on as it was.
    `SessionBusy`, with the message still waiting, while another send is at work.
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
    finally:
        try:
            await thread_workspaces.resume_merge(pool, thread_id, turn)
        except psycopg.Error:
            if message is None:
                raise
            log.exception("the merge of thread %s was not resumed after message %s was taken back", thread_id, message_id)
    return message.model_copy(update={"text": text})


async def typed_texts(pool: ConnectionPool, thread_id: str, texts: list[str]) -> list[str]:
    """Messages sent to a running turn as the user knows them, without the notes and the `!` output `send` added."""
    # Reading every output the thread ever sent is worth it only for a message that may hold one.
    is_context_likely = any(thread_shell.may_hold_context(text) for text in texts)
    told_parts = await asyncio.to_thread(ThreadUiParts(pool).told_context, thread_id) if is_context_likely else []
    return [_split_sent(told_parts, text)[1] for text in texts]


def _split_sent(told_parts: list[UiPart], message: str) -> tuple[list[UiPart], str]:
    """The parts that went with a message to a running turn, and its text without the notes on the reading session or the merge."""
    text = _READING_NOTE.sub(r"\1", message, count=1).removesuffix(f"\n\n{MERGE_FOLLOWS}")
    # `_send_from` puts the parts first, or after the skill block, whose content may hold its own end tag.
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

