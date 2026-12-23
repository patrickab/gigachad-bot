"""A user's message to an agent thread with everything gigachad does before its turn.

- Used by `POST /api/threads/{id}/send` (`backend.routes.threads`). What the backend itself has to say to an agent is no
  user message: `engine.inject`
- A thread in a factory workspace (`lib.thread_workspaces`): a landed one is replaced by a fresh one, and a note of
  that leads the text until one send with it succeeded; a released one refuses the send (`WorkspaceEnded`); an open one
  is synced with its target when the message starts a turn, and a conflict not told yet leads the text
  - No sync while the thread runs: a merge would change the folder under the running turn
  - The message calls off a merge that did not start yet, and a note of that leads the text until one send succeeded
  - While a merge starts or runs the send is refused (`MergeUnderway`)
- The output of every `!` run since the last send (`lib.thread_shell`) goes before the text, once
- When the engine refuses the send, conflict and `!` output count as not told and go with the next one
- Failures escape as the engine's and the factory's own exceptions
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from lib import engine, thread_shell, thread_workspaces
from lib.thread_ui_parts import ThreadUiParts

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

    from lib.thread_workspaces import ThreadWorkspace, WorkspaceConflict


MERGE_CALLED_OFF = (
    "This message called off the merge that was to follow by itself. A review under way goes on, its result reaches you. Start "
    "the merge again only if the user still wants it."
)


async def send(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef] = (),
    mode: engine.SendMode = "prompt",
) -> str:
    """Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn."""
    # First: once the message is on its way, the merge must not start any more.
    is_merge_called_off = await thread_workspaces.note_user_message(pool, thread_id)
    workspace = await thread_workspaces.workspace_for_turn(pool, thread_id)
    is_moved = workspace is not None and await thread_workspaces.is_continuation_untold(pool, thread_id, workspace)
    conflict = None if workspace is None else await _conflict_to_tell(pool, thread_id, workspace)
    ui_parts = ThreadUiParts(pool)
    shell_context = await asyncio.to_thread(ui_parts.take_pending_context, thread_id)
    message = thread_shell.with_context(shell_context, text)
    if is_merge_called_off:
        message = f"{MERGE_CALLED_OFF}\n\n{message}"
    if conflict is not None:
        message = f"{thread_workspaces.conflict_message(conflict)}\n\n{message}"
    if workspace is not None and is_moved:
        message = f"{thread_workspaces.continuation_message(workspace)}\n\n{message}"
    try:
        turn = await engine.send(thread_id, message, images, mode)
    except Exception:
        taken_call_ids = [part.call_id for part in shell_context]
        await asyncio.to_thread(ui_parts.restore_pending_context, thread_id, taken_call_ids)
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id, conflict)
        raise
    if is_merge_called_off:
        await thread_workspaces.mark_merge_call_off_told(pool, thread_id)
    if workspace is not None and is_moved:
        await thread_workspaces.mark_continuation_told(pool, thread_id, workspace)
    return turn


async def _conflict_to_tell(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> WorkspaceConflict | None:
    """Sync the workspace of a thread about to start a turn; the conflict its agent was not told yet."""
    summary = await engine.get_thread(thread_id)
    if summary.status not in engine.TURN_STARTING_STATUSES:
        return None
    return await thread_workspaces.conflict_to_tell(pool, thread_id, workspace)
