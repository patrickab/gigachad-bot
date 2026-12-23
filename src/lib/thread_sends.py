"""A message to an agent thread with everything gigachad does before its turn: the one way to send for user and backend.

- Used by `POST /api/threads/{id}/send` (`backend.routes.threads`) and the fix of a failed landing
  (`lib.workspace_follow_ups`); a send that must not sync the workspace first (the review's brief) uses `lib.engine`
- A thread in a factory workspace (`lib.thread_workspaces`): a landed one is replaced by a fresh one, and a note of
  that leads the text until one send with it succeeded; a released one refuses the send (`WorkspaceEnded`); an open one
  is synced with its target when the message starts a turn, and a conflict not told yet leads the text
  - No sync while the thread runs: a merge would change the folder under the running turn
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


async def send(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef] = (),
    mode: engine.SendMode = "prompt",
    *,
    continue_after_landing: bool = True,
) -> str:
    """Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn.

    Without *continue_after_landing* a landed workspace refuses the send like a released one.
    """
    workspace_of_turn = thread_workspaces.workspace_for_turn if continue_after_landing else thread_workspaces.running_workspace_of
    workspace = await workspace_of_turn(pool, thread_id)
    is_moved = workspace is not None and await thread_workspaces.is_continuation_untold(pool, thread_id, workspace)
    conflict = None if workspace is None else await _conflict_to_tell(pool, thread_id, workspace)
    ui_parts = ThreadUiParts(pool)
    shell_context = await asyncio.to_thread(ui_parts.take_pending_context, thread_id)
    message = thread_shell.with_context(shell_context, text)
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
