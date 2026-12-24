# `db/schema/0032_thread_workspaces.sql`

Links each agent thread to the factory workspace (a branch in its own worktree) it works in.

Copies and side questions of a thread share its workspace, each with a row of its own. The row also remembers what the thread was already told about its workspace, so a notice is not repeated.

Consumes:
- The owner row of 0022_agent_threads.sql
- Workspaces opened by the agent factory

Provides:
- The workspace's title, repository, branch and target as opened, for when the factory no longer knows it

Invariants:
- Only the thread the workspace was opened for releases it
- The one update that sets the ended state wins the right to post the thread's single notice
- Written only by the thread workspaces library

Facts:
- The ended state means the thread was told, not that the workspace ended: until then it is empty
- The last told conflict is cleared once a sync reports none, so the same conflict later is told again

## Directory

- [`db/schema/`](../schema.md)
