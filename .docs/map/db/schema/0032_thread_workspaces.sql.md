# `db/schema/0032_thread_workspaces.sql`

Links each agent thread to the factory workspace (a branch in its own worktree) it works in.

Copies and side questions of a thread share its workspace, each with a row of its own. The row also remembers what the thread was already told about its workspace, so a notice is not repeated.

Consumes:
- The owner row of 0022_agent_threads.sql
- Workspaces opened by the agent factory

Provides:
- The workspace's title, repository and target as opened and its branch, which follows a rename, for when the factory no longer knows it

Invariants:
- Of the threads sharing a workspace, only deleting or archiving the one it was opened for releases it; the backend also releases a workspace nobody has used for a while
- The one update that sets the ended state wins the right to post the thread's single notice; when posting fails the state is emptied again and a later read retries
- Written only by the thread workspaces library

Facts:
- The ended state means the thread was told, not that the workspace ended: until then it is empty
- The last told conflict is cleared once a sync reports none, so the same conflict later is told again

## Directory

- [`db/schema/`](../schema.md)
