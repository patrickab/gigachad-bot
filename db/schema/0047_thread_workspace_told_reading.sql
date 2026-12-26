-- What a thread's agent was last told of reading the main checkout (contract reading-session): the workspace and how its
-- merge stood, so that it is told once and not with every message. NULL when it was told nothing since it last left its worktree.
-- Written only by `lib/threads/thread_workspaces.py`.
ALTER TABLE thread_workspaces ADD COLUMN told_reading text;
