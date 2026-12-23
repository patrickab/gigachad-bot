-- True from the moment a thread whose work landed was moved to a fresh workspace until a message that says so reached
-- its agent (contract thread-workspaces): the agent's history names the old worktree, which another session may hold.
-- Written only by `lib/thread_workspaces.py`.
ALTER TABLE thread_workspaces ADD COLUMN continuation_untold boolean NOT NULL DEFAULT false;
