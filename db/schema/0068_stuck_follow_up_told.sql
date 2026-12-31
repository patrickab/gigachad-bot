-- The follow-up or worktree request, as it was stored, whose repeated failure the user was told of; NULL once a step
-- succeeds. All backend workers try the same step, and one of them tells.
ALTER TABLE thread_workspaces ADD COLUMN told_stuck_step jsonb;
