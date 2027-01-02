-- The turn the agent planned for after a merge that failed (`wake_notes` and `wakes_in_new_worktree` of its `follow_up`), for
-- the next merge to take over; NULL when none was planned, and again once a merge was held, a new review started or the
-- workspace ended.
ALTER TABLE thread_workspaces ADD COLUMN failed_merge_plan jsonb;
