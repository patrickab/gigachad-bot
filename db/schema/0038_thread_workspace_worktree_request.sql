-- The change a reading agent asked a worktree for (contract reading-session), carried out by `lib/workspace_follow_ups.py`
-- once the thread is idle; NULL while none is pending. Beside `follow_up`, which a merge still under way occupies.
-- Shape: `WorktreeRequest` of `lib/thread_workspaces.py`, its only writer.
ALTER TABLE thread_workspaces ADD COLUMN worktree_request jsonb;

CREATE INDEX thread_workspaces_worktree_request ON thread_workspaces (thread_id) WHERE worktree_request IS NOT NULL;
