-- What the backend still does by itself after a click on Review (contract workspace-follow-ups), on the row of the thread
-- that clicked; NULL while nothing is pending. Shape: `PendingFollowUp` of `lib/thread_workspaces.py`, its only writer.
-- `lib/workspace_follow_ups.py` carries it on. The unique index allows one per workspace, whichever of its threads clicked.
ALTER TABLE thread_workspaces ADD COLUMN follow_up jsonb;

CREATE UNIQUE INDEX thread_workspaces_follow_up ON thread_workspaces (workspace_id) WHERE follow_up IS NOT NULL;
