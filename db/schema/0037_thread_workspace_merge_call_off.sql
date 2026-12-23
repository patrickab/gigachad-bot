-- True from the moment a user's message called off a merge until a message that says so reached the thread's agent
-- (contract workspace-follow-ups): the agent was told that the merge starts by itself.
-- Written only by `lib/thread_workspaces.py`.
ALTER TABLE thread_workspaces ADD COLUMN merge_call_off_untold boolean NOT NULL DEFAULT false;
