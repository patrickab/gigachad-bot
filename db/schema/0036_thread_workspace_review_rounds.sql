-- Reviews the thread's agent started since the user last had a say (contract workspace-follow-ups): the backend refuses
-- more than `lib/thread_workspaces.py` allows, so a review and fix loop always returns to the user.
ALTER TABLE thread_workspaces ADD COLUMN review_rounds integer NOT NULL DEFAULT 0;
-- A follow-up that waits for a brief: the backend no longer asks for one, the agent hands it over with its review.
UPDATE thread_workspaces SET follow_up = NULL WHERE follow_up->>'kind' = 'brief';
