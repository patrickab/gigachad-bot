-- Pending follow-ups and worktree requests under the field names of their models in
-- `lib/threads/workspace_follow_up_store.py`. One that is pending while this is deployed continues where it was: unread,
-- it would stop the follow-ups of every thread. A key without a value is left out, which the models read as their default.
UPDATE thread_workspaces
SET follow_up = (follow_up - '{attempt,after_merge,new_worktree}'::text[]) || jsonb_strip_nulls(jsonb_build_object(
    CASE follow_up->>'kind' WHEN 'review' THEN 'review_number' WHEN 'fix' THEN 'fix_attempt' ELSE 'used_tries' END,
    follow_up->'attempt',
    'wake_notes', follow_up->'after_merge',
    'wakes_in_new_worktree', follow_up->'new_worktree'
))
WHERE follow_up IS NOT NULL;

UPDATE thread_workspaces
SET worktree_request = (worktree_request - 'attempt')
    || jsonb_strip_nulls(jsonb_build_object('used_tries', worktree_request->'attempt'))
WHERE worktree_request IS NOT NULL;
