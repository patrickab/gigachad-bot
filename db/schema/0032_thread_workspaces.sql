-- The factory workspace each agent thread works in (contract thread-workspaces). Written only by
-- `lib/thread_workspaces.py`. Forks and side questions of a workspace thread get a row of their own naming the same
-- workspace; only the row with `is_opener` (the thread the workspace was opened for) releases it.
-- `ended_state` is NULL until the thread was told its workspace ended (`landed`, `released`): the one update setting
-- it wins the thread's single transcript notice. `told_conflict` is the conflict last told to the thread's agent
-- (`{files, target}`, files sorted), NULL once a sync reports none. `title`, `repo`, `branch` and `target` are the
-- workspace's as opened: they describe it once the factory no longer knows it.
CREATE TABLE thread_workspaces (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    workspace_id text NOT NULL,
    is_opener boolean NOT NULL,
    title text NOT NULL,
    repo text NOT NULL,
    branch text NOT NULL,
    target text NOT NULL,
    ended_state text,
    told_conflict jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
