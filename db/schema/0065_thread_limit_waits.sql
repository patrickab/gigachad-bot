-- Threads whose last turn failed on a used-up usage limit and that go on by themselves once there is quota again.
-- Written only by `threads/limit_resumes.py`.
CREATE TABLE thread_limit_waits (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    -- The failed turn. A later one that fails on a limit too replaces it, any other ends the wait.
    turn_id text NOT NULL,
    provider text NOT NULL,
    noted_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
