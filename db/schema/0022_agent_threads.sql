-- The one owner of each agent thread; the engine knows nothing of users. Written only by `lib/thread_owners.py`.
-- `clock_timestamp()`, not `now()`: threads registered in one transaction still sort newest first.
CREATE TABLE agent_threads (
    thread_id text PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE INDEX agent_threads_user_created ON agent_threads (user_id, created_at DESC);
