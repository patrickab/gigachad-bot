-- Sessions an agent session started to work for it. Written only by `threads/child_sessions.py`.
CREATE TABLE child_sessions (
    -- No reference: a deleted child stays until its parent was told.
    thread_id text PRIMARY KEY,
    parent_thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    title text NOT NULL,
    -- The turn of the parent's last message, whose result it still waits for; NULL once it was told the result.
    awaited_turn_id text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX child_sessions_parent ON child_sessions (parent_thread_id, created_at);
