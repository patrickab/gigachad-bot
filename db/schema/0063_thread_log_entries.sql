-- What a session's agent told the user about its work, one row per report; the newest row heads the
-- session's briefing. Written only by `threads/session_log.py`.
CREATE TABLE thread_log_entries (
    seq bigserial PRIMARY KEY,
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    at timestamptz NOT NULL DEFAULT now(),
    status text NOT NULL,
    done text NOT NULL,
    -- When the user next wrote to the session: from then on the report is no news to them.
    answered_at timestamptz
);
CREATE INDEX thread_log_entries_thread ON thread_log_entries (thread_id, seq DESC);

-- The decisions a session's agent left to the user, by their reference point in the chat, such as `D4`.
-- Open until `answered_at` is set. Written only by `threads/session_log.py`.
CREATE TABLE thread_decisions (
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    code text NOT NULL,
    question text NOT NULL,
    background text NOT NULL,
    options jsonb NOT NULL,
    recommendation text NOT NULL,
    -- The factory record it belongs to, such as `plan-3`, empty without one.
    about text NOT NULL,
    asked_at timestamptz NOT NULL DEFAULT now(),
    answer text NOT NULL DEFAULT '',
    answered_at timestamptz,
    PRIMARY KEY (thread_id, code)
);
