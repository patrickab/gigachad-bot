-- Factory agent sessions (coder, scout, reviewer, …) imported as engine threads: kept for later analysis, hidden from lists.
-- Written only by `lib/thread_owners.py`. Thread list routes leave these threads out; they stay readable by id.
-- `session_file` is the factory's original session file, the key that makes a rerun of the import skip it.
CREATE TABLE thread_factory_sessions (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    session_file text NOT NULL UNIQUE,
    role text NOT NULL,
    caller_kind text NOT NULL,
    caller_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX thread_factory_sessions_caller ON thread_factory_sessions (caller_kind, caller_id);
