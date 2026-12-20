-- Long tool output for people, never model context: pi-host's UI-only parts of agent threads, written only by
-- `lib/thread_ui_parts.py`. Tools mask secrets before a part reaches here. `seq` keeps parts of one instant in order.
CREATE TABLE thread_ui_parts (
    seq bigserial PRIMARY KEY,
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    call_id text NOT NULL,
    tool text NOT NULL,
    tool_call_id text,
    at timestamptz NOT NULL,
    content jsonb NOT NULL
);

CREATE INDEX thread_ui_parts_thread_at ON thread_ui_parts (thread_id, at, seq);
