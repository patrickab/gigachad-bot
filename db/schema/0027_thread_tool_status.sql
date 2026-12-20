-- Status lines tool servers set on agent threads (pi-host's tool-server `status` items), written only by
-- `lib/thread_tool_status.py`. One row per line: the latest text per (thread, server, key); a cleared line has no row.
CREATE TABLE thread_tool_status (
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    server text NOT NULL,
    key text NOT NULL,
    text text NOT NULL,
    at timestamptz NOT NULL,
    PRIMARY KEY (thread_id, server, key)
);
