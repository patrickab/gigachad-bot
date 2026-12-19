-- Secrets an agent thread asked the user for; written only by `lib/thread_secrets.py`.
-- Holds references (`bw://`, `op://`) only, never a secret value: the value is fetched from the CLI when resolved.
CREATE TABLE thread_secret_requests (
    request_id text PRIMARY KEY,
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    name text NOT NULL,
    purpose text NOT NULL,
    state text NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'answered', 'declined')),
    reference text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    settled_at timestamptz,
    CHECK ((state = 'answered') = (reference IS NOT NULL)),
    CHECK ((state = 'open') = (settled_at IS NULL))
);

CREATE INDEX thread_secret_requests_open ON thread_secret_requests (thread_id, created_at) WHERE state = 'open';
