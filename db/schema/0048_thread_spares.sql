-- Threads prepared ahead of use, so that a new one starts at once. Written only by `lib/threads/spare_threads.py` and
-- `lib/threads/thread_owners.py`.

-- Where each user starts threads: the places worth a spare. '' stands for no branch or agent.
CREATE TABLE thread_start_places (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    cwd text NOT NULL,
    branch text NOT NULL,
    role text NOT NULL,
    agent text NOT NULL,
    model jsonb,
    last_used_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, cwd, branch, role, agent)
);

-- A row hides its thread from every list. Not ready: being prepared, claimed or given up.
CREATE TABLE thread_spares (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    cwd text NOT NULL,
    branch text NOT NULL,
    role text NOT NULL,
    agent text NOT NULL,
    model jsonb,
    is_ready boolean NOT NULL DEFAULT false,
    changed_at timestamptz NOT NULL DEFAULT now()
);
