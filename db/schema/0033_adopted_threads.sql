-- Sessions the Pi engine listed that no user owned, made threads of the owner login. Written only by `lib/thread_owners.py`.
-- Adoption copies nothing: back on t3, an adopted session's file is offered and swept for import like any terminal session.
CREATE TABLE adopted_threads (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    adopted_at timestamptz NOT NULL DEFAULT now()
);
