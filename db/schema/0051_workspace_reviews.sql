-- Every review of a workspace with what its agent made of the findings (contract workspace-reviews): the factory keeps only
-- the latest one. `ended_at` without a verdict: it broke off. Written only by `lib/threads/workspace_reviews.py`.
CREATE TABLE workspace_reviews (
    workspace_id text NOT NULL,
    number integer NOT NULL,
    -- The session that asked for the review: its deletion removes the round.
    thread_id text NOT NULL REFERENCES agent_threads (thread_id) ON DELETE CASCADE,
    started_at timestamptz NOT NULL DEFAULT now(),
    ended_at timestamptz,
    verdict text,
    findings jsonb NOT NULL DEFAULT '[]',
    digest jsonb,
    fix jsonb,
    fixed_at timestamptz,
    PRIMARY KEY (workspace_id, number)
);
