-- The history of a session in topics: what the user reads of it once they have seen the reports. The agent rewrites
-- a topic's few lines with each report on it. Written only by `threads/session_log.py`.
CREATE TABLE thread_topics (
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    title text NOT NULL,
    history jsonb NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (thread_id, title)
);

-- The `title` of the topic a report or decision belongs to, empty for those from before the topics.
ALTER TABLE thread_log_entries ADD COLUMN topic text NOT NULL DEFAULT '';
ALTER TABLE thread_decisions ADD COLUMN topic text NOT NULL DEFAULT '';

-- Set while the agent does not know yet that the user rejected the decision: their next message tells it.
ALTER TABLE thread_decisions ADD COLUMN is_rejection_untold boolean NOT NULL DEFAULT false;
