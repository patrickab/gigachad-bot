-- The Pi tab's /btw side questions: each is a hidden fork of a thread (contract thread-tab-parts, "Side-question threads").
-- Written only by `lib/thread_owners.py`. Thread list routes leave these threads out; they stay readable by id.
-- `parent_thread_id` has no foreign key: deleting the parent must not drop the record, which would unhide the fork.
CREATE TABLE thread_side_questions (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    parent_thread_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX thread_side_questions_parent ON thread_side_questions (parent_thread_id, created_at);
