-- When the owner last read the thread: one that changed since is unread, and the inbox keeps a read one for 8 hours from then.
-- Existing threads count as read 8 hours ago, so that neither all of them show as unread nor all as just read.
ALTER TABLE agent_threads ADD COLUMN read_at timestamptz NOT NULL DEFAULT now() - interval '8 hours';
-- A new thread has nothing unread yet.
ALTER TABLE agent_threads ALTER COLUMN read_at SET DEFAULT clock_timestamp();
