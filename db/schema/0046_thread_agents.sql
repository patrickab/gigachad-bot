-- The agent a thread runs as on top of its role (contract thread-agents), fixed when the thread starts:
-- `{"id", "version", "name"}`, version null for an agent read live; NULL is no agent. Written only by
-- `lib/threads/thread_configs.py`.
ALTER TABLE thread_configs ADD COLUMN agent jsonb;
