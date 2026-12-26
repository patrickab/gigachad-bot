-- What a ready spare's process was started with (`lib/threads/spare_threads.py`): a claim compares it with now.
ALTER TABLE thread_spares
    ADD COLUMN asks_worktree boolean NOT NULL DEFAULT false,
    -- Hash of the instruction files in the thread's folder. '' fits no folder.
    ADD COLUMN instructions text NOT NULL DEFAULT '';
