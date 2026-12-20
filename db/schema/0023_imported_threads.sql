-- Threads made from old Pi and OMP session files (contract imported-threads). Written only by `lib/thread_imports.py`.
-- `continuable`: the engine holds the thread; otherwise gigachad serves it read-only from `path`, the original file.
-- `history_end_item_id`: the last engine item of the engine's projection of the old history, hidden from its items.
-- `archived`: the read-only thread's archived state; continuable threads archive in the engine.
CREATE TABLE imported_threads (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    source text NOT NULL CHECK (source IN ('pi', 'omp')),
    path text NOT NULL UNIQUE,
    continuable boolean NOT NULL,
    history_end_item_id text,
    archived boolean NOT NULL DEFAULT false,
    imported_at timestamptz NOT NULL DEFAULT now()
);
