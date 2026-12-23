# `db/schema/0023_imported_threads.sql`

Table of threads made from old Pi/OMP session files, continuable or read-only.

Written only by lib/thread_imports.py. Continuable rows name an engine thread; read-only rows (thread id pi-import:<sessionId>) have no engine thread and are served from `path`. Rows cascade with agent_threads.

Consumes:
- agent_threads(thread_id)

Provides:
- imported_threads(thread_id, source, path UNIQUE, continuable, history_end_item_id, archived, imported_at)

Invariants:
- path is unique, so one file is one import

## Directory

- [`db/schema/`](../schema.md)
