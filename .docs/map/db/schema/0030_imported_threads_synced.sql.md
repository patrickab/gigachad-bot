# `db/schema/0030_imported_threads_synced.sql`

Adds synced_last_entry to imported_threads: how far an engine copy follows its original file.

Set at import and advanced by the session sweep's resync (t3 only); also read by thread_imports.hidden_original_ids to keep an original listed once it got entries after the last sync.

Consumes:
- imported_threads

Provides:
- imported_threads.synced_last_entry text NULL

Invariants:
- NULL means 'counts as synced' for hidden_original_ids and 'one resync due' for the sweep

## Directory

- [`db/schema/`](../schema.md)
