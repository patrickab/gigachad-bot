-- How far a continuable import's engine copy follows its original file. Written only by `lib/thread_imports.py`.
-- `synced_last_entry`: the original file's last entry time the engine copy is known to hold, set at import and advanced
-- by the session sweep's resync (or its conflict refusal); NULL on imports made before, which get one resync.
ALTER TABLE imported_threads ADD COLUMN synced_last_entry text;
