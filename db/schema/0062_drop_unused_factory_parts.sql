-- The factory keeps its repositories and tasks itself. A table that still holds rows stays, so none is lost.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM factory_tasks) THEN
        DROP TABLE factory_tasks;
        IF NOT EXISTS (SELECT FROM factory_repo_settings) THEN
            DROP TABLE factory_repo_settings;
        END IF;
    END IF;
END
$$;

-- Columns nothing reads or writes. `thread_factory_sessions` keeps its `thread_id`, which hides imported factory sessions.
ALTER TABLE thread_factory_sessions
    DROP COLUMN session_file,
    DROP COLUMN role,
    DROP COLUMN caller_kind,
    DROP COLUMN caller_id,
    DROP COLUMN created_at;
ALTER TABLE thread_workspaces DROP COLUMN merge_call_off_untold;
ALTER TABLE thread_ui_parts DROP COLUMN tool_call_id;
ALTER TABLE devices DROP COLUMN label;
