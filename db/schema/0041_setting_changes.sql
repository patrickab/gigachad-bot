-- When each synced setting last changed, for the exchange between the user's hosts (`lib/settings_sync.py`, the only writer).
-- `digest` is that of the value last seen here, null once it was removed: a value that differs from it changed since.
CREATE TABLE setting_changes (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name text NOT NULL,
    digest text,
    changed_at timestamptz NOT NULL,
    PRIMARY KEY (user_id, name)
);
