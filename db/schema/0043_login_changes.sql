-- When each synced Pi login of this machine last changed (`lib/login_sync.py`): the newest wins on every host.
-- digest: of the login, NULL once it was removed. The login itself stays in Pi's `auth.json`, never here.
CREATE TABLE login_changes (
    provider text PRIMARY KEY,
    digest text,
    changed_at timestamptz NOT NULL
);
