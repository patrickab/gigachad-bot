-- Each agent thread's configuration record (contract thread-config): its role name and its deviations from the
-- places' defaults, which pi-host resolves before every turn. Written only by `lib/thread_configs.py`.
-- `deviations` is stored verbatim: `{}` follows the defaults; keys harness, model, thinking, hide.tools.
CREATE TABLE thread_configs (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    role text NOT NULL,
    deviations jsonb NOT NULL DEFAULT '{}',
    updated_at timestamptz NOT NULL DEFAULT now()
);
