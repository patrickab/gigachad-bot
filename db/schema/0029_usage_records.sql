-- Token and cost usage read from every harness's session files (Pi, OMP, Claude Code, Codex): the usage dashboard's data.
-- Written only by `lib/usage_report.py`'s refresh; reports read `usage_daily` alone.

-- One row per session file read: parsed again once its size, mtime or the parser version changes.
CREATE TABLE usage_files (
    path text PRIMARY KEY,
    mtime_ns bigint NOT NULL,
    size bigint NOT NULL,
    parser_version integer NOT NULL
);

-- One row per model request in a file, priced when it was parsed. One request can sit in several files (an imported
-- thread's engine copy repeats its original): `usage_daily` counts each `entry_key` once.
CREATE TABLE usage_records (
    path text NOT NULL REFERENCES usage_files(path) ON DELETE CASCADE,
    entry_key text NOT NULL,
    at timestamptz NOT NULL,
    provider text NOT NULL,
    model text NOT NULL,
    project text NOT NULL,
    session_id text NOT NULL,
    input_tokens bigint NOT NULL,
    output_tokens bigint NOT NULL,
    cache_read_tokens bigint NOT NULL,
    cache_write_tokens bigint NOT NULL,
    reasoning_tokens bigint NOT NULL,
    cost double precision NOT NULL,
    -- provider_reported: the harness wrote the cost; model_priced: priced from the rate table; unpriced: cost 0.
    cost_quality text NOT NULL CHECK (cost_quality IN ('provider_reported', 'model_priced', 'unpriced')),
    cache_savings double precision NOT NULL,
    PRIMARY KEY (path, entry_key)
);

CREATE INDEX usage_records_at ON usage_records (at);

-- Deduplicated requests summed per local day and session: the refresh rebuilds only the days whose files changed.
CREATE TABLE usage_daily (
    day date NOT NULL,
    provider text NOT NULL,
    model text NOT NULL,
    project text NOT NULL,
    session_id text NOT NULL,
    requests integer NOT NULL,
    input_tokens bigint NOT NULL,
    output_tokens bigint NOT NULL,
    cache_read_tokens bigint NOT NULL,
    cache_write_tokens bigint NOT NULL,
    reasoning_tokens bigint NOT NULL,
    cost double precision NOT NULL,
    reported_cost double precision NOT NULL,
    unpriced_tokens bigint NOT NULL,
    cache_savings double precision NOT NULL,
    PRIMARY KEY (day, provider, model, project, session_id)
);
