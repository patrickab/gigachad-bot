-- The base of the schema: creates every table of a new database, grouped by what they serve. Only the steps numbered
-- after it change the schema further. Paths of the code that writes a table are relative to `src/lib/`.

CREATE EXTENSION IF NOT EXISTS pgcrypto;


-- ---------------------------------------------------------------------------------------------------------------------
-- Users and their devices
-- ---------------------------------------------------------------------------------------------------------------------

CREATE TABLE users (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tailscale_login text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- Only the settings the user changed, by setting name (`storage/user_settings.py`): the frontend owns the defaults.
    settings jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE devices (
    id uuid PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    label text,
    last_seen_at timestamptz NOT NULL DEFAULT now()
);


-- ---------------------------------------------------------------------------------------------------------------------
-- What users store
-- ---------------------------------------------------------------------------------------------------------------------

-- `content` is stored uncompressed out of line, here and in `assets`: reading a byte range fetches only the TOAST chunks
-- it covers, and binary writes skip a futile compression attempt.
CREATE TABLE documents (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key text NOT NULL,
    content bytea STORAGE EXTERNAL NOT NULL,
    is_dir boolean NOT NULL DEFAULT false,
    version bigint NOT NULL DEFAULT 1 CHECK (version > 0),
    updated_at timestamptz NOT NULL DEFAULT now(),
    -- Data derived from the content, so that hot reads skip parsing it. Written together with the content and stamped with
    -- the row version it describes; a missing or stale value is derived again on the next read and stored back. The one
    -- exception is `hosts` of a PDF annotation canvas, the host files opened with it: it cannot be rebuilt, and without it
    -- the cleanup deletes annotations still in use.
    meta jsonb,
    -- PDF annotation canvases are keyed by it, so no request hashes a whole file.
    sha256 bytea GENERATED ALWAYS AS (sha256(content)) STORED,
    PRIMARY KEY (user_id, key),
    CHECK (key <> ''),
    CHECK (key !~ '(^|/)\.\.?(/|$)')
);
CREATE INDEX documents_user_prefix_idx ON documents (user_id, key text_pattern_ops);

CREATE TABLE assets (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind text NOT NULL CHECK (kind IN ('upload', 'pdf', 'mineru_markdown', 'mineru_image', 'drawing', 'sandbox')),
    logical_path text NOT NULL,
    content bytea STORAGE EXTERNAL NOT NULL,
    mime text NOT NULL,
    sha256 text NOT NULL,
    size_bytes bigint NOT NULL CHECK (size_bytes >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    version bigint NOT NULL DEFAULT 1 CHECK (version > 0),
    UNIQUE (user_id, logical_path)
);

-- The folders of the host a user mounted.
CREATE TABLE vault_roots (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    path text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, path)
);

-- Folders the user unmounted, which listing threads must not mount again; mounting one by hand deletes its row.
-- Apart from `vault_roots`, so that every reader of that table sees mounted folders only.
-- `path` is the resolved folder. Written only by `host_files/file_roots_repository.py`.
CREATE TABLE removed_mounts (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    path text NOT NULL,
    PRIMARY KEY (user_id, path)
);

-- Orders the fine-grained mutations of canvases several pages edit at once; the canvas itself lies in `documents`.
-- A canvas's revision is its highest logged batch, serialized by the lock on its `documents` row. An accepted batch also
-- writes a `changes` row, whose notification wakes the canvas streams. A repeated `mutation_id` is ignored.
CREATE TABLE canvas_mutations (
    mutation_id uuid PRIMARY KEY,
    user_id uuid NOT NULL,
    canvas_key text NOT NULL,
    revision bigint NOT NULL CHECK (revision > 0),
    position integer NOT NULL CHECK (position >= 0),
    kind text NOT NULL CHECK (kind IN ('upsert', 'delete')),
    entity text NOT NULL CHECK (entity IN ('stroke', 'frame', 'attachment', 'text')),
    entity_id text NOT NULL CHECK (entity_id <> ''),
    value jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- Whether `content/canvas_store.py` may remove the row once it is old. False on rows logged before it removed any.
    is_prunable boolean NOT NULL DEFAULT true,
    CHECK ((kind = 'upsert' AND value IS NOT NULL) OR (kind = 'delete' AND value IS NULL)),
    FOREIGN KEY (user_id, canvas_key) REFERENCES documents (user_id, key) ON UPDATE CASCADE ON DELETE CASCADE
);
CREATE INDEX canvas_mutations_replay_idx ON canvas_mutations (user_id, canvas_key, revision, position);
CREATE INDEX canvas_mutations_prune_idx ON canvas_mutations (user_id, canvas_key, created_at) WHERE is_prunable;

-- Revocable links granting one stored resource of its owner to whoever holds the secret; revoking deletes the row.
-- Only the secret's SHA-256 is stored. What a link allows follows from its resource (`ShareTarget.access` in
-- `content/share_links.py`). Each target column references its resource, so a link follows renames and dies with its
-- resource; a new resource kind adds its own column.
CREATE TABLE share_links (
    secret_hash bytea PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    document_key text,
    asset_path text,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (num_nonnulls(document_key, asset_path) = 1),
    -- One link per resource. NULLs are distinct, so each constraint only binds its own kind.
    UNIQUE (user_id, document_key),
    UNIQUE (user_id, asset_path),
    FOREIGN KEY (user_id, document_key) REFERENCES documents (user_id, key) ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY (user_id, asset_path) REFERENCES assets (user_id, logical_path) ON UPDATE CASCADE ON DELETE CASCADE
);


-- ---------------------------------------------------------------------------------------------------------------------
-- The change log, from which a user's devices learn what to fetch
-- ---------------------------------------------------------------------------------------------------------------------

-- Written only by `UserScope.record` in `storage/changes.py`, in the transaction that makes the change. It also prunes
-- the older rows of the same resource: replay sends only the latest change per resource, deletes included.
CREATE TABLE changes (
    seq bigserial PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    resource_kind text NOT NULL CHECK (resource_kind IN ('document', 'asset', 'vault_root')),
    resource_key text NOT NULL,
    version bigint,
    operation text NOT NULL CHECK (operation IN ('write', 'delete', 'move')),
    device_id uuid REFERENCES devices(id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- On the row a renamed resource leaves behind: the key it moved to, so devices showing the old key follow it.
    moved_to text
);
CREATE INDEX changes_user_seq_idx ON changes (user_id, seq);
CREATE INDEX changes_resource_idx ON changes (user_id, resource_kind, resource_key, seq);

-- Number a user's changes in the order they become visible, so a device that reads on from the last `seq` it saw
-- misses nothing. The number an insert draws is provisional: a long transaction would commit it after a device had
-- already read a higher one. At commit, each row gets its final number and is announced with it.
--
-- The lock per user is held until the commit is visible, so the next transaction to number a change draws a higher one.
-- It is taken at commit, not at the insert: a transaction still waiting for other rows must not hold it, or it deadlocks
-- with one that locked those rows first. For the same reason a transaction records changes of one user only.
--
-- The announcement is metadata only: PostgreSQL caps a NOTIFY payload at 8 kB, far less than a document or an asset
-- takes, so subscribers fetch the resource by its key.
CREATE FUNCTION publish_change() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    published changes%ROWTYPE;
BEGIN
    PERFORM pg_advisory_xact_lock(hashtextextended('gigachad-changes:' || NEW.user_id, 0));

    UPDATE changes SET seq = nextval(pg_get_serial_sequence('changes', 'seq'))
    WHERE seq = NEW.seq
    RETURNING * INTO published;
    -- A later change of the same transaction superseded and pruned this one.
    IF NOT FOUND THEN
        RETURN NULL;
    END IF;

    PERFORM pg_notify(
        'gigachad_changes',
        json_build_object(
            'seq', published.seq,
            'user_id', published.user_id,
            'resource_kind', published.resource_kind,
            'resource_key', published.resource_key,
            'version', published.version,
            'operation', published.operation,
            'device_id', published.device_id,
            'moved_to', published.moved_to
        )::text
    );
    RETURN NULL;
END;
$$;

CREATE CONSTRAINT TRIGGER changes_publish AFTER INSERT ON changes
    DEFERRABLE INITIALLY DEFERRED
    FOR EACH ROW EXECUTE FUNCTION publish_change();


-- ---------------------------------------------------------------------------------------------------------------------
-- Agent threads: who owns them, where they come from, how they run
-- ---------------------------------------------------------------------------------------------------------------------

-- The one owner of each agent thread; the engine knows nothing of users. Written only by `threads/thread_owners.py`.
CREATE TABLE agent_threads (
    thread_id text PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    -- Not `now()`: threads registered in one transaction still sort newest first.
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX agent_threads_user_created ON agent_threads (user_id, created_at DESC);

-- Sessions the Pi engine listed that no user owned, made threads of the owner login. Adoption copies nothing.
-- Written only by `threads/thread_owners.py`.
CREATE TABLE adopted_threads (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    adopted_at timestamptz NOT NULL DEFAULT now()
);

-- Threads that were made from old Pi and OMP session files; none are added any more (`threads/thread_imports.py`).
CREATE TABLE imported_threads (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    source text NOT NULL CHECK (source IN ('pi', 'omp')),
    -- The original session file.
    path text NOT NULL UNIQUE,
    -- True: the engine holds the thread. False: gigachad serves it read-only from `path`.
    continuable boolean NOT NULL,
    -- The last item of the engine's projection of the old history, hidden from the thread's items.
    history_end_item_id text,
    -- Counts for a read-only thread; the engine keeps the state of a continuable one.
    archived boolean NOT NULL DEFAULT false,
    imported_at timestamptz NOT NULL DEFAULT now(),
    -- Time of the original file's last entry that the engine's copy is known to hold, NULL when not known.
    synced_last_entry text
);

-- Factory agent sessions that were imported as threads: a row hides its thread from lists, by id it stays readable.
-- Nothing writes the table any more: the engine hides such sessions itself. `session_file` is the original session file.
CREATE TABLE thread_factory_sessions (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    session_file text NOT NULL UNIQUE,
    role text NOT NULL,
    caller_kind text NOT NULL,
    caller_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX thread_factory_sessions_caller ON thread_factory_sessions (caller_kind, caller_id);

-- The /btw side questions: each is a hidden fork of a thread. Lists leave these threads out, by id they stay readable.
-- `parent_thread_id` has no foreign key: deleting the parent must not drop the record, which would unhide the fork.
-- Written only by `threads/thread_owners.py`.
CREATE TABLE thread_side_questions (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    parent_thread_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX thread_side_questions_parent ON thread_side_questions (parent_thread_id, created_at);

-- Each thread's role and its deviations from the defaults of its place, which genai-host resolves before every turn.
-- Written only by `threads/thread_configs.py`.
CREATE TABLE thread_configs (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    role text NOT NULL,
    -- Stored verbatim, `{}` follows the defaults.
    deviations jsonb NOT NULL DEFAULT '{}',
    updated_at timestamptz NOT NULL DEFAULT now(),
    -- The agent the thread runs as on top of its role, fixed when it starts: `{"id", "version", "name"}`, version null
    -- for an agent read live. NULL is no agent.
    agent jsonb
);

-- Where each user starts threads: the places worth a spare. '' stands for no branch or agent.
-- Written only by `threads/spare_threads.py`.
CREATE TABLE thread_start_places (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    cwd text NOT NULL,
    branch text NOT NULL,
    role text NOT NULL,
    agent text NOT NULL,
    model jsonb,
    last_used_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, cwd, branch, role, agent)
);

-- Threads prepared ahead of use, so that a new one starts at once. A row hides its thread from every list.
-- Written only by `threads/spare_threads.py` and `threads/thread_owners.py`.
CREATE TABLE thread_spares (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    cwd text NOT NULL,
    branch text NOT NULL,
    role text NOT NULL,
    agent text NOT NULL,
    model jsonb,
    -- False: being prepared, claimed or given up.
    is_ready boolean NOT NULL DEFAULT false,
    changed_at timestamptz NOT NULL DEFAULT now(),
    -- What a ready spare's process was started with: a claim compares both with now.
    asks_worktree boolean NOT NULL DEFAULT false,
    -- Hash of the instruction files in the thread's folder. '' fits no folder.
    instructions text NOT NULL DEFAULT ''
);

-- Where agent sessions may start, the same for every user: folders found under the home folder and those added by hand.
-- Requests read this table and never walk the disk. `position` is the order they are listed in.
-- Written only by `threads/repository_index.py`.
CREATE TABLE repositories (
    name text PRIMARY KEY,
    path text NOT NULL,
    position integer NOT NULL
);


-- ---------------------------------------------------------------------------------------------------------------------
-- Agent threads: what people see beside the transcript, and secrets
-- ---------------------------------------------------------------------------------------------------------------------

-- Output of a thread for people. Tools mask secrets before a part reaches here. `seq` keeps parts of one instant in order.
-- Written only by `threads/thread_ui_parts.py`.
CREATE TABLE thread_ui_parts (
    seq bigserial PRIMARY KEY,
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    call_id text NOT NULL,
    tool text NOT NULL,
    tool_call_id text,
    at timestamptz NOT NULL,
    content jsonb NOT NULL
);
CREATE INDEX thread_ui_parts_thread_at ON thread_ui_parts (thread_id, at, seq);

-- Status lines tool servers set on threads: the latest text per (thread, server, key), a cleared line has no row.
-- Written only by `threads/thread_tool_status.py`.
CREATE TABLE thread_tool_status (
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    server text NOT NULL,
    key text NOT NULL,
    text text NOT NULL,
    at timestamptz NOT NULL,
    PRIMARY KEY (thread_id, server, key)
);

-- Secrets a thread asked the user for; written only by `threads/thread_secrets.py`. Never holds a secret value: a
-- reference (`bw://`, `op://`) is resolved at each use, a literal value stays in genai-host's memory.
CREATE TABLE thread_secret_requests (
    request_id text PRIMARY KEY,
    thread_id text NOT NULL REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    name text NOT NULL,
    purpose text NOT NULL,
    state text NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'answered', 'declined')),
    reference text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    settled_at timestamptz,
    answered_by_value boolean NOT NULL DEFAULT false,
    -- An answered row has exactly one of a reference and the by-value mark.
    CONSTRAINT thread_secret_requests_answer_check
        CHECK ((state = 'answered') = ((reference IS NOT NULL) <> answered_by_value)),
    CONSTRAINT thread_secret_requests_check1 CHECK ((state = 'open') = (settled_at IS NULL))
);
CREATE INDEX thread_secret_requests_open ON thread_secret_requests (thread_id, created_at) WHERE state = 'open';


-- ---------------------------------------------------------------------------------------------------------------------
-- Agent threads: their factory workspaces and reviews
-- ---------------------------------------------------------------------------------------------------------------------

-- The factory workspace each thread works in. Forks and side questions of a workspace thread get a row of their own
-- naming the same workspace. Written by `threads/thread_workspaces.py`; `follow_up`, `review_rounds` and
-- `worktree_request` by `threads/workspace_follow_up_store.py`.
CREATE TABLE thread_workspaces (
    thread_id text PRIMARY KEY REFERENCES agent_threads(thread_id) ON DELETE CASCADE,
    workspace_id text NOT NULL,
    -- The thread the workspace was opened for: only it releases the workspace.
    is_opener boolean NOT NULL,
    -- These four describe the workspace once the factory no longer knows it.
    title text NOT NULL,
    repo text NOT NULL,
    branch text NOT NULL,
    target text NOT NULL,
    -- NULL until the thread was told its workspace ended (`landed`, `released`): the one update setting it wins the
    -- thread's single transcript notice.
    ended_state text,
    -- The conflict last told to the thread's agent, NULL once a sync reports none.
    told_conflict jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- What the backend still does by itself after a review or merge was asked for, on the row of the thread it was asked in
    -- (`PendingFollowUp`); NULL while nothing is pending. `threads/workspace_follow_ups.py` carries it on.
    follow_up jsonb,
    -- True from the moment a thread whose work landed was moved to a fresh workspace until a message that says so reached
    -- its agent: the agent's history names the old worktree, which another session may hold.
    continuation_untold boolean NOT NULL DEFAULT false,
    -- Reviews the thread's agent started since the user last had a say: the backend refuses more than a limit, so a
    -- review and fix loop always returns to the user.
    review_rounds integer NOT NULL DEFAULT 0,
    -- No code uses it any more.
    merge_call_off_untold boolean NOT NULL DEFAULT false,
    -- The change a reading agent asked a worktree for (`WorktreeRequest`), carried out once the thread is idle; NULL while
    -- none is pending. Beside `follow_up`, which a merge still under way occupies.
    worktree_request jsonb,
    -- What the thread's agent was last told of reading the main checkout: the workspace and how its merge stood, so that
    -- it is told once and not with every message. NULL when it was told nothing since it last left its worktree, `outdated`
    -- once its conversation may have lost the note, so that it is told again.
    told_reading text
);
-- One follow-up per workspace, whichever of its threads it was asked in.
CREATE UNIQUE INDEX thread_workspaces_follow_up ON thread_workspaces (workspace_id) WHERE follow_up IS NOT NULL;
CREATE INDEX thread_workspaces_worktree_request ON thread_workspaces (thread_id) WHERE worktree_request IS NOT NULL;

-- Every review of a workspace with what its agent made of the findings: the factory keeps only the latest one.
-- `ended_at` without a verdict: it broke off or failed. Written only by `threads/workspace_reviews.py`.
CREATE TABLE workspace_reviews (
    workspace_id text NOT NULL,
    number integer NOT NULL,
    -- The session that asked for the review: its deletion removes the round.
    thread_id text NOT NULL REFERENCES agent_threads (thread_id) ON DELETE CASCADE,
    started_at timestamptz NOT NULL DEFAULT now(),
    ended_at timestamptz,
    verdict text,
    -- All that are open after the review, the carried-over ones included: objects, in the oldest rounds plain lines.
    findings jsonb NOT NULL DEFAULT '[]',
    -- The short version of the findings that older rounds hold in place of `translation`.
    digest jsonb,
    -- The agent's answers to the findings, by their ids; an older one answers by position.
    fix jsonb,
    fixed_at timestamptz,
    -- Why the review failed, so that nothing was judged; NULL also for one that broke off without a reason.
    failure text,
    -- The git tree the review judged, NULL when unknown. Nothing keeps it alive in git.
    reviewed_tree text,
    -- The review in plain language for the user: the cheap model's answer as given, with the exact request and what the
    -- call took. NULL until one fits.
    translation jsonb,
    -- What the reviewer said of the findings of the rounds before; NULL in older rows.
    earlier jsonb,
    -- The user's decisions on this round's findings; NULL without one.
    rulings jsonb,
    PRIMARY KEY (workspace_id, number)
);


-- ---------------------------------------------------------------------------------------------------------------------
-- Scheduled prompts
-- ---------------------------------------------------------------------------------------------------------------------

-- Prompts the backend sends to agent threads on a schedule (`threads/scheduled_tasks.py`).
CREATE TABLE scheduled_tasks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    title text NOT NULL,
    prompt text NOT NULL,
    cron text,
    every_minutes integer,
    run_at timestamptz,
    timezone text NOT NULL,
    -- Each run starts a new thread in `cwd`, or goes to the one thread. No foreign key: the task outlives a deleted
    -- thread, paused with the reason on its last run, instead of vanishing unseen.
    cwd text,
    thread_id text,
    model jsonb,
    enabled boolean NOT NULL DEFAULT true,
    next_run_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- A weekly cron schedule that skips every other week, which cron itself cannot say.
    biweekly boolean NOT NULL DEFAULT false,
    CHECK (num_nonnulls(cron, every_minutes, run_at) = 1),
    CHECK (num_nonnulls(cwd, thread_id) = 1),
    CHECK (NOT biweekly OR cron IS NOT NULL)
);
CREATE INDEX scheduled_tasks_user ON scheduled_tasks (user_id);
CREATE INDEX scheduled_tasks_due ON scheduled_tasks (next_run_at) WHERE enabled;

-- Their runs, which `threads/task_scheduler.py` carries out.
CREATE TABLE scheduled_task_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id uuid NOT NULL REFERENCES scheduled_tasks (id) ON DELETE CASCADE,
    due_at timestamptz NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    status text NOT NULL DEFAULT 'starting'
        CHECK (status IN ('starting', 'running', 'completed', 'interrupted', 'failed')),
    thread_id text,
    turn_id text,
    error text
);
CREATE INDEX scheduled_task_runs_task ON scheduled_task_runs (task_id, started_at DESC);
-- A task never runs twice at once, whichever worker or click starts it.
CREATE UNIQUE INDEX scheduled_task_runs_unfinished ON scheduled_task_runs (task_id) WHERE status IN ('starting', 'running');


-- ---------------------------------------------------------------------------------------------------------------------
-- Questions to the owner and decisions taken for them, the same for every user. Written only by `threads/decision_asks.py`
-- ---------------------------------------------------------------------------------------------------------------------

-- An answer or overrule is stored before it is delivered; `delivery` is what the delivery did.

-- A structured question an agent puts to the owner; answered at most once.
CREATE TABLE decision_asks (
    id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    question text NOT NULL,
    problem text NOT NULL,
    implications text NOT NULL,
    options jsonb NOT NULL,
    default_label text,
    asker_session text,
    asker_wave text,
    asker_task text,
    answer_option integer,
    answer_text text,
    answered_at timestamptz,
    delivery text CHECK (delivery IN ('sent', 'pending', 'failed')),
    delivery_error text,
    CHECK (num_nonnulls(asker_session, asker_wave, asker_task) > 0),
    CHECK ((answer_text IS NULL) = (answered_at IS NULL))
);
CREATE INDEX decision_asks_open ON decision_asks (created_at) WHERE answer_text IS NULL;

-- A decision an agent took for the owner and recorded.
CREATE TABLE decided_entries (
    id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    what text NOT NULL,
    alternative text,
    decided_by text NOT NULL,
    decider_session text,
    decider_wave text,
    decider_task text,
    CHECK (num_nonnulls(decider_session, decider_wave, decider_task) > 0)
);

-- The owner's overrule of an entry, keyed by the entry's API id: `recorded:<uuid>` or `factory:<key>`
-- (the factory's decisions live in the factory, so this table holds no reference to them).
CREATE TABLE decision_overrules (
    entry_id text PRIMARY KEY,
    correction text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    delivery text NOT NULL CHECK (delivery IN ('sent', 'pending', 'failed')),
    delivery_error text
);


-- ---------------------------------------------------------------------------------------------------------------------
-- Token and cost usage of every host, read from the session files of Pi, OMP, Claude Code and Codex
-- ---------------------------------------------------------------------------------------------------------------------

-- Each host keeps a copy of the others' records (`machine_sync/usage_sync.py`), so a request that sits on several hosts
-- counts once in `usage_daily`, and a host that is off keeps counting. In these tables, `host` is '' for this host, else
-- the tailnet address of the host the file lies on. Written only through `model_access/usage_report.py`, `usage_hosts` by
-- `machine_sync/usage_sync.py`.

-- Orders this host's file changes; the others ask for what came after the last one they hold. Follows the clock
-- (microseconds, moved on at every refresh), so a database restored from a backup never gives a number twice.
CREATE SEQUENCE usage_changes;
SELECT setval('usage_changes', (extract(epoch FROM clock_timestamp()) * 1000000)::bigint);

-- One row per session file read: parsed again once its size, mtime or the parser version changes.
CREATE TABLE usage_files (
    path text NOT NULL,
    mtime_ns bigint NOT NULL,
    size bigint NOT NULL,
    parser_version integer NOT NULL,
    host text NOT NULL DEFAULT '',
    -- From `usage_changes`, only on this host's own files.
    change bigint,
    -- An own file that is gone, kept without records so that the other hosts learn of it.
    removed boolean NOT NULL DEFAULT false,
    PRIMARY KEY (host, path),
    CHECK ((host = '') = (change IS NOT NULL))
);
CREATE UNIQUE INDEX usage_files_change ON usage_files (change) WHERE host = '';

-- One row per model request in a file, priced when it was parsed. One request can sit in several files (an imported
-- thread's engine copy repeats its original): `usage_daily` counts each `entry_key` once.
CREATE TABLE usage_records (
    path text NOT NULL,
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
    host text NOT NULL DEFAULT '',
    PRIMARY KEY (host, path, entry_key),
    FOREIGN KEY (host, path) REFERENCES usage_files(host, path) ON DELETE CASCADE
);
CREATE INDEX usage_records_at ON usage_records (at);

-- Deduplicated requests summed per local day, session and host: all that reports read their sums from. The refresh
-- rebuilds only the days whose files changed.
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
    -- NULL marks a sum an older release wrote: the next refresh rebuilds its day.
    host text
);
CREATE INDEX usage_daily_day ON usage_daily (day);

-- One row, which names this database's numbering: another database under the same address starts over.
-- `claude_api_spend` names this host by the same id.
CREATE TABLE usage_feed (id uuid PRIMARY KEY DEFAULT gen_random_uuid());
INSERT INTO usage_feed DEFAULT VALUES;

-- How far the copy of each other host reaches.
CREATE TABLE usage_hosts (
    host text PRIMARY KEY,
    feed uuid NOT NULL,
    change bigint NOT NULL
);


-- ---------------------------------------------------------------------------------------------------------------------
-- What keeps the user's machines in step: settings, logins and Claude accounts
-- ---------------------------------------------------------------------------------------------------------------------

-- When each synced setting last changed. `digest` is that of the value last seen here, NULL once it was removed: a value
-- that differs from it changed since. Written only by `machine_sync/settings_sync.py`.
CREATE TABLE setting_changes (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name text NOT NULL,
    digest text,
    changed_at timestamptz NOT NULL,
    PRIMARY KEY (user_id, name)
);

-- When each synced Pi login of this machine last changed: the newest wins on every host. The login itself stays in Pi's
-- `auth.json`, never here. Written only by `machine_sync/login_sync.py`.
CREATE TABLE login_changes (
    provider text PRIMARY KEY,
    -- Of the login, NULL once it was removed.
    digest text,
    changed_at timestamptz NOT NULL,
    -- When the owner last switched the Claude account Pi uses, NULL when never: the latest switch decides on every host
    -- which account is active.
    chosen_at timestamptz,
    -- Whose login the Claude one Pi uses is, NULL while unknown: Anthropic does not say it of an ended login.
    account text
);

-- API keys of the owner's Claude accounts, whose credits pay once every subscription is used up.
-- `machine_sync/claude_api_keys.py`, the only writer, keeps this table and `claude_api_spend` the same on every host.
CREATE TABLE claude_api_keys (
    account text PRIMARY KEY,
    -- NULL once removed: the removal has to win over the key another host still holds.
    api_key text,
    monthly_usd double precision NOT NULL CHECK (monthly_usd > 0),
    renewal_day integer NOT NULL CHECK (renewal_day BETWEEN 1 AND 31),
    changed_at timestamptz NOT NULL,
    -- Anthropic refused the key for lack of credit; counts until the next renewal.
    exhausted_at timestamptz
);

-- What the keys paid for: one row per account, host and UTC day. Each host only raises its own rows, so the higher sum is
-- the newer one.
CREATE TABLE claude_api_spend (
    account text NOT NULL,
    host uuid NOT NULL,
    day date NOT NULL,
    usd double precision NOT NULL,
    PRIMARY KEY (account, host, day)
);

-- How the backend's workers tell each other of a used-up subscription: any of them notes a refused call, the one that runs
-- the limit watch looks and answers here. One row. Written by `machine_sync/claude_accounts.py`, the finding shared by all
-- hosts by `machine_sync/claude_api_keys.py`.
CREATE TABLE claude_limit_look (
    is_only boolean PRIMARY KEY DEFAULT true CHECK (is_only),
    asked_at timestamptz NOT NULL DEFAULT '-infinity',
    looked_at timestamptz NOT NULL DEFAULT '-infinity',
    -- Until when no subscription has room; NULL while one has or may have.
    used_up_until timestamptz,
    -- The `asked_at` the last look answered: a look begun before a call was refused says nothing about that call.
    answered_at timestamptz NOT NULL DEFAULT '-infinity',
    -- What the one host that may switch accounts found, on every host: until when all are used up, NULL while one has room.
    found_at timestamptz NOT NULL DEFAULT '-infinity',
    all_used_up_until timestamptz,
    -- Whether this host may switch the Claude accounts, as its last look found: if not, a refused call asks the others.
    is_switching_host boolean NOT NULL DEFAULT true
);
INSERT INTO claude_limit_look DEFAULT VALUES;


-- ---------------------------------------------------------------------------------------------------------------------
-- Unused: the factory keeps its repositories and tasks itself. The tables stay because databases in use hold rows in them
-- ---------------------------------------------------------------------------------------------------------------------

CREATE TABLE factory_repo_settings (
    repo text PRIMARY KEY,
    settings jsonb NOT NULL DEFAULT '{}'::jsonb,
    migrated_at timestamptz
);

CREATE TABLE factory_tasks (
    id text PRIMARY KEY,
    repo text NOT NULL REFERENCES factory_repo_settings (repo),
    session_id text NOT NULL UNIQUE,
    session_path text NOT NULL,
    worktree text,
    branch text,
    title text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    migrated_at timestamptz
);
CREATE INDEX factory_tasks_repo_created_at_idx ON factory_tasks (repo, created_at);
