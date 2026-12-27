-- Prompts the backend sends to agent threads on a schedule (lib.threads.scheduled_tasks), and their runs (lib.threads.task_scheduler).
CREATE TABLE scheduled_tasks (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    title         text NOT NULL,
    prompt        text NOT NULL,
    cron          text,
    every_minutes integer,
    run_at        timestamptz,
    timezone      text NOT NULL,
    -- Each run starts a new thread in `cwd`, or goes to the one thread. No foreign key: the task outlives a deleted
    -- thread, paused with the reason on its last run, instead of vanishing unseen.
    cwd           text,
    thread_id     text,
    model         jsonb,
    enabled       boolean NOT NULL DEFAULT true,
    next_run_at   timestamptz,
    created_at    timestamptz NOT NULL DEFAULT now(),
    CHECK (num_nonnulls(cron, every_minutes, run_at) = 1),
    CHECK (num_nonnulls(cwd, thread_id) = 1)
);
CREATE INDEX scheduled_tasks_user ON scheduled_tasks (user_id);
CREATE INDEX scheduled_tasks_due ON scheduled_tasks (next_run_at) WHERE enabled;

CREATE TABLE scheduled_task_runs (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id     uuid NOT NULL REFERENCES scheduled_tasks (id) ON DELETE CASCADE,
    due_at      timestamptz NOT NULL,
    started_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    status      text NOT NULL DEFAULT 'starting'
                CHECK (status IN ('starting', 'running', 'completed', 'interrupted', 'failed')),
    thread_id   text,
    turn_id     text,
    error       text
);
CREATE INDEX scheduled_task_runs_task ON scheduled_task_runs (task_id, started_at DESC);
-- A task never runs twice at once, whichever worker or click starts it.
CREATE UNIQUE INDEX scheduled_task_runs_unfinished ON scheduled_task_runs (task_id) WHERE status IN ('starting', 'running');
