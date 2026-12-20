-- Decision asks and "Decided for you" entries (`lib/decision_asks.py`), host-wide (no user) like `repositories`.
-- An answer or overrule is stored before it is delivered; `delivery` is what the delivery did (`sent`, `pending`, `failed`).

-- A structured question an agent puts to the owner; answered at most once (`answer_text` set).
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
