ALTER TABLE claude_limit_look
    -- The `asked_at` the last look answered: a look begun before a call was refused says nothing about that call.
    ADD COLUMN answered_at timestamptz NOT NULL DEFAULT '-infinity',
    -- What the one host that may switch accounts found, on every host: until when all are used up, NULL while one has room.
    ADD COLUMN found_at timestamptz NOT NULL DEFAULT '-infinity',
    ADD COLUMN all_used_up_until timestamptz;
