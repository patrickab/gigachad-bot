-- What agents may use from the owner's password managers: only references (`bw://`, `op://`), never a secret itself.
-- `machine_sync/vault_access.py`, the only writer, keeps the table the same on every host.
CREATE TABLE vault_access (
    kind text NOT NULL CHECK (kind IN ('secret', 'passkey')),
    -- The name agents pass for a secret, the site (WebAuthn `rpId`) of a passkey.
    name text NOT NULL,
    -- NULL once removed: the removal has to win over the entry another host still holds.
    reference text,
    -- False: every use asks the user.
    is_always_allowed boolean NOT NULL,
    changed_at timestamptz NOT NULL,
    PRIMARY KEY (kind, name)
);

-- Passkey requests are answered with the passkey's reference, or for a new passkey with the vault it goes to.
ALTER TABLE thread_secret_requests
    ADD COLUMN kind text NOT NULL DEFAULT 'secret' CHECK (kind IN ('secret', 'use_passkey', 'create_passkey')),
    ADD COLUMN is_always_allowed boolean NOT NULL DEFAULT false;
