-- Folders the user unmounted, which listing threads must not mount again; mounting one by hand deletes its row.
-- Apart from `vault_roots`, so that every reader of that table sees mounted folders only.
-- `path` is the resolved folder. Only writer: `lib/file_roots_repository.py`.
CREATE TABLE removed_mounts (
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    path text NOT NULL,
    PRIMARY KEY (user_id, path)
);
