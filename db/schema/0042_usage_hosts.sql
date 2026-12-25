-- Usage of every host of the network: each host keeps a copy of the others' records (`lib/usage_sync.py`), so a request
-- that sits on several hosts still counts once in `usage_daily` and a host that is off keeps counting.

-- Orders this host's file changes; the others ask for what came after the last one they hold. Follows the clock
-- (microseconds, moved on at every refresh), so a database restored from a backup never gives a number twice.
CREATE SEQUENCE usage_changes;
SELECT setval('usage_changes', (extract(epoch FROM clock_timestamp()) * 1000000)::bigint);

ALTER TABLE usage_records DROP CONSTRAINT usage_records_path_fkey;
ALTER TABLE usage_records DROP CONSTRAINT usage_records_pkey;
ALTER TABLE usage_files DROP CONSTRAINT usage_files_pkey;

-- host: '' for this host's own files, else the tailnet address of the host the file lies on.
-- change: from `usage_changes`, only on this host's own files.
-- removed: an own file that is gone, kept without records so the other hosts learn of it.
ALTER TABLE usage_files
    ADD COLUMN host text NOT NULL DEFAULT '',
    ADD COLUMN change bigint,
    ADD COLUMN removed boolean NOT NULL DEFAULT false;
ALTER TABLE usage_records ADD COLUMN host text NOT NULL DEFAULT '';
UPDATE usage_files SET change = nextval('usage_changes');

ALTER TABLE usage_files ADD PRIMARY KEY (host, path);
ALTER TABLE usage_files ADD CHECK ((host = '') = (change IS NOT NULL));
ALTER TABLE usage_records ADD PRIMARY KEY (host, path, entry_key);
ALTER TABLE usage_records ADD FOREIGN KEY (host, path) REFERENCES usage_files(host, path) ON DELETE CASCADE;
CREATE UNIQUE INDEX usage_files_change ON usage_files (change) WHERE host = '';

-- Names this database's numbering: another database under the same address starts over.
CREATE TABLE usage_feed (id uuid PRIMARY KEY DEFAULT gen_random_uuid());
INSERT INTO usage_feed DEFAULT VALUES;

-- How far the copy of each other host reaches.
CREATE TABLE usage_hosts (
    host text PRIMARY KEY,
    feed uuid NOT NULL,
    change bigint NOT NULL
);
