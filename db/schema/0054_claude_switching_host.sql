-- Whether this host may switch the Claude accounts, as its last look found: if not, a refused call asks the other hosts.
ALTER TABLE claude_limit_look ADD COLUMN is_switching_host boolean NOT NULL DEFAULT true;
