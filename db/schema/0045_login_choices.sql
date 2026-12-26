-- When the owner last switched the Claude account Pi uses (`lib/login_sync.py`), NULL when never: the latest switch decides
-- on every host which account is active.
ALTER TABLE login_changes ADD COLUMN chosen_at timestamptz;
-- Whose login the Claude one Pi uses is, NULL while unknown: Anthropic does not say it of an ended login.
ALTER TABLE login_changes ADD COLUMN account text;
