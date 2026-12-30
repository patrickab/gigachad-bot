-- What the limit watch learned of each Claude account while Pi used it: Anthropic tells only the quota of the account in use.
-- Written only by `machine_sync/claude_accounts.py`.
CREATE TABLE claude_account_limits (
    account text PRIMARY KEY,
    -- Whether it has a 5 h window: such an account is used before one with a weekly limit alone.
    has_session_window boolean NOT NULL,
    -- Used up until then; NULL while it had room when last seen.
    rests_until timestamptz
);
