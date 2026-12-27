-- API keys of the owner's Claude accounts, whose credits pay once every subscription is used up, and what they paid for.
-- Written only by `lib/machine_sync/claude_api_keys.py`, which keeps both tables the same on every host.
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

-- One row per host and UTC day. Each host only raises its own rows, so the higher sum is the newer one.
CREATE TABLE claude_api_spend (
    account text NOT NULL,
    host uuid NOT NULL,
    day date NOT NULL,
    usd double precision NOT NULL,
    PRIMARY KEY (account, host, day)
);

-- How the backend's workers tell each other of a used-up subscription: any of them notes a refused call, the one that runs
-- the limit watch looks and answers here. One row.
CREATE TABLE claude_limit_look (
    is_only boolean PRIMARY KEY DEFAULT true CHECK (is_only),
    asked_at timestamptz NOT NULL DEFAULT '-infinity',
    looked_at timestamptz NOT NULL DEFAULT '-infinity',
    -- Until when no subscription has room; NULL while one has or may have.
    used_up_until timestamptz
);
INSERT INTO claude_limit_look DEFAULT VALUES;
