-- The host each daily sum was used on ('' this one, else its tailnet address), for the usage dashboard.
-- NULL marks a sum from before this column, or from an older release still running: the next refresh rebuilds its day.
ALTER TABLE usage_daily DROP CONSTRAINT usage_daily_pkey;
ALTER TABLE usage_daily ADD COLUMN host text;
CREATE INDEX usage_daily_day ON usage_daily (day);
