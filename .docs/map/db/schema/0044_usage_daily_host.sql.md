# `db/schema/0044_usage_daily_host.sql`

Schema step that records on which host each daily usage sum was used.

Consumes:
- The `usage_daily` table

Provides:
- A nullable `host` column and an index by day, in place of the former primary key

Facts:
- NULL marks a sum from before the column or from an older release still running; the next refresh rebuilds that day

## Directory

- [`db/schema/`](../schema.md)
