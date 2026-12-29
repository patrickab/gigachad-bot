# `db/schema/0057_schema.sql`

The base of the database schema: creates every table of a new database, grouped by what they serve.
Entry: Database schema

It holds users and their stored content, the change log that devices follow, agent threads with their workspaces and schedules, usage figures and the state synced between the user's machines. Numbered steps after it change the schema further, and each table's comment names the code that writes it, relative to src/lib/.

Consumes:
- The `pgcrypto` extension

Provides:
- The tables the backend stores its data in
- A change feed: each logged change gets its final number at commit and is announced on the `gigachad_changes` channel

Invariants:
- A transaction records changes of one user only, or the per-user lock taken at commit can deadlock
- Change numbers follow the order in which changes become visible, so a device reading on from its last number misses nothing
- A secret's value is never stored, only a reference or the mark that it was given by value
- A workspace has one pending follow-up and a scheduled task one unfinished run

Facts:
- It is not the current schema by itself: later steps drop tables that are empty and several columns, such as `devices.label` and `thread_ui_parts.tool_call_id`
- The `hosts` data in a PDF annotation canvas's `meta` cannot be derived again, and without it cleanup deletes annotations still in use
- Document and asset content is stored uncompressed out of line, so that a byte range reads only the chunks it covers
- Change notifications carry metadata only, because a NOTIFY payload is capped at 8 kB
- `claude_limit_look` and `usage_feed` are single rows inserted here

## Directory

- [`db/schema/`](../schema.md)
