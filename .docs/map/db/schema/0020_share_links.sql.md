# `db/schema/0020_share_links.sql`

Creates revocable links that give whoever holds the secret access to one document or asset.

It replaces the canvas-only links and takes over their rows. A link points at the resource itself, so it keeps working after a rename and disappears with the resource.

Consumes:
- The shared document or asset row
- The canvas links of 0005_canvas_shares.sql, copied and then dropped

Provides:
- At most one link per resource

Invariants:
- Only the secret's SHA-256 is stored, so a lost link cannot be recovered from the database
- Each link names exactly one resource

Facts:
- A new kind of shareable resource needs its own column with its own reference, and a place in the exactly-one check
- The access column made here is dropped by 0021_share_links_derived_access.sql

## Directory

- [`db/schema/`](../schema.md)
