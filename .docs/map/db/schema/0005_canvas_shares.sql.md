# `db/schema/0005_canvas_shares.sql`

Superseded table for edit links to single canvases; share links replaced it.

Consumes:
- The shared canvas's document row

Provides:
- The rows 0020_share_links.sql copies into the general share links before it drops this table

Facts:
- The table does not exist in a current database: look at share_links instead

## Directory

- [`db/schema/`](../schema.md)
